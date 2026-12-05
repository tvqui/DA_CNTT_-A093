"""Isolated official LightRAG/HippoRAG2 retrieval worker; JSONL over stdio.

No Gold is accepted by this process. Build cost is measured separately. Native
QA is intentionally not called: the parent uses the same reader for every
retriever, with exactly the same context budget and evaluator.
"""
from __future__ import annotations
import argparse
import asyncio
import contextlib
import hashlib
import json
import os
import sys
import time
from pathlib import Path


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


class Native:
    def __init__(self, cfg):
        self.cfg = cfg
        if digest(cfg['corpus']) != cfg['corpus_sha256']:
            raise ValueError('Corpus fingerprint mismatch')
        self.units = [json.loads(s) for s in Path(cfg['corpus']).read_text(encoding='utf-8').splitlines()]
        self.texts = [u['display_text'] for u in self.units]
        self.ids = [u['unit_id'] for u in self.units]
        # Distinct source records can have identical text. Never guess an ID
        # from a duplicate passage; give the worker an unambiguous source tag.
        self.tagged = [f'[SOURCE_ID={uid}]\n{text}' for uid, text in zip(self.ids, self.texts)]
        self.tagged_by_id = dict(zip(self.ids, self.tagged))
        self.reverse = dict(zip(self.tagged, self.ids))
        self.work = Path(cfg['work_dir']); self.work.mkdir(parents=True, exist_ok=True)
        identity = {k: cfg.get(k) for k in ('method', 'commit', 'corpus_sha256', 'llm_model', 'llm_base_url',
                   'embedding_model', 'embedding_base_url', 'embedding_model_identity', 'embedding_dim', 'chunk_token_size',
                   'raptor_num_layers', 'raptor_cluster_top_k', 'raptor_retrieval_top_k', 'summary_max_tokens')}
        manifest = self.work / 'index_identity.json'
        if manifest.exists() and json.loads(manifest.read_text(encoding='utf-8')) != identity:
            raise ValueError('Existing index belongs to different corpus/models/config')
        if not manifest.exists() and any(self.work.iterdir()):
            raise ValueError('Refuse untracked pre-existing external index')
        manifest.write_text(json.dumps(identity, indent=2), encoding='utf-8')
        self.calls = 0

    async def build_light(self):
        from lightrag import LightRAG, QueryParam
        from lightrag.utils import EmbeddingFunc
        from openai import AsyncOpenAI
        import numpy as np
        cfg = self.cfg
        self.chat = AsyncOpenAI(base_url=cfg['llm_base_url'], api_key=os.environ.get(cfg.get('llm_api_key_env', 'BASELINE_API_KEY'), 'ollama'), max_retries=0)
        self.embed = AsyncOpenAI(base_url=cfg['embedding_base_url'], api_key=os.environ.get(cfg.get('embedding_api_key_env', 'BASELINE_API_KEY'), 'ollama'), max_retries=0)

        async def llm(prompt, system_prompt=None, history_messages=None, **kwargs):
            messages = []
            if system_prompt: messages.append({'role': 'system', 'content': system_prompt})
            messages += history_messages or []
            messages.append({'role': 'user', 'content': prompt})
            self.calls += 1
            response = await self.chat.chat.completions.create(model=cfg['llm_model'], messages=messages,
                temperature=0, max_tokens=cfg.get('extraction_output_tokens', 4096))
            return response.choices[0].message.content

        async def embeddings(texts):
            response = await self.embed.embeddings.create(model=cfg['embedding_model'], input=texts)
            return np.asarray([e.embedding for e in sorted(response.data, key=lambda e: e.index)])

        self.query_param = QueryParam
        self.engine = LightRAG(working_dir=str(self.work / 'index'), llm_model_func=llm,
            llm_model_name=cfg['llm_model'], embedding_func=EmbeddingFunc(embedding_dim=cfg['embedding_dim'],
            max_token_size=cfg.get('embedding_max_tokens', 8192), func=embeddings),
            chunk_token_size=cfg.get('chunk_token_size', 1200), chunk_overlap_token_size=0)
        await self.engine.initialize_storages()
        # Upstream insertion is idempotent and checkpoints individual documents.
        # ALL corpus units are passed, never a Gold-positive subset.
        await self.engine.ainsert(self.tagged, ids=self.ids, file_paths=self.ids)

    def build_hippo(self):
        from hipporag import HippoRAG
        cfg = self.cfg
        self.local_dummy_key(cfg['llm_base_url'], cfg.get('llm_api_key_env', 'BASELINE_API_KEY'))
        self.local_dummy_key(cfg['embedding_base_url'], cfg.get('embedding_api_key_env', 'BASELINE_API_KEY'))
        self.engine = HippoRAG(save_dir=str(self.work / 'index'), llm_model_name=cfg['llm_model'],
            llm_base_url=cfg['llm_base_url'], embedding_model_name=cfg['embedding_model'],
            embedding_base_url=cfg['embedding_base_url'], embedding_provider='openai', llm_api_key_env=cfg.get('llm_api_key_env', 'BASELINE_API_KEY'),
            embedding_api_key_env=cfg.get('embedding_api_key_env', 'BASELINE_API_KEY'))
        self.engine.index(self.tagged)

    def raptor_config(self):
        from openai import OpenAI
        from raptor.EmbeddingModels import BaseEmbeddingModel
        from raptor.SummarizationModels import BaseSummarizationModel
        cfg = self.cfg
        class EmbeddingModel(BaseEmbeddingModel):
            def __init__(inner):
                inner.client = OpenAI(base_url=cfg['embedding_base_url'],
                    api_key=os.environ.get(cfg.get('embedding_api_key_env','BASELINE_API_KEY'),'ollama'),
                    max_retries=0, timeout=cfg.get('embedding_timeout_seconds',180))
            def create_embedding(inner, text):
                response = inner.client.embeddings.create(model=cfg['embedding_model'], input=[text.replace('\n',' ')])
                return response.data[0].embedding
        class SummarizationModel(BaseSummarizationModel):
            def __init__(inner):
                inner.client = OpenAI(base_url=cfg['llm_base_url'],
                    api_key=os.environ.get(cfg.get('llm_api_key_env','BASELINE_API_KEY'),'ollama'),
                    max_retries=0, timeout=cfg.get('llm_timeout_seconds',300))
            def summarize(inner, context, max_tokens=150, stop_sequence=None):
                self.calls += 1
                response = inner.client.chat.completions.create(model=cfg['llm_model'],
                    messages=[{'role':'system','content':'Summarize the supplied Vietnamese legal provisions faithfully. Preserve conditions, exceptions, dates, article numbers and source markers; do not add legal conclusions.'},
                              {'role':'user','content':context}], temperature=0,
                    max_tokens=min(int(max_tokens), int(cfg.get('summary_max_tokens',256))))
                return response.choices[0].message.content or ''
        from raptor.RetrievalAugmentation import RetrievalAugmentation, RetrievalAugmentationConfig
        embedding = EmbeddingModel(); summarizer = SummarizationModel()
        config = RetrievalAugmentationConfig(embedding_model=embedding, summarization_model=summarizer,
            tb_num_layers=int(cfg.get('raptor_num_layers',4)), tb_max_tokens=int(cfg.get('raptor_chunk_tokens',1200)),
            tb_top_k=int(cfg.get('raptor_cluster_top_k',5)), tb_summarization_length=int(cfg.get('summary_max_tokens',256)),
            tr_top_k=int(cfg.get('raptor_retrieval_top_k',10)), tr_context_embedding_model='EMB')
        return RetrievalAugmentation(config=config)

    def save_raptor_tree(self, tree):
        """Store tree metadata and numeric arrays without loading arbitrary pickle files."""
        import numpy as np
        all_nodes = sorted(tree.all_nodes.items())
        directory = self.work / 'raptor_tree'; directory.mkdir(parents=True, exist_ok=True)
        metadata = {'schema':1, 'num_layers':tree.num_layers,
            'root_indices':[n.index for n in tree.root_nodes],
            'leaf_indices':[n.index for n in tree.leaf_nodes.values()],
            'layers':[[n.index for n in layer] for _,layer in sorted(tree.layer_to_nodes.items())],
            'nodes':[{'index':int(index),'text':node.text,'children':sorted(int(x) for x in node.children)}
                     for index,node in all_nodes]}
        vectors=np.asarray([node.embeddings['EMB'] for _,node in all_nodes],dtype=np.float32)
        np.savez_compressed(directory/'embeddings.npz',vectors=vectors)
        (directory/'tree.json').write_text(json.dumps(metadata,ensure_ascii=False),encoding='utf-8')

    def load_raptor_tree(self):
        import numpy as np
        from raptor.tree_structures import Node, Tree
        directory=self.work/'raptor_tree'; metadata=json.loads((directory/'tree.json').read_text(encoding='utf-8'))
        if metadata.get('schema')!=1: raise ValueError('Unsupported RAPTOR cache schema')
        with np.load(directory/'embeddings.npz',allow_pickle=False) as arrays: vectors=arrays['vectors']
        specs=metadata['nodes']
        if len(specs)!=len(vectors) or len(specs)!=len({x['index'] for x in specs}):
            raise ValueError('RAPTOR cache node/vector count mismatch')
        all_nodes={spec['index']:Node(spec['text'],spec['index'],set(spec['children']),{'EMB':vectors[i]})
                   for i,spec in enumerate(specs)}
        leaves={i:all_nodes[i] for i in metadata['leaf_indices']}
        layers={i:[all_nodes[j] for j in ids] for i,ids in enumerate(metadata['layers'])}
        return Tree(all_nodes,{i:all_nodes[i] for i in metadata['root_indices']},leaves,metadata['num_layers'],layers)

    def build_raptor(self):
        from raptor.tree_structures import Tree
        import copy
        engine=self.raptor_config()
        cache=self.work/'raptor_tree'/'tree.json'
        if cache.exists() and (self.work/'raptor_tree'/'embeddings.npz').exists():
            engine.tree=self.load_raptor_tree()
            from raptor.tree_retriever import TreeRetriever
            engine.retriever=TreeRetriever(engine.tree_retriever_config,engine.tree)
        else:
            # Each canonical legal provision is a RAPTOR leaf, preserving a direct
            # one-to-one leaf ID for later evidence expansion and qrel scoring.
            leaves=engine.tree_builder.multithreaded_create_leaf_nodes(self.texts)
            layer_to_nodes={0:list(leaves.values())}; all_nodes=copy.deepcopy(leaves)
            roots=engine.tree_builder.construct_tree(leaves,all_nodes,layer_to_nodes)
            engine.tree=Tree(all_nodes,roots,leaves,engine.tree_builder.num_layers,layer_to_nodes)
            from raptor.tree_retriever import TreeRetriever
            engine.retriever=TreeRetriever(engine.tree_retriever_config,engine.tree)
            self.save_raptor_tree(engine.tree)
        self.engine=engine

    @staticmethod
    def local_dummy_key(url, name):
        from urllib.parse import urlsplit
        if urlsplit(url).hostname in {'127.0.0.1', 'localhost', '::1'}:
            os.environ.setdefault(name, 'local-service-not-a-secret')
        elif not os.environ.get(name):
            raise ValueError('Missing baseline provider credential environment variable')

    def prepare(self):
        import importlib.metadata
        start = time.perf_counter()
        if self.cfg['method'] == 'lightrag':
            self.loop = asyncio.new_event_loop()
            self.loop.run_until_complete(self.build_light())
        elif self.cfg['method'] == 'hipporag2':
            self.build_hippo()
        elif self.cfg['method'] == 'raptor':
            self.build_raptor()
        else:
            raise ValueError('No verified native retrieval API adapter')
        packages = {}
        for name in ('lightrag-hku', 'hipporag', 'openai', 'numpy', 'torch', 'transformers', 'tiktoken', 'scikit-learn', 'umap-learn'):
            try: packages[name] = importlib.metadata.version(name)
            except importlib.metadata.PackageNotFoundError: pass
        return {'status': 'OK', 'units_indexed': len(self.ids), 'index_build_ms': (time.perf_counter() - start) * 1000,
                'index_llm_calls': self.calls if self.cfg['method'] in {'lightrag','raptor'} else None,
                'worker_python': sys.version, 'worker_packages': packages,
                'protocol': 'UPSTREAM_RETRIEVAL_COMMON_READER_QA_NOT_NATIVE_QA',
                'method_variant': 'OFFICIAL_RAPTOR_TREE_CANONICAL_PROVISION_LEAVES' if self.cfg['method']=='raptor' else 'UPSTREAM_RETRIEVAL_COMMON_READER'}

    def retrieve(self, request, k):
        # Identical dated/authority filtering is applied in parent after mapping.
        query = request['question']
        before = self.calls
        if self.cfg['method'] == 'lightrag':
            raw = self.loop.run_until_complete(self.engine.aquery_data(query,
                param=self.query_param(mode='hybrid', top_k=k, chunk_top_k=k)))
            if raw.get('status') != 'success':
                raise ValueError('LightRAG retrieval did not succeed')
            chunks = raw.get('data', {}).get('chunks', [])
            ids = []
            unmapped = 0
            for chunk in chunks:
                uid = chunk.get('file_path')
                content = chunk.get('content', '')
                # Mapping requires actual extracted source content, not a
                # generated entity summary or an embedding nearest neighbour.
                if uid not in self.tagged_by_id or not content.strip() or content not in self.tagged_by_id[uid]:
                    unmapped += 1
                    continue
                if uid not in ids: ids.append(uid)
            calls = self.calls - before
        elif self.cfg['method'] == 'hipporag2':
            values = self.engine.retrieve([query], num_to_retrieve=k)
            if isinstance(values, tuple): values = values[0]
            docs = values[0].docs
            ids = [self.reverse[text] for text in docs if text in self.reverse]
            unmapped = sum(text not in self.reverse for text in docs)
            calls = None  # Upstream OpenIE/retrieval calls not instrumented by us.
        else:
            nodes, _ = self.engine.retriever.retrieve_information_collapse_tree(query,
                int(self.cfg.get('raptor_retrieval_top_k',10)), int(self.cfg.get('raptor_max_context_tokens',3500)))
            # Keep the upstream ranking order while expanding summary nodes to
            # canonical provision leaves. Sorting all selected leaves by corpus
            # position would discard RAPTOR's relevance ranking before reader_k.
            leaf_to_unit = {int(index): self.ids[int(index)] for index in self.engine.tree.leaf_nodes
                            if 0 <= int(index) < len(self.ids)}
            if len(leaf_to_unit) != len(self.engine.tree.leaf_nodes):
                raise ValueError('RAPTOR leaf IDs do not match the canonical corpus order')
            ordered_leaf_ids=[]; seen_leaves=set()
            for selected_node in nodes:
                stack=[int(selected_node.index)]
                visited=set()
                while stack:
                    index=stack.pop()
                    if index in visited: continue
                    visited.add(index)
                    node=self.engine.tree.all_nodes[index]
                    if not node.children:
                        uid=leaf_to_unit.get(index)
                        if uid is None:
                            raise ValueError('RAPTOR selected an unknown canonical leaf')
                        if uid not in seen_leaves:
                            seen_leaves.add(uid); ordered_leaf_ids.append(uid)
                    else:
                        stack.extend(sorted((int(child) for child in node.children), reverse=True))
            ids=ordered_leaf_ids[:k]; unmapped=0; calls=0
        if unmapped:
            raise ValueError('Native source mapping incomplete; no approximate qrel matching allowed')
        return {'status': 'OK', 'retrieved_ids': list(dict.fromkeys(ids)), 'llm_calls': calls,
                'component_exposure': {'native_method': self.cfg['method'], 'retrieval_llm_calls': calls},
                'retrieval_protocol': ('RAPTOR_TREE_RETRIEVAL_CANONICAL_LEAF_MAPPING'
                    if self.cfg['method']=='raptor' else 'NATIVE_GRAPH_RETRIEVAL_CANONICAL_UNIT_MAPPING')}


def main():
    parser = argparse.ArgumentParser(); parser.add_argument('--config', required=True)
    args = parser.parse_args()
    cfg = json.loads(Path(args.config).read_text(encoding='utf-8'))
    class RedactedLog:
        def __init__(self, stream):
            self.stream = stream
            names = [cfg.get('llm_api_key_env', 'BASELINE_API_KEY'), cfg.get('embedding_api_key_env', 'BASELINE_API_KEY'),
                     'GEMINI_API_KEY', 'HF_TOKEN']
            self.secrets = [os.environ[n] for n in names if os.environ.get(n) and len(os.environ[n]) >= 8]
        def write(self, text):
            for secret in self.secrets:
                text = text.replace(secret, '[REDACTED]')
            return self.stream.write(text)
        def flush(self):
            self.stream.flush()
        def isatty(self):
            return False
    sys.stderr = RedactedLog(sys.stderr)
    # No arbitrary factory import or pickle loading. Redirect upstream print()
    # to stderr so JSONL protocol cannot be confused with progress output.
    native = None
    for line in sys.stdin:
        try:
            command = json.loads(line)
            with contextlib.redirect_stdout(sys.stderr):
                if command['action'] == 'prepare':
                    native = Native(cfg); result = native.prepare()
                elif command['action'] == 'retrieve' and native:
                    result = native.retrieve(command['request'], command['k'])
                else:
                    raise ValueError('Invalid protocol action')
        except Exception as exc:
            # SDK messages can contain credentials. Expose type only.
            result = {'status': 'ERROR', 'error_type': type(exc).__name__}
        print(json.dumps(result, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
