# Benchmark chủ đề lao động trên Kaggle

Hướng dẫn này dùng Gold 120 v0.2, lọc bỏ chủ đề có tối đa 5 câu hỏi. Tập còn lại có 101 câu ở 7 chủ đề:

| Chủ đề | Số câu |
|---|---:|
| Tiền lương | 16 |
| Nghỉ phép và nghỉ lễ | 16 |
| Chấm dứt hợp đồng | 15 |
| Hợp đồng | 14 |
| Thử việc | 14 |
| Thời giờ làm việc | 14 |
| Thiếu dữ kiện/căn cứ | 12 |
| **Tổng** | **101** |

## Phương pháp và model nền

| Dòng bảng | Cách chạy trong runner hiện có | Trạng thái |
|---|---|---|
| Qwen3-8B | `qwen_direct` | Model Qwen3:8B, không truy xuất |
| Gemini 3.1 Flash-Lite | `gemini_direct` | API Gemini, không truy xuất; Kaggle Secret `GEMINI_API_KEY.2` nạp vào biến môi trường `GEMINI_API_KEY` |
| Naive RAG | `naive_hybrid` | Hybrid BM25 + dense và reader Qwen3:8B |
| LightRAG | `lightrag` | Adapter upstream, môi trường riêng, index toàn corpus, Qwen reader chung |
| HippoRAG2 | `hipporag2` | Adapter upstream, môi trường riêng, ánh xạ passage chính xác, Qwen reader chung |
| G-Retriever | `g_retriever` | Bản zero-shot thích nghi: dense node prizes + PCST trên legal graph, Qwen reader chung; không có GNN/soft prompt huấn luyện của bài báo |
| RAPTOR | `raptor` | Official tree builder/retriever; mỗi provision là leaf và node được ánh xạ về các provision con, Qwen reader chung |
| LegalRAG | `legalrag` trong runner dự án | Pipeline LegalRAG hiện tại với Qwen3-8B |

Các phương pháp N/A được giữ thành dòng để báo cáo minh bạch, không tính là điểm 0. `naive_hybrid` là một cấu hình RAG cụ thể; cần ghi rõ lựa chọn này trong báo cáo, không khái quát thành mọi kiểu Naive RAG.

## Chạy trên Kaggle

1. Đưa source dự án đã cập nhật lên GitHub của bạn; không đưa API key hoặc cache lên repo. Tạo Kaggle Notebook, bật Internet và GPU phù hợp. Qwen3-8B cần tải model và có thể cần phiên GPU có đủ VRAM.
2. Thêm artifact OFFLINE của dự án làm Kaggle Input. Trong notebook, đặt `ARTIFACT` thành đường dẫn đúng tới thư mục artifact đã giải nén hoặc ZIP mà `prepare` hỗ trợ. Không tắt kiểm tra corpus, ngày hiệu lực hay nguồn.
3. Cài dependencies theo `evaluation/core/requirements.txt` và cài project với extra `retrieval,online`. Tạo thư mục output riêng cho mỗi run.
4. Khởi chạy Ollama, tải `qwen3:8b`, rồi dùng bản sao `settings.example.json` với `online_config` trỏ tới `src/online/backend/config/online_kaggle.yaml`. Đường dẫn `cache` và `online_config` trong settings phải là đường dẫn Kaggle tuyệt đối.
5. Chuẩn bị bundle Gold (chỉ cần làm một lần):

```bash
python -u evaluation/core/evaluate_project.py prepare \
  --artifact "$ARTIFACT" \
  --gold evaluation/gold/PhapDienAI_Gold_120_Labor_v0_2.zip \
  --bundle /kaggle/working/topic_benchmark/bundle120 \
  --cache /kaggle/working/topic_benchmark/cache \
  --allow-draft
```

6. Chạy các dòng dùng Qwen. Lệnh dùng `--allow-draft` vì Gold hiện là nhãn ứng viên; kết quả chỉ nên được xem là đánh giá phát triển.

```bash
TOPICS=("Tiền lương" "Nghỉ phép và nghỉ lễ" "Chấm dứt hợp đồng" "Hợp đồng" "Thử việc" "Thời giờ làm việc" "Thiếu dữ kiện/căn cứ")
python -u evaluation/core/evaluate_baselines.py run \
  --bundle /kaggle/working/topic_benchmark/bundle120 \
  --config /kaggle/working/topic_benchmark/settings_qwen.json \
  --out /kaggle/working/topic_benchmark/qwen_baselines \
  --task qa --methods qwen_direct naive_hybrid lightrag hipporag2 g_retriever raptor \
  --categories "${TOPICS[@]}" --allow-draft --allow-llm
```

7. Chạy Gemini trực tiếp bằng bản sao `settings.gemini.example.json`, đặt reader model là `gemini-3.1-flash-lite`, `online_config` trỏ tới `evaluation/core/online_gemini_baseline.yaml`, rồi nạp `GEMINI_API_KEY.2` từ Kaggle Secrets vào biến môi trường. Không ghi key vào notebook hoặc settings JSON.

```bash
python -u evaluation/core/evaluate_baselines.py run \
  --bundle /kaggle/working/topic_benchmark/bundle120 \
  --config /kaggle/working/topic_benchmark/settings_gemini.json \
  --out /kaggle/working/topic_benchmark/gemini \
  --task qa --methods gemini_direct \
  --categories "${TOPICS[@]}" --allow-draft --allow-llm
```

8. Chạy LegalRAG bằng settings Qwen ở bước 4:

```bash
python -u evaluation/core/evaluate_project.py run \
  --bundle /kaggle/working/topic_benchmark/bundle120 \
  --config /kaggle/working/topic_benchmark/settings_qwen.json \
  --out /kaggle/working/topic_benchmark/legalrag \
  --task qa --methods legalrag \
  --categories "${TOPICS[@]}" --allow-draft --allow-llm
```

Mỗi thư mục output phải mới khi đổi code, model, settings hoặc dữ liệu. Chỉ dùng `--resume` khi giữ nguyên các yếu tố đã đóng băng trong manifest. Không dùng `--limit` cho kết quả cuối; để thử nhanh có thể chạy ít câu nhưng phải ghi rõ đó là smoke.

## Báo cáo

Tạo bảng chung từ ba run đã hoàn tất:

```bash
python -u evaluation/core/evaluate_project.py report \
  --runs /kaggle/working/topic_benchmark/qwen_baselines \
         /kaggle/working/topic_benchmark/gemini \
         /kaggle/working/topic_benchmark/legalrag \
  --out /kaggle/working/topic_benchmark/report
```

Tải xuống `report/comparison.csv`, `report/by_category.csv`, `report/per_question.csv`, `report/comparison.md` và các file JSON. `comparison.csv` có Accuracy và macro-F1 cho lớp `ANSWERABLE`, `NEED_MORE_FACTS`, `INSUFFICIENT_EVIDENCE`; `by_category.csv` có cùng điểm theo chủ đề. Đây là độ khớp nhãn khả năng trả lời với Gold DRAFT, **không đo câu trả lời pháp lý đúng/sai**. Chất lượng câu trả lời cần được rà soát riêng bằng người đánh giá hoặc judge độc lập; citation metadata cũng không chứng minh lập luận đúng luật.

Các run dùng model/provider/settings khác nhau có `comparison_key` khác nhau nên không tạo paired delta giữa chúng. Chỉ đọc điểm trung bình, Acc/F1 và số câu được chấm của từng dòng; không gộp các run khác giao thức thành một nhóm so sánh cặp. `INSUFFICIENT_EVIDENCE` được chấm như lớp riêng; số câu được tính sẽ có ở cột `answerability_scored`.

## Tích hợp và giới hạn

Notebook clone các repository tại commit đã pin, cài môi trường riêng cho LightRAG, HippoRAG2 và RAPTOR, khởi chạy embedding server từ đúng revision trong artifact, rồi chạy từng phương pháp trên toàn corpus. Thời gian build index được ghi riêng khỏi thời gian truy vấn. Các adapter và dependency chưa được chạy end-to-end trên Kaggle trong môi trường người dùng; cần xem `initialization.json`, log và trạng thái ERROR/N/A sau lần chạy đầu.

G-Retriever chạy bản thích nghi zero-shot: dense scores thành node prizes, PCST tạo subgraph trên graph pháp luật hiện có, và Qwen dùng chung để trả lời. Bản này không gồm mô hình GNN/soft prompt đã huấn luyện theo bài báo. Không gọi đó là tái lập đầy đủ G-Retriever.

Kaggle có quota giới hạn; build LightRAG/HippoRAG2/RAPTOR trên toàn corpus có thể lâu và gọi nhiều lượt Qwen. Lời gọi Gemini trong baseline và fallback LegalRAG có thể phát sinh phí API theo tài khoản/model.
