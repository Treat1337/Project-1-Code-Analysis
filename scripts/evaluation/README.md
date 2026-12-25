# `scripts/evaluation/` — Đánh giá Mô hình, Consensus & Owen + RAG

## 1. Mục đích thư mục
Chứa các tiện ích đánh giá dùng chung (metric, confusion-pair diagnostics, checkpoint compatibility, RNG state) và các kịch bản đánh giá độc lập cho `CodeClassifier`, cơ chế đồng thuận 3/3 trên `TestModel` và pipeline **Owen + Label-based RAG**.

## 2. Danh sách file

| File | Chức năng chính | Đầu vào / Đầu ra | Ghi chú |
|---|---|---|---|
| `__init__.py` | Đánh dấu Python package | Không có | File trống |
| `evaluation_utils.py` | Tiện ích dùng chung: `build_confused_pair_report`, `check_low_recall_warnings`, `compute_inv_sqrt_class_weights`, `compute_prediction_distribution`, `capture_random_state`, `restore_random_state`, `validate_checkpoint_compatibility` | Dự đoán/nhãn/checkpoint -> dict/warnings | Import bởi `scripts/training/*` và `tests/models_ml/test_config_3_label_pipeline.py` |
| `eval_consensus_testmodel.py` | Đánh giá định lượng cơ chế đồng thuận 3/3 (`AGREED` / `DISAGREED` / `ABSTAIN`) giữa cấu hình `config_3_label` (thư mục vật lý `artifacts/ai_only_24h`, hỗ trợ alias `--ai-only-dir`) và `code-models` | Dataset + checkpoints -> báo cáo JSON/Markdown | Cờ chính: `--config-3-label-dir` (tương thích ngược `--ai-only-dir`) |
| `evaluate_classifier.py` | Đánh giá nhanh baseline `TfidfVectorizer` + `LogisticRegression` (split 75/25) trên `Dataset/labeled_examples.csv` | `Dataset/labeled_examples.csv` -> stdout accuracy, macro F1, confusion matrix | Trả exit code 1 nếu thiếu dataset |
| `run_owen_evaluation.py` | Chạy đánh giá `run_owen_rag_analysis` trên bộ benchmark độc lập `INDEPENDENT_EVAL_SET` và mẫu CodeNet | `INDEPENDENT_EVAL_SET` + `Dataset/` + Ollama -> báo cáo đánh giá | Phụ thuộc `app.services.owen_rag_pipeline`, `owen_annotator`, `label_rag`, `taxonomy`, `evaluation` |

## 3. Dependencies & cấu hình liên quan
- **Bắt buộc:**
  - Module nội bộ: `app.config`, `app.services.astnn_model`, `app.services.code_preprocessing`, `app.services.neural_classifier`, `app.services.primary_labels`, `app.services.evaluation`, `app.services.label_rag`, `app.services.owen_annotator`, `app.services.owen_rag_pipeline`, `app.services.taxonomy`, `scripts.data_prep.codenet_dataset`.
  - Gói Python: `scikit-learn`, `numpy`, `joblib`, `torch` (cho `eval_consensus_testmodel.py`).
- **Tùy chọn:** Ollama/LLM cục bộ (bắt buộc nếu chạy `run_owen_evaluation.py` thực tế), `Dataset/labeled_examples.csv` (cho `evaluate_classifier.py`), checkpoints trong `models/` hoặc `artifacts/`.
- **Chỉ phục vụ kiểm thử:** `evaluation_utils.py` được kiểm thử trong `tests/models_ml/test_config_3_label_pipeline.py`.

## 4. Cách sử dụng
Chạy từ thư mục gốc `Code_Analysis`:

```powershell
# Xem tham số CLI của script đánh giá đồng thuận
.venv\Scripts\python.exe scripts\evaluation\eval_consensus_testmodel.py --help

# Đánh giá nhanh baseline classifier (yêu cầu Dataset/labeled_examples.csv)
.venv\Scripts\python.exe scripts\evaluation\evaluate_classifier.py

# Đánh giá Owen + RAG (yêu cầu Ollama đang chạy)
.venv\Scripts\python.exe scripts\evaluation\run_owen_evaluation.py
```

## 5. Lưu ý & giới hạn thực tế
- `eval_consensus_testmodel.py` không sửa đổi backend, database, dịch vụ đang chạy, dataset hay model checkpoints.
- `run_owen_evaluation.py` gọi trực tiếp Ollama và ghi vào DB/RAG store nếu chạy thực tế.
- `evaluate_classifier.py` sẽ báo `Dataset not found` nếu chưa có `Dataset/labeled_examples.csv`.
