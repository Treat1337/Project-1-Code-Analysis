# `models/` — Kho lưu trữ Checkpoint & Cấu hình AI Models

## 1. Giới thiệu

Thư mục `models/` là nơi lưu trữ **trọng số (checkpoints/weights)**, **cấu hình kiến trúc**, **tokenizer** và **kết quả đánh giá (metrics)** đã được huấn luyện sẵn cho 3 mô hình phân loại lỗi mã nguồn C++ của hệ thống: **ASTNN**, **CodeBERT** và **CodeClassifier**.

> **Lưu ý quan trọng về kiến trúc:** Thư mục `models/` chỉ chứa **artifact đầu ra sau huấn luyện** (dùng để nạp khi suy luận/inference). Mã nguồn định nghĩa kiến trúc và suy luận nằm trong `app/services/`, còn mã nguồn huấn luyện (training) nằm trong `scripts/`.

---

## 2. Vai trò trong hệ thống

- Khi người dùng **Submit** code (`POST /api/code/submit` trên Go Backend), Go Backend sẽ gọi tới FastAPI AI Service (`POST /api/models/predict` với `stage="models"` tại `app/api/ai.py`).
- `app/api/ai.py` nạp đồng thời **cả 3 mô hình** từ thư mục `models/` (theo đường dẫn cấu hình trong `app/config.py`):
  1. **ASTNN** (`models/astnn/`): Nạp qua `TrainedCodeClassifier` -> `TrainedASTNNModel` (`app/services/astnn_model.py`).
  2. **CodeBERT** (`models/codebert/`): Nạp qua `TrainedCodeClassifier` -> `TrainedCodeBERTModel` (`app/services/codebert_model.py`).
  3. **CodeClassifier** (`models/classifier/model.joblib`): Nạp qua `CodeClassifier` (`app/services/classifier.py`).
- Ngoài ra, khi người dùng bấm phân tích AI chuyên sâu (Owen + RAG), hệ thống sử dụng **Ollama / OpenAI-compatible LLM** (`app/services/owen_rag_pipeline.py`), không dùng checkpoint trong `models/`.

---

## 3. Cấu trúc thư mục

```text
models/
├── comparison.json             # Bảng tổng hợp so sánh kết quả đánh giá 3 model trên tập test
├── astnn/                      # Checkpoint mô hình ASTNN (Tree-LSTM + BiGRU + Static features)
│   ├── model.json              # Metadata mô hình: model_type="astnn", danh sách labels, vocabulary AST
│   ├── model.pt                # Trọng số PyTorch đã huấn luyện
│   └── metrics.json            # Kết quả đánh giá (accuracy, macro_f1, confusion_matrix, ...)
├── codebert/                   # Checkpoint mô hình CodeBERT (Transformer encoder)
│   ├── model.json              # Metadata mô hình: model_type="codebert", labels, max_length=512
│   ├── config.json             # Cấu hình kiến trúc HuggingFace Roberta/CodeBERT
│   ├── model.safetensors       # Trọng số mô hình định dạng SafeTensors
│   ├── tokenizer.json          # Cấu hình tokenizer
│   ├── tokenizer_config.json
│   ├── vocab.json
│   ├── merges.txt
│   ├── special_tokens_map.json
│   └── metrics.json            # Kết quả đánh giá trên tập test
└── classifier/                 # Checkpoint mô hình truyền thống CodeClassifier
    ├── model.joblib            # Pipeline scikit-learn (TF-IDF/Hashing + Static features + Classifier)
    └── metrics.json            # Kết quả đánh giá trên tập test
```

---

## 4. Giải thích các file và module quan trọng

| File/Folder | Chức năng | Vai trò cụ thể |
|---|---|---|
| `models/astnn/model.pt` | Weights ASTNN | Trọng số mạng nơ-ron PyTorch của ASTNN dùng cho inference. |
| `models/astnn/model.json` | Config & Vocab ASTNN | Chứa `model_type`, danh sách nhãn (`accepted`, `compile_error`, `runtime_error`, `time_limit_exceeded`, `wrong_answer`) và từ điển nút AST (`vocabulary`). |
| `models/codebert/model.safetensors` | Weights CodeBERT | Trọng số mô hình Transformer CodeBERT dùng cho inference. |
| `models/codebert/model.json` | Metadata CodeBERT | Khai báo `model_type: "codebert"`, `labels`, `max_length: 512` để `TrainedCodeBERTModel` nạp đúng cấu hình. |
| `models/codebert/tokenizer*`, `vocab.json`, `merges.txt` | Tokenizer CodeBERT | Bộ tokenizer cục bộ giúp chạy inference offline mà không cần tải lại từ HuggingFace Hub. |
| `models/classifier/model.joblib` | Pipeline CodeClassifier | File joblib chứa pipeline scikit-learn kết hợp đặc trưng văn bản và `CppStaticMetricsExtractor`. |
| `models/*/metrics.json` & `comparison.json` | Báo cáo đánh giá | Lưu các chỉ số `accuracy`, `macro_f1`, `confusion_matrix` sau khi train/eval (chỉ phục vụ tham khảo, không cần cho inference). |

### Phân biệt file Training, Evaluation và Inference

| Giai đoạn | Vị trí code thực thi | Vị trí dữ liệu/artifact |
|---|---|---|
| **Training** | `scripts/train_all_models.py`, `scripts/train_astnn.py`, `scripts/train_codebert.py`, `scripts/train_classifier.py`, `scripts/train_code_models.py` | Đọc `Dataset/`, ghi checkpoint ra `models/` hoặc `artifacts/`. |
| **Evaluation** | `scripts/evaluate_classifier.py`, `scripts/run_owen_evaluation.py` | Ghi `metrics.json`, `comparison.json`, `reports/`. |
| **Inference (Runtime Web)** | `app/api/ai.py`, `app/services/neural_classifier.py`, `app/services/astnn_model.py`, `app/services/codebert_model.py`, `app/services/classifier.py` | Đọc checkpoint từ `models/astnn/`, `models/codebert/`, `models/classifier/model.joblib`. |

---

## 5. Luồng hoạt động

1. Khi nhận request `POST /api/models/predict` với `stage="models"`, `app/api/ai.py` gọi `_load_predictor(model_name)` và cache model trong bộ nhớ (`_MODEL_CACHE`).
2. `ASTNN` phân tích mã C++ bằng `tree-sitter-cpp` thành các câu lệnh AST, mã hóa qua `vocabulary` trong `models/astnn/model.json` và suy luận bằng `model.pt`.
3. `CodeBERT` tokenize code + context bài toán bằng tokenizer trong `models/codebert/` (tối đa 512 tokens) và suy luận qua `model.safetensors`.
4. `CodeClassifier` trích xuất đặc trưng TF-IDF + 16 static C++ features và dự đoán bằng `models/classifier/model.joblib`.
5. Kết quả trả về gồm `label`, `confidence`, `model_version`, `supported_labels` cho từng model.

---

## 6. Dependency và môi trường

- **Để chạy inference cho CodeClassifier:** `scikit-learn`, `joblib`, `numpy`, `scipy` (đã có trong `requirements.txt` hoặc đi kèm).
- **Để chạy inference cho ASTNN & CodeBERT:** bắt buộc cài `requirements-ml.txt`:
  - `torch>=2.4,<3`
  - `transformers>=4.45,<5`
  - `tree-sitter>=0.25,<0.26`
  - `tree-sitter-cpp>=0.23,<0.24`

---

## 7. Cấu hình

Đường dẫn thư mục checkpoint được cấu hình trong `app/config.py` (có thể ghi đè qua biến môi trường trong `.env`):

| Biến môi trường | Giá trị mặc định | Fallback nếu không tồn tại |
|---|---|---|
| `ASTNN_MODEL_DIR` | `models/astnn` | `artifacts/code-models/astnn` |
| `CODEBERT_MODEL_DIR` | `models/codebert` | `artifacts/code-models/codebert` |
| `CLASSIFIER_MODEL_PATH` | `models/classifier/model.joblib` | `artifacts/code-models/classifier/model.joblib` |
| `NEURAL_MODEL_DIR` | `""` (rỗng) | Nếu đặt, `CodeClassifier` ưu tiên dùng neural wrapper thay vì joblib |

---

## 8. Cách khởi tạo

Checkpoint đã có sẵn trong `models/` của repository. Nếu cần huấn luyện lại từ đầu để tạo checkpoint mới, sử dụng các script trong `scripts/` (xem [scripts/README.md](../scripts/README.md)).

Cài đặt môi trường Python để nạp được cả 3 model:
```powershell
.venv\Scripts\pip install -r requirements.txt
.venv\Scripts\pip install -r requirements-ml.txt
```

---

## 9. Cách chạy

Các model không chạy thành tiến trình riêng lẻ mà được nạp bởi FastAPI AI Service (`app/main.py` trên cổng `8001` khi chạy `start_all.py`, hoặc cổng `8000` khi chạy `run.py`):

```powershell
.venv\Scripts\python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8001
```

---

## 10. Cách kiểm tra hoạt động

Gửi một request `POST` tới `/api/models/predict` với `stage="models"` để kiểm tra cả 3 model (`astnn`, `codebert`, `codeclassifier`) trả về `"available": true`:

```powershell
Invoke-RestMethod -Uri "http://127.0.0.1:8001/api/models/predict" -Method Post -ContentType "application/json" -Body '{"code":"#include <iostream>\nint main(){return 0;}","stage":"models"}'
```

Hoặc kiểm tra từng model riêng bằng cách thêm `"model_name": "astnn"` (hoặc `"codebert"`, `"codeclassifier"`).

---

## 11. Các lỗi thường gặp

| Lỗi | Nguyên nhân | Cách khắc phục |
|---|---|---|
| `No module named 'torch'` / `'transformers'` / `'tree_sitter'` | Mới cài `requirements.txt` mà chưa cài `requirements-ml.txt` | Chạy `.venv\Scripts\pip install -r requirements-ml.txt`. |
| `FileNotFoundError: model.json` hoặc `model.joblib` | Thiếu file checkpoint trong `models/` hoặc cấu hình sai biến môi trường | Kiểm tra các file trong `models/astnn/`, `models/codebert/`, `models/classifier/` hoặc đường dẫn `*_MODEL_DIR`. |
| Lần gọi đầu tiên bị timeout từ Go Backend | Model CodeBERT/ASTNN cần thời gian nạp vào RAM/VRAM lần đầu | Tăng `AI_TIMEOUT_SECONDS` trong `backend/.env` hoặc gọi warm-up `/api/models/predict` sau khi khởi động. |

---

## 12. Liên kết đến tài liệu của các thành phần liên quan

- [WEB_RUNTIME_FILES.md](../WEB_RUNTIME_FILES.md) — Danh mục file vận hành web.
- [app/README.md](../app/README.md) — Mã nguồn inference và API `POST /api/models/predict`.
- [scripts/README.md](../scripts/README.md) — Các script huấn luyện và đánh giá tạo ra checkpoint trong `models/`.
- [backend/README.md](../backend/README.md) — Cách Go Backend gọi tới AI Model Service khi Submit.
