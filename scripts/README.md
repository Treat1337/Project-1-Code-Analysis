# `scripts/` — Pipeline Chuẩn bị Dữ liệu, Huấn luyện & Đánh giá Models

## 1. Giới thiệu

Thư mục `scripts/` chứa các kịch bản Python phục vụ **quá trình phát triển, nghiên cứu và huấn luyện ngoại tuyến (offline)** cho hệ thống **Code_Analysis**, bao gồm: chuẩn bị và lọc dữ liệu Project_CodeNet, huấn luyện các mô hình AI (**CodeClassifier**, **CodeBERT**, **ASTNN**), và đánh giá chất lượng mô hình cũng như pipeline **Owen + Label-based RAG**.

> **Phân biệt quan trọng:** Toàn bộ các file trong `scripts/` thuộc nhóm **DEVELOPMENT / TESTING**. Khi vận hành website ở chế độ runtime, người dùng **không** cần chạy bất kỳ script nào trong thư mục này (trừ trường hợp muốn huấn luyện lại checkpoint mới cho `models/`).

---

## 2. Vai trò trong hệ thống

- Cung cấp quy trình tái lập (reproducible pipeline) để biến đổi dữ liệu thô trong `Dataset/Project_CodeNet/` thành tập dữ liệu sạch, chia tập **problem-disjoint** (tránh rò rỉ dữ liệu giữa các bài toán).
- Huấn luyện và xuất trọng số cho 3 mô hình phân loại lỗi vào `models/` (hoặc `artifacts/`).
- Đánh giá định lượng các mô hình và hệ thống Owen + RAG, xuất báo cáo ra `reports/` và `models/comparison.json`.

---

## 3. Cấu trúc thư mục

```text
scripts/
├── prepare_codenet_dataset.py   # Tiền xử lý, làm sạch và tạo master dataset CSV từ Project_CodeNet
├── codenet_dataset.py           # Thư viện đọc, lọc, cân bằng và chia tập train/val/test problem-disjoint
├── torch_datasets.py            # PyTorch Dataset & cache 16 static features cho ASTNN và CodeBERT
├── train_classifier.py          # Huấn luyện CodeClassifier (Hashing/TF-IDF + Static features + SGD/LogReg)
├── train_codebert.py            # Wrapper gọi train_code_models.py cho mô hình CodeBERT
├── train_astnn.py               # Wrapper gọi train_code_models.py cho mô hình ASTNN
├── train_code_models.py         # Pipeline huấn luyện và đánh giá chi tiết cho CodeBERT & ASTNN
├── train_all_models.py          # Orchestrator chuẩn bị cache và chạy tuần tự cả 3 model
├── evaluate_classifier.py       # Đánh giá nhanh TF-IDF + LogisticRegression trên Dataset/labeled_examples.csv
└── run_owen_evaluation.py       # Chạy đánh giá pipeline Owen + Label-based RAG trên tập benchmark độc lập
```

---

## 4. Giải thích các file và module quan trọng

| File | Nhóm công việc | Vai trò cụ thể |
|---|---|---|
| `prepare_codenet_dataset.py` | Chuẩn bị dataset | Đọc metadata/source từ `Dataset/Project_CodeNet`, làm sạch mã C++ (`clean_cpp_code`), loại mã hỏng, gán hash và xuất CSV chuẩn hóa. |
| `codenet_dataset.py` | Thư viện dataset | Cung cấp `DiskBackedCodeNetDataset`, hàm chia tập theo `problem_id` (`problem-disjoint`), chiến lược cân bằng lớp và cấu hình nhãn từ `configs/label_configs.json`. |
| `torch_datasets.py` | Dataset PyTorch | Tạo PyTorch `Dataset` cho ASTNN/CodeBERT và tính/cache 16 đặc trưng tĩnh C++ (`STATIC_FEATURE_NAMES`). |
| `train_classifier.py` | Huấn luyện ML | Huấn luyện mô hình tuyến tính kết hợp `CppStaticMetricsExtractor`, lưu `model.joblib` và `metrics.json`. |
| `train_code_models.py` | Huấn luyện Deep Learning | Huấn luyện `CodeBERT` hoặc `ASTNN` bằng PyTorch, hỗ trợ class weights, early stopping, xuất `model.pt`/`model.safetensors`, `model.json`, `metrics.json`. |
| `train_codebert.py` | Entry point CodeBERT | Gọi `scripts.train_code_models.main(default_model="codebert")`. |
| `train_astnn.py` | Entry point ASTNN | Gọi `scripts.train_code_models.main(default_model="astnn")`. |
| `train_all_models.py` | Orchestrator training | Kiểm tra dependency ML, tạo dataset cache, gọi lần lượt `train_classifier.py`, `train_codebert.py`, `train_astnn.py` và tổng hợp `comparison.json`. |
| `evaluate_classifier.py` | Đánh giá nhanh | Đọc `Dataset/labeled_examples.csv`, train/test split nhanh để kiểm tra baseline TF-IDF + LogisticRegression. |
| `run_owen_evaluation.py` | Đánh giá Owen + RAG | Chạy `run_owen_rag_analysis` trên bộ `INDEPENDENT_EVAL_SET` và mẫu CodeNet để đo chất lượng Owen và RAG. |

---

## 5. Luồng hoạt động (Thứ tự thực hiện)

Quy trình chuẩn từ dữ liệu thô đến checkpoint phục vụ web:

1. **Chuẩn bị dữ liệu:** `prepare_codenet_dataset.py` đọc `Dataset/Project_CodeNet` -> tạo file dataset đã làm sạch.
2. **Huấn luyện từng model hoặc toàn bộ:**
   - Chạy `train_all_models.py` để tự động chuẩn bị cache (`codenet_dataset.py`) và train tuần tự **Classifier -> CodeBERT -> ASTNN**, sau đó lưu checkpoint vào thư mục đích (mặc định `models/` hoặc thư mục truyền qua tham số).
3. **Đánh giá bổ sung:**
   - `evaluate_classifier.py` để kiểm tra nhanh trên `labeled_examples.csv`.
   - `run_owen_evaluation.py` để kiểm tra chất lượng Owen + Label-based RAG (yêu cầu Ollama/LLM hoạt động).

---

## 6. Dependency và môi trường

- **Python 3.10+** trong `.venv`.
- **Thư viện bắt buộc:**
  - `requirements.txt` (`scikit-learn`, `requests`, ...).
  - `requirements-ml.txt` (`torch`, `transformers`, `tree-sitter`, `tree-sitter-cpp`).
  - Thư viện dữ liệu bổ sung được dùng trong các script training/dataset: `pandas`, `pyarrow`, `numpy`, `scipy`, `joblib` (kiểm tra trong `train_all_models.py`).
- **Tài nguyên phần cứng:** Huấn luyện `CodeBERT` và `ASTNN` cần RAM đủ lớn và khuyến nghị có GPU CUDA.

---

## 7. Cấu hình

- Cấu hình nhãn và ánh xạ verdict được đọc từ `configs/label_configs.json` (tham chiếu trong `codenet_dataset.py`).
- Đường dẫn dữ liệu gốc (`CODE_NET_METADATA`, `PROBLEM_DESCRIPTIONS`, `DATASET_DIR`) lấy từ `app/config.py`.
- Các tham số huấn luyện (số lượng mẫu, batch size, epochs, learning rate, thư mục output) được truyền qua tham số dòng lệnh (`argparse`) của từng script.

---

## 8. Cách khởi tạo

```powershell
# Đảm bảo đã kích hoạt hoặc dùng Python trong .venv và cài đủ thư viện ML/Data
.venv\Scripts\pip install -r requirements.txt
.venv\Scripts\pip install -r requirements-ml.txt
.venv\Scripts\pip install pandas pyarrow numpy scipy joblib
```

---

## 9. Cách chạy

Luôn chạy từ thư mục gốc `Code_Analysis` để Python tìm đúng package `app` và `scripts`:

```powershell
# Xem danh sách tham số của từng script trước khi chạy
.venv\Scripts\python.exe scripts\prepare_codenet_dataset.py --help
.venv\Scripts\python.exe scripts\train_all_models.py --help
.venv\Scripts\python.exe scripts\train_classifier.py --help
.venv\Scripts\python.exe scripts\train_codebert.py --help
.venv\Scripts\python.exe scripts\train_astnn.py --help

# Chạy đánh giá nhanh Classifier (yêu cầu có Dataset/labeled_examples.csv)
.venv\Scripts\python.exe scripts\evaluate_classifier.py

# Chạy đánh giá Owen + RAG (yêu cầu Ollama/LLM đang chạy)
.venv\Scripts\python.exe scripts\run_owen_evaluation.py
```

---

## 10. Cách kiểm tra hoạt động

- Sau khi chạy training, kiểm tra các file xuất ra trong `models/astnn/`, `models/codebert/`, `models/classifier/` và `models/comparison.json`.
- Kiểm tra bằng `metrics.json` trong từng thư mục con để xác nhận `accuracy`, `macro_f1` và `confusion_matrix` đã được ghi đầy đủ.
- Xác nhận website nạp được checkpoint mới qua `POST http://127.0.0.1:8001/api/models/predict` (xem [models/README.md](../models/README.md)).

---

## 11. Các lỗi thường gặp

| Lỗi | Nguyên nhân | Cách khắc phục |
|---|---|---|
| `ModuleNotFoundError: No module named 'app'` hoặc `'scripts'` | Chạy script từ bên trong thư mục `scripts/` thay vì thư mục gốc | Chạy từ thư mục gốc `Code_Analysis` hoặc dùng `-m scripts.<ten_script>`. |
| Thiếu `pandas` / `pyarrow` / `torch` | Chưa cài gói phụ thuộc cho training | Cài bổ sung `requirements-ml.txt`, `pandas`, `pyarrow`. |
| `Dataset not found` | Chưa có dữ liệu `Dataset/Project_CodeNet` hoặc `Dataset/labeled_examples.csv` | Kiểm tra cấu trúc thư mục `Dataset/` hoặc truyền đường dẫn `--dataset` phù hợp. |
| Lỗi tràn bộ nhớ (OOM) khi train CodeBERT/ASTNN | Batch size lớn hoặc dữ liệu lớn trên CPU/GPU nhỏ | Giảm `--batch-size` hoặc `--sample-size` qua CLI flags. |

---

## 12. Liên kết đến tài liệu của các thành phần liên quan

- [models/README.md](../models/README.md) — Kết quả checkpoint được sinh ra từ các script này.
- [app/README.md](../app/README.md) — Nơi chứa mã nguồn `code_preprocessing.py`, `astnn_model.py`, `codebert_model.py`, `classifier.py` dùng chung giữa training và inference.
- [WEB_RUNTIME_FILES.md](../WEB_RUNTIME_FILES.md) — Phân biệt file cần thiết khi chạy web và file phục vụ training/dev.
