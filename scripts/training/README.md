# `scripts/training/` — Pipeline Huấn luyện Mô hình AI

## 1. Mục đích thư mục
Chứa toàn bộ kịch bản huấn luyện ngoại tuyến cho 3 mô hình phân loại lỗi C++ (**CodeClassifier**, **CodeBERT**, **ASTNN**), orchestrator chạy tuần tự `train_all_models.py` và bộ quản lý ngân sách thời gian dùng chung `training_budget.py`.

## 2. Danh sách file

| File | Chức năng chính | Đầu vào / Đầu ra | Ghi chú |
|---|---|---|---|
| `__init__.py` | Đánh dấu Python package | Không có | File trống |
| `train_all_models.py` | Orchestrator kiểm tra dependency ML, chuẩn bị dataset cache, chạy tuần tự `train_classifier.py` -> `train_codebert.py` -> `train_astnn.py` theo ngân sách thời gian và tổng hợp báo cáo | Dataset/cache -> checkpoints + `training_budget.json` + `metrics.json` | Gọi script con trong `scripts/training/` bằng `subprocess.run(..., cwd=PROJECT_ROOT)` |
| `train_classifier.py` | Huấn luyện `HashingVectorizer`/TF-IDF + 16 static features + `SGDClassifier` theo chunk | Dataset/cache -> `model.joblib`, `metrics.json` | Có cờ `--max-train-samples`, `--max-val-samples`, `--time-budget-sec`, `--passes` |
| `train_code_models.py` | Pipeline PyTorch đầy đủ cho **CodeBERT** và **ASTNN** (class weights, static features, early stopping, resume checkpoint) | Dataset/cache -> `model.pt`/`model.safetensors`, `model.json`, `metrics.json` | Export helper `_serialize_ast_trees`, `_deserialize_ast_trees` dùng trong test |
| `train_codebert.py` | Entry point mỏng gọi `scripts.training.train_code_models.main(default_model="codebert")` | Như `train_code_models.py` | Wrapper CLI |
| `train_astnn.py` | Entry point mỏng gọi `scripts.training.train_code_models.main(default_model="astnn")` | Như `train_code_models.py` | Wrapper CLI |
| `training_budget.py` | Lớp `TrainingBudgetManager` phân bổ/cân bằng lại/resume ngân sách thời gian wall-clock cho 3 mô hình | `training_budget.json` | Dùng bởi `train_all_models.py` và `tests/models_ml/test_config_3_label_pipeline.py` |

## 3. Dependencies & cấu hình liên quan
- **Bắt buộc:**
  - Module nội bộ: `app.config`, `app.services.classifier`, `app.services.code_preprocessing`, `app.services.astnn_model`, `app.services.codebert_model`, `app.services.problem_constraints`, `scripts.data_prep.codenet_dataset`, `scripts.data_prep.torch_datasets`, `scripts.evaluation.evaluation_utils`.
  - Gói Python: `numpy`, `scipy`, `joblib`, `scikit-learn`, `torch`, `transformers`, `tree-sitter`, `tree-sitter-cpp`, `pandas`, `pyarrow`.
- **Tùy chọn:** GPU CUDA (`--device cuda`) cho huấn luyện `CodeBERT` và `ASTNN`.
- **Chỉ phục vụ kiểm thử:** `tests/models_ml/test_astnn_regression.py` và `tests/models_ml/test_config_3_label_pipeline.py`.

## 4. Cách sử dụng
Chạy từ thư mục gốc `Code_Analysis`:

```powershell
# Kiểm tra tham số CLI trước khi chạy huấn luyện
.venv\Scripts\python.exe scripts\training\train_all_models.py --help
.venv\Scripts\python.exe scripts\training\train_classifier.py --help
.venv\Scripts\python.exe scripts\training\train_codebert.py --help
.venv\Scripts\python.exe scripts\training\train_astnn.py --help
```

Thứ tự chạy qua orchestrator: `prepare_dataset_cache` -> `train_classifier.py` -> `train_codebert.py` -> `train_astnn.py`.

## 5. Lưu ý & giới hạn thực tế
- **Tác dụng phụ:** chạy thực tế sẽ ghi checkpoint/cache/metrics vào `--output-dir` và tiêu tốn nhiều thời gian/RAM/GPU. Không chạy full training trong bước kiểm thử hồi quy.
- File `train_classifier.py` có các thay đổi chưa commit từ trước (cờ `--max-train-samples`, `--max-val-samples`, `_stratified_sample_indices`), đã được giữ nguyên khi di chuyển bằng `git mv`.
