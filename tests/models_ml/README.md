# `tests/models_ml/` — Kiểm thử ML, Deep Learning & Pipeline Dữ liệu

## 1. Mục đích thư mục
Kiểm thử toàn bộ logic tiền xử lý mã C++, trích xuất static features, cấu hình nhãn, chia tập/cân bằng dữ liệu `problem-disjoint`, huấn luyện/lưu/khôi phục mô hình **ASTNN**, **CodeBERT**, **CodeClassifier** và quản lý ngân sách thời gian huấn luyện.

## 2. Danh sách file

| File | Chức năng chính | Đầu vào / Đầu ra | Ghi chú |
|---|---|---|---|
| `__init__.py` | Đánh dấu Python package cho `unittest discover` | Không có | File trống |
| `test_config_3_label_pipeline.py` | Kiểm thử lọc nhãn `config_3_label` (kèm alias tương thích ngược `ai_only`), chia tập subset `problem-disjoint`, `TrainingBudgetManager`, confused-pair report và checkpoint compatibility | Dữ liệu tổng hợp trong bộ nhớ + `tmp_path` | Dùng `pytest` (hàm `def test_...` cấp module) |
| `test_astnn_regression.py` | Kiểm thử hồi quy ASTNN: AST bình thường/rỗng/lỗi cú pháp, node lạ -> `<unk>`, AST lồng sâu không lỗi đệ quy, equivalence batch và save/resume | Chuỗi mã C++ mẫu + thư mục tạm | `unittest.TestCase` |
| `test_dataset_restructure.py` | Kiểm thử alias `label_config`, mapping `config_a`/`config_b`, deduplication và chiến lược chia/cân bằng tập dữ liệu | Danh sách bản ghi giả lập | `unittest.TestCase` |
| `test_ml_pipeline.py` | Kiểm thử `clean_cpp_code`, `strip_cpp_boilerplate`, `summarize_problem_context`, static features, split/balance, ASTNN word2vec và pipeline classifier | Mã C++ mẫu | `unittest.TestCase` |
| `test_problem_constraints.py` | Kiểm thử tiền xử lý giữ ngữ nghĩa, trích xuất ràng buộc AtCoder, `resolve_problem_context`, phân bổ token budget CodeBERT và fallback khi thiếu ngữ cảnh | HTML mô tả & mã C++ mẫu | `unittest.TestCase` |
| `test_static_integration.py` | Kiểm thử `StaticFeatureScaler`, tích hợp 16 static features vào ASTNN và CodeBERT (pooling, versioning) | Dữ liệu tensor/numpy tạm | `unittest.TestCase` |

## 3. Dependencies & cấu hình liên quan
- **Bắt buộc:**
  - Module nội bộ: `app.services.astnn_model`, `app.services.classifier`, `app.services.code_preprocessing`, `app.services.codebert_model`, `app.services.problem_constraints`, `scripts.data_prep.codenet_dataset`, `scripts.data_prep.torch_datasets`, `scripts.evaluation.evaluation_utils`, `scripts.training.train_code_models`, `scripts.training.training_budget`.
  - Gói Python: `torch`, `transformers`, `numpy`, `scikit-learn`, `tree-sitter`, `tree-sitter-cpp`.
- **Tùy chọn:** `pytest` (cần để chạy `test_config_3_label_pipeline.py`).
- **Chỉ phục vụ kiểm thử:** dữ liệu mẫu nội tuyến và thư mục tạm (`tempfile` / `tmp_path`). Không ghi đè checkpoint thật trong `models/`.

## 4. Cách sử dụng
Chạy từ thư mục gốc `Code_Analysis`:

```powershell
# Chạy các test unittest trong models_ml
.venv\Scripts\python.exe -m unittest discover -s tests/models_ml -p "test_*.py" -v

# Chạy file test_config_3_label_pipeline.py bằng pytest
.venv\Scripts\python.exe -m pytest tests/models_ml/test_config_3_label_pipeline.py -v
```

## 5. Lưu ý & giới hạn thực tế
- `test_config_3_label_pipeline.py` không dùng `unittest.TestCase`, nên `unittest discover` sẽ bỏ qua file này (cần chạy qua `pytest`).
- Các test dùng `RobertaConfig` / tensor nhỏ và mock dữ liệu, không cần GPU CUDA hay Internet.
