# `scripts/data_prep/` — Chuẩn bị & Thư viện Dataset CodeNet / PyTorch

## 1. Mục đích thư mục
Chứa module xử lý, lọc, deduplicate, ánh xạ cấu hình nhãn, chia tập `problem-disjoint`, cân bằng lớp, script xuất dataset CSV chuẩn hóa từ `Project_CodeNet`, và các PyTorch `Dataset` kèm cache 16 static features cho ASTNN/CodeBERT.

## 2. Danh sách file

| File | Chức năng chính | Đầu vào / Đầu ra | Ghi chú |
|---|---|---|---|
| `__init__.py` | Đánh dấu Python package | Không có | File trống |
| `codenet_dataset.py` | Thư viện `DiskBackedCodeNetDataset`, `load_label_configs`, `apply_label_config`, `deduplicate_examples`, `split_dataset_indices`, `balance_train_indices`, `format_model_text`, `prepare_dataset_cache` | `Dataset/Project_CodeNet` hoặc CSV -> cache parquet/manifest | Được import trực tiếp bởi `app/services/classifier.py`, `app/services/codebert_model.py`, `scripts/training/*`, `scripts/evaluation/*` và `tests/` |
| `prepare_codenet_dataset.py` | CLI đọc metadata/source từ `Project_CodeNet`, làm sạch mã C++, loại mã hỏng, gán hash và xuất CSV chuẩn hóa | `Dataset/Project_CodeNet` -> CSV + manifest | Chạy trực tiếp hoặc gọi `export_dataset` trong test |
| `torch_datasets.py` | `ASTNNDataset`, `LazyASTNNDataset`, `CodeBERTDataset`, `LazyCodeBERTDataset`, collate functions và cache static features | Bản ghi CodeNet -> batch tensor / AST | Dùng trong `scripts/training/train_code_models.py` và `tests/models_ml/test_static_integration.py` |

## 3. Dependencies & cấu hình liên quan
- **Bắt buộc:**
  - Module nội bộ: `app.config` (`CODE_NET_METADATA`, `PROBLEM_DESCRIPTIONS`), `app.services.code_preprocessing`, `app.services.problem_constraints`, `app.services.astnn_model`.
  - File cấu hình: `configs/label_configs.json`.
  - Gói Python: `numpy`, `pandas`, `scikit-learn`, `torch` (cho `torch_datasets.py`).
- **Tùy chọn:** `pyarrow` (cho dataset cache lớn), `Dataset/Project_CodeNet/` khi chạy xuất dữ liệu thật.
- **Chỉ phục vụ kiểm thử:** được kiểm thử qua `tests/models_ml/test_dataset_restructure.py`, `tests/models_ml/test_config_3_label_pipeline.py`, `tests/models_ml/test_static_integration.py` và `tests/architecture_api/test_services.py`.

## 4. Cách sử dụng
Chạy từ thư mục gốc `Code_Analysis`:

```powershell
# Xem các cờ CLI
.venv\Scripts\python.exe scripts\data_prep\prepare_codenet_dataset.py --help
```

## 5. Lưu ý & giới hạn thực tế
- Do `app/services/classifier.py` và `app/services/codebert_model.py` import `format_model_text` từ `scripts.data_prep.codenet_dataset`, không đổi tên hàm hoặc di chuyển module mà không cập nhật cả 2 service này.
- `prepare_codenet_dataset.py` đọc trực tiếp dữ liệu lớn từ `Dataset/Project_CodeNet/` và ghi file CSV đầu ra khi chạy thực tế.
