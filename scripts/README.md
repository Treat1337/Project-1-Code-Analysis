# `scripts/` — Pipeline Chuẩn bị Dữ liệu, Huấn luyện & Đánh giá Models

Thư mục `scripts/` chứa các kịch bản Python phục vụ **nghiên cứu, chuẩn bị dữ liệu và huấn luyện/đánh giá ngoại tuyến (offline)**. Đã được tổ chức thành 3 thư mục con theo nhiệm vụ:

| Thư mục con | Chức năng chính | Số file code |
|---|---|---:|
| [`data_prep/`](data_prep/README.md) | Làm sạch dữ liệu CodeNet, thư viện chia tập/cân bằng/dedup, PyTorch Dataset & cache static features | 3 |
| [`training/`](training/README.md) | Huấn luyện `CodeClassifier`, `CodeBERT`, `ASTNN`, orchestrator tuần tự và quản lý ngân sách thời gian | 6 |
| [`evaluation/`](evaluation/README.md) | Đánh giá nhanh classifier, đánh giá đồng thuận 3/3 trên TestModel, tiện ích metric/checkpoint và đánh giá Owen+RAG | 4 |

## Luồng chạy chuẩn

Luôn chạy từ thư mục gốc `Code_Analysis` để Python tìm đúng package `app` và `scripts`:

```powershell
# 1. Xem hướng dẫn CLI của các script chính
.venv\Scripts\python.exe scripts\data_prep\prepare_codenet_dataset.py --help
.venv\Scripts\python.exe scripts\training\train_all_models.py --help
.venv\Scripts\python.exe scripts\training\train_classifier.py --help
.venv\Scripts\python.exe scripts\training\train_codebert.py --help
.venv\Scripts\python.exe scripts\training\train_astnn.py --help
.venv\Scripts\python.exe scripts\evaluation\eval_consensus_testmodel.py --help
```

> **Lưu ý:** Toàn bộ `scripts/` thuộc nhóm **DEVELOPMENT / TRAINING**. Khi vận hành website bình thường không cần chạy các script này, ngoại trừ `app/services/classifier.py` và `app/services/codebert_model.py` import dùng chung hàm `format_model_text` từ `scripts.data_prep.codenet_dataset`.
