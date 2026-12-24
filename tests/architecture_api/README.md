# `tests/architecture_api/` — Kiểm thử Kiến trúc, API & Dịch vụ Chung

## 1. Mục đích thư mục
Kiểm thử tính tương thích của kiến trúc FastAPI đã tái cấu trúc (`app.config`, `app.main`, `server`), các hàm dịch vụ cốt lõi (retrieval, localization, knowledge tracing, misconception detection, runner validation) và bộ nạp testcase theo thứ tự ưu tiên.

## 2. Danh sách file

| File | Chức năng chính | Đầu vào / Đầu ra | Ghi chú |
|---|---|---|---|
| `__init__.py` | Đánh dấu Python package cho `unittest discover` | Không có | File trống |
| `test_refactored_architecture.py` | Kiểm thử `app.config`, `dataset_loader`, endpoints (`api_problem_list`, `api_problem_detail`, `api_run`, AI), ML inference và legacy imports (`app.models`, `app.services.runner`, `server`) | `ApiRunRequest` / `ClassifyRequest` + kiểm tra file tĩnh/checkpoint | `unittest.TestCase` |
| `test_services.py` | Kiểm thử `KnowledgeBase`, `CodeNetSimilarityIndex`, `localize_errors`, `problem_catalog`, `CodeClassifier`, `TestCaseInformedKnowledgeTracer`, `MisconceptionPatternDetector`, `runner` và Pydantic validation | Dữ liệu tạm + `export_dataset` / `load_examples` | `unittest.TestCase` |
| `test_testcase_loader.py` | Kiểm thử ưu tiên nguồn testcase mới so với legacy, bỏ cặp thiếu, sắp xếp số, giới hạn hiển thị 3 case, smoke test `p00001` và tích hợp `api_problem_detail`/`api_run` | Thư mục tạm + smoke test `Dataset/` thật (nếu có) | `unittest.TestCase` |

## 3. Dependencies & cấu hình liên quan
- **Bắt buộc:**
  - Module nội bộ: `app.config`, `app.main`, `app.models`, `app.api.problems`, `app.api.judge`, `app.api.ai`, `app.schemas.schemas`, `app.services.*`, `server`, `scripts.data_prep.prepare_codenet_dataset`, `scripts.data_prep.codenet_dataset`.
  - Gói Python: `fastapi`, `pydantic`, `joblib`.
- **Tùy chọn:** dữ liệu thật `Dataset/` (`p00001`) cho smoke test và checkpoint trong `models/` hoặc `artifacts/`.
- **Chỉ phục vụ kiểm thử:** `tempfile`, `unittest.mock.patch`, dữ liệu giả lập cục bộ.

## 4. Cách sử dụng
Chạy từ thư mục gốc `Code_Analysis`:

```powershell
.venv\Scripts\python.exe -m unittest discover -s tests/architecture_api -p "test_*.py" -v
```

## 5. Lưu ý & giới hạn thực tế
- Một số kiểm tra trong `test_refactored_architecture.py` và `test_testcase_loader.py` đọc trực tiếp cấu trúc thư mục `models/`, `artifacts/`, `app/static/` và `Dataset/` (chỉ đọc, không sửa đổi).
