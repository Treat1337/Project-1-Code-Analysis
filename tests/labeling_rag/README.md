# `tests/labeling_rag/` — Kiểm thử Owen, Label-based RAG & Gán nhãn 2 giai đoạn

## 1. Mục đích thư mục
Kiểm thử taxonomy 18 nhãn cố định, kiểm chứng đầu ra **Owen**, cô lập/truy xuất **RAG theo nhãn**, quyền quản trị RBAC, khả năng chịu lỗi/sửa JSON khi gọi Ollama, và quy trình gán nhãn chính 2 giai đoạn (`models` -> `owen`).

## 2. Danh sách file

| File | Chức năng chính | Đầu vào / Đầu ra | Ghi chú |
|---|---|---|---|
| `__init__.py` | Đánh dấu Python package cho `unittest discover` | Không có | File trống |
| `test_owen_rag_system.py` | Kiểm thử taxonomy 18 nhãn, validate Owen, batch resume, RAG isolation/dedup/CRUD/docx, pipeline Owen+RAG, admin RBAC API và ghi đè compiler diagnostic | SQLite tạm + mock LLM/request | `unittest.TestCase` |
| `test_owen_stability.py` | Kiểm thử sửa JSON từ Ollama, retry khi truncation, fallback an toàn khi JSON hỏng hoặc Ollama/RAG không khả dụng | Mock HTTP/Ollama | `unittest.TestCase` |
| `test_two_stage_labeling.py` | Kiểm thử chuẩn hóa nhãn chính (`primary_label`), stage `models` (từng model độc lập), validation nhãn Owen và chuẩn hóa lỗi `SYNTAX_*` | Request mẫu + mock predictors | `unittest.TestCase` |

## 3. Dependencies & cấu hình liên quan
- **Bắt buộc:**
  - Module nội bộ: `app.api.admin_rag`, `app.api.ai`, `app.main`, `app.schemas.schemas`, `app.services.db_store`, `app.services.evaluation`, `app.services.label_rag`, `app.services.label_verifier`, `app.services.owen_annotator`, `app.services.owen_rag_pipeline`, `app.services.taxonomy`.
  - Gói Python: `fastapi`, `starlette`, `sqlite3`, `zipfile`.
- **Tùy chọn:** không yêu cầu Ollama đang chạy (toàn bộ cuộc gọi ngoài được mock).
- **Chỉ phục vụ kiểm thử:** cơ sở dữ liệu SQLite tạm thời và dữ liệu mẫu nội tuyến.

## 4. Cách sử dụng
Chạy từ thư mục gốc `Code_Analysis`:

```powershell
.venv\Scripts\python.exe -m unittest discover -s tests/labeling_rag -p "test_*.py" -v
```

## 5. Lưu ý & giới hạn thực tế
- **Lỗi có sẵn trước refactor:** `test_two_stage_labeling.TwoStageLabelingTests.test_owen_rejects_noncanonical_primary_label` đang `FAIL` với `AssertionError: 'unknown' is not None`.
- Không ghi dữ liệu vào database thật của `backend/data/`.
