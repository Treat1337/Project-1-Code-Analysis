# `app/api/` — Các Router Endpoint của FastAPI

## 1. Mục đích thư mục
Chứa các router HTTP/API được `app/main.py` đăng ký (`problems`, `judge`, `ai`, `admin_rag`). Thư mục được **giữ phẳng** (không chia thêm thư mục con) vì chỉ có 4 module nghiệp vụ — nếu tách tiếp sẽ tạo ra các thư mục chỉ chứa 1 file.

## 2. Danh sách file

| File | Chức năng chính | Đầu vào / Đầu ra | Ghi chú |
|---|---|---|---|
| `__init__.py` | Đánh dấu Python package | Không có | File trống |
| `admin_rag.py` | Endpoint quản trị (bảo vệ bằng admin RBAC) cho taxonomy, kiểm chứng Owen annotations và quản lý tài liệu RAG | `Request`, `UploadFile`, JSON -> JSON | Phụ thuộc `db_store`, `label_rag`, `label_verifier`, `owen_annotator`, `taxonomy` |
| `ai.py` | Endpoint phân tích AI/ML (`/api/models/predict`, `/analyze`, `/classify`, `/feedback`, `/api/ai-feedback`, `/api/analysis/owen-rag`) | `ClassifyRequest`, JSON -> JSON | Phụ thuộc `classifier`, `neural_classifier`, `owen_rag_pipeline`, `feedback`, `localization`, `problem_constraints` |
| `judge.py` | Endpoint biên dịch/chạy C++ (`/api/run`, `/run`) với Docker sandbox và tùy chọn fallback cục bộ | `ApiRunRequest` / `RunRequest` / `AnalyzeRequest` -> JSON | Phụ thuộc `cpp_runner`, `judge_verdict`, `problem_constraints`, `testcase_loader` |
| `problems.py` | Endpoint danh sách bài toán, chi tiết bài toán và giới hạn (`/api/problems`, `/api/problem/{id}`, `/api/problems/{id}/limits`) | `problem_id` -> JSON | Phụ thuộc `dataset_loader`, `problem_constraints`, `testcase_loader` |

## 3. Dependencies & cấu hình liên quan
- **Bắt buộc:** `fastapi`, `pydantic`, `app.config`, `app.schemas.schemas`, `app.services.*`.
- **Tùy chọn:** Docker daemon (sandbox thực thi C++), Ollama (LLM feedback / Owen), checkpoint ML trong `models/` hoặc `artifacts/`.
- **Chỉ phục vụ kiểm thử:** được import trực tiếp bởi các test trong `tests/architecture_api/`, `tests/sandbox_execution/` và `tests/labeling_rag/`.

## 4. Cách sử dụng
Chạy từ thư mục gốc `Code_Analysis`:

```powershell
# Khởi động FastAPI chính (hoặc wrapper server:app)
.venv\Scripts\python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8001
.venv\Scripts\python.exe -m uvicorn server:app --host 127.0.0.1 --port 8000 --reload
```

## 5. Lưu ý & giới hạn thực tế
- Giữ nguyên cấu trúc phẳng theo nguyên tắc tránh chia vụn thư mục chỉ chứa 1 file.
- Khi `ALLOW_LOCAL_EXECUTION_FALLBACK=false`, `/api/run` trả HTTP `503` nếu Docker sandbox không sẵn sàng.
