# `app/` — FastAPI Application, Web UI & AI Inference Service

## 1. Giới thiệu

Thư mục `app/` là thành phần lõi phía Python của nền tảng **Code_Analysis**, được xây dựng trên **FastAPI**. Thư mục này đảm nhiệm đồng thời hai vai trò: phục vụ giao diện web tĩnh (**Frontend** tại `app/static/`), cung cấp API danh sách bài toán, biên dịch/chạy mã C++ và điều phối dịch vụ suy luận AI (**ASTNN**, **CodeBERT**, **CodeClassifier**, **Owen + Label-based RAG**).

---

## 2. Vai trò trong hệ thống

Trong kiến trúc vận hành mặc định (khởi chạy qua `start_all.py`), `app/main.py` được chạy thành hai tiến trình uvicorn độc lập để tách tải:

1. **Web UI & Compiler Service (cổng `8000`, qua wrapper `server.py`):**
   - Phục vụ giao diện người dùng (`app/static/index.html`, CSS, JS).
   - Cung cấp danh sách và chi tiết bài toán từ `Dataset/Project_CodeNet` và `Dataset/TestCase`.
   - Biên dịch và thực thi mã nguồn C++ (`POST /api/run`, `POST /analyze`, `POST /run`) qua Docker sandbox (`runner/`) hoặc fallback `g++` cục bộ.
   - Cung cấp các API phân tích Owen + Label-based RAG (`POST /api/analysis/owen-rag`, `POST /api/ai-feedback`) và API quản trị Taxonomy/RAG (`app/api/admin_rag.py`).
2. **AI Model Inference Service (cổng `8001`, chạy `app.main:app`):**
   - Nhận yêu cầu từ Go Backend (`backend/`) qua endpoint `POST /api/models/predict`.
   - Thực thi suy luận phân loại nhãn lỗi bằng 3 model: **ASTNN**, **CodeBERT**, **CodeClassifier** (`stage="models"`) hoặc phân tích **Owen + RAG** (`stage="owen"`).

> **Lưu ý:** Có thể chạy đơn lẻ `app/main.py` trên cổng `8000` (qua `python run.py`) nếu không sử dụng tính năng đăng nhập và lưu lịch sử của Go Backend.

---

## 3. Cấu trúc thư mục

```text
app/
├── __init__.py
├── config.py                   # Cấu hình tập trung (đường dẫn, biến môi trường, giới hạn thực thi)
├── main.py                     # FastAPI app factory, CORS, khởi tạo taxonomy/RAG, gắn router & static
├── models.py                   # Re-export backward-compatible cho app/schemas/schemas.py
├── api/                        # Tầng HTTP Router (FastAPI APIRouter)
│   ├── __init__.py
│   ├── problems.py             # GET /api/problems, GET /api/problem/{problem_id}
│   ├── judge.py                # POST /api/run, POST /analyze, POST /run
│   ├── ai.py                   # POST /api/models/predict, /api/analysis/owen-rag, /api/ai-feedback, /feedback
│   └── admin_rag.py            # API Taxonomy, duyệt Owen annotations & quản lý tài liệu RAG (Admin)
├── schemas/
│   ├── __init__.py
│   └── schemas.py              # Pydantic request/response schemas
├── services/                   # Tầng nghiệp vụ, thực thi C++, nạp dataset & suy luận AI
│   ├── astnn_model.py          # Kiến trúc ASTNN + Tree-LSTM và logic suy luận từ checkpoint
│   ├── security.py             # Bảo vệ route nội bộ (loopback / X-Internal-Api-Key / session)
│   ├── codebert_model.py       # Lớp suy luận CodeBERT từ checkpoint HuggingFace/PyTorch
│   ├── classifier.py           # CodeClassifier (HashingVectorizer+SGD / TF-IDF+LogReg)
│   ├── classifier.py           # CodeClassifier (TF-IDF + static features / neural wrapper)
│   ├── codebert_model.py       # Mô hình CodeBERT + 16 static features
│   ├── neural_classifier.py    # Wrapper TrainedCodeClassifier điều phối ASTNN / CodeBERT
│   ├── code_preprocessing.py   # Làm sạch mã C++ và trích xuất 16 static features
│   ├── cpp_runner.py           # Thực thi C++ trong Docker sandbox hoặc fallback g++ cục bộ
│   ├── runner.py               # Kiểm tra trạng thái Docker runner
│   ├── dataset_loader.py       # Đọc mô tả bài toán và lời giải tham chiếu Project_CodeNet
│   ├── testcase_loader.py      # Nạp testcase từ Dataset/TestCase hoặc derived/input_output
│   ├── problem_catalog.py      # Danh mục bài toán (dùng cho UI phụ trợ)
│   ├── problem_constraints.py  # Trích xuất ràng buộc thời gian/bộ nhớ và context bài toán
│   ├── db_store.py             # Kết nối SQLite dùng chung cho taxonomy, annotations và RAG
│   ├── taxonomy.py             # Quản lý danh mục nhãn lỗi chuẩn (Owen taxonomy)
│   ├── label_rag.py            # Kho tri thức và truy xuất RAG cô lập theo từng label_id
│   ├── owen_annotator.py       # Gọi Ollama/OpenAI-compatible LLM để gán nhãn Owen
│   ├── owen_rag_pipeline.py    # Pipeline phân tích end-to-end Owen + Label-based RAG
│   ├── label_verifier.py       # Duyệt, chỉnh sửa và xuất dataset nhãn đã xác minh
│   ├── primary_labels.py       # Định nghĩa tập nhãn chính (PRIMARY_LABELS)
│   ├── ollama_client.py        # Client giao tiếp Ollama API
│   ├── feedback.py             # Sinh phản hồi LLM qua endpoint /feedback
│   ├── localization.py         # Định vị dòng/vị trí lỗi từ compiler diagnostics
│   ├── evaluation.py           # Hàm đánh giá chất lượng Owen & RAG
│   ├── knowledge_tracing.py    # Theo dõi tiến trình học tập (Knowledge Tracing)
│   ├── misconception_detection.py # Phân tích lỗi nhận thức (Misconception)
│   ├── retrieval.py            # Tìm kiếm tri thức từ Dataset/knowledge.json
│   └── codenet_retrieval.py    # Truy xuất bài nộp tương đồng từ CodeNet
└── static/                     # Giao diện Web Frontend (Vanilla HTML/CSS/JS)
    ├── index.html              # Trang giao diện chính
    ├── css/style.css           # Giao diện Dark Theme
    └── js/
        ├── app.js              # Logic gọi API (8000 & 8080), quản lý phiên, submit, AI feedback
        ├── editor.js           # Trình soạn thảo code
        └── i18n/               # Đa ngôn ngữ (en.js, vi.js, index.js)
```

---

## 4. Giải thích các file và module quan trọng

| File/Folder | Chức năng | Vai trò cụ thể |
|---|---|---|
| `app/main.py` | Entry point FastAPI | Khởi tạo `FastAPI`, cấu hình CORS cho `localhost`/`127.0.0.1`, seed taxonomy & RAG mặc định, đăng ký 4 router và mount `app/static/`. |
| `app/config.py` | Cấu hình tập trung | Tính toán đường dẫn từ `PROJECT_ROOT`, đọc biến môi trường cho LLM, Docker sandbox, checkpoint models và SQLite (`APP_DB_PATH`). |
| `app/api/problems.py` | API bài toán | Cung cấp `GET /api/problems` và `GET /api/problem/{problem_id}` để Frontend hiển thị đề bài và testcase mẫu. |
| `app/api/judge.py` | API biên dịch & chấm bài | Xử lý `POST /api/run` (chạy 1 testcase hoặc `run_all` khi Submit), chuẩn hóa output, phát hiện boilerplate chưa sửa. |
| `app/api/ai.py` | API suy luận AI | Xử lý `POST /api/models/predict` (gọi ASTNN, CodeBERT, CodeClassifier hoặc Owen), `POST /api/analysis/owen-rag`, `POST /api/ai-feedback`. |
| `app/api/admin_rag.py` | API quản trị RAG & nhãn | Quản lý taxonomy (`/api/taxonomy/labels`), duyệt annotation và CRUD tài liệu RAG (`/api/admin/rag/documents`). |
| `app/services/neural_classifier.py` | Điều phối neural model | Đọc `model.json` tại `ASTNN_MODEL_DIR` hoặc `CODEBERT_MODEL_DIR` và nạp `TrainedASTNNModel` / `TrainedCodeBERTModel`. |
| `app/services/db_store.py` | Kết nối SQLite chia sẻ | Đảm bảo các bảng taxonomy, `error_labels`, `rag_documents` tồn tại trên cùng DB `backend/data/code_analysis.db` mà không ảnh hưởng bảng của Go. |
| `app/static/js/app.js` | Frontend controller | Giao tiếp trực tiếp với `API_BASE` (`http://127.0.0.1:8000`) cho bài toán/Owen-RAG và `AUTH_API_BASE` (`http://127.0.0.1:8080`) cho auth/run/submit. |

---

## 5. Luồng hoạt động

### Luồng hiển thị và chạy/nộp bài từ Frontend (`app/static/js/app.js`)
1. Trình duyệt tải `http://127.0.0.1:8000/`, `app.js` gọi `GET /api/problems` và `GET /api/problem/{id}` tới cổng `8000`.
2. Khi người dùng nhấn **Run** hoặc **Submit** (đã đăng nhập), `app.js` gửi `POST /api/code/run` hoặc `POST /api/code/submit` kèm CSRF token tới **Go Backend** (`http://127.0.0.1:8080`).
3. Go Backend gọi sang cổng `8000` (`POST /api/run`) để biên dịch/chạy C++ và gọi sang cổng `8001` (`POST /api/models/predict` với `stage="models"`) để lấy nhãn lỗi từ 3 model.
4. Khi người dùng yêu cầu phân tích AI chuyên sâu trên giao diện, `app.js` gọi `POST /api/submissions/{id}/ai-analysis` (cổng `8080`) hoặc `POST /api/analysis/owen-rag` (cổng `8000`).

---

## 6. Dependency và môi trường

- **Python:** 3.10+ (khuyến nghị cài trong `.venv` tại thư mục gốc).
- **Thư viện web & cơ bản** (`requirements.txt`): `fastapi`, `uvicorn[standard]`, `requests`, `scikit-learn` (và `streamlit`, `streamlit-ace` nếu dùng `ui.py`).
- **Thư viện AI/ML** (`requirements-ml.txt`): `torch`, `transformers`, `tree-sitter`, `tree-sitter-cpp` (bắt buộc để chạy ASTNN và CodeBERT).
- **Công cụ hệ thống:**
  - `g++` (MinGW-w64 trên Windows hoặc GCC trên Linux) để biên dịch C++.
  - `Docker` (tùy chọn ở `development`, khuyến nghị ở `production` với image `code-analysis-runner:latest`).
  - `Ollama` (tùy chọn) nếu sử dụng LLM cục bộ `qwen3.5:4b` cho Owen + RAG.

---

## 7. Cấu hình

`app/config.py` đọc cấu hình qua biến môi trường (có thể đặt trong `.env` ở thư mục gốc hoặc export vào shell, tham khảo `.env.example`):

| Biến môi trường | Mặc định | Ý nghĩa |
|---|---|---|
| `HOST` / `PORT` | `127.0.0.1` / `8000` | Địa chỉ lắng nghe mặc định (chỉ loopback) khi chạy qua `run.py` hoặc `server.py`. |
| `APP_DB_PATH` | `backend/data/code_analysis.db` | Đường dẫn file SQLite dùng chung với Go Backend. |
| `CODEBERT_MODEL_DIR` | `models/codebert` | Thư mục chứa checkpoint CodeBERT (fallback `artifacts/code-models/codebert`). |
| `ASTNN_MODEL_DIR` | `models/astnn` | Thư mục chứa checkpoint ASTNN (fallback `artifacts/code-models/astnn`). |
| `CLASSIFIER_MODEL_PATH` | `models/classifier/model.joblib` | Đường dẫn model CodeClassifier. |
| `QWEN_ENABLED` | `1` | Bật/tắt tích hợp Ollama cục bộ. |
| `QWEN_BASE_URL` / `QWEN_MODEL` | `http://127.0.0.1:11434` / `qwen3.5:4b` | URL và tên model Ollama. |
| `QWEN_NUM_PREDICT` / `QWEN_TIMEOUT_SECONDS` | `1024` / `75` | Giới hạn token sinh và timeout mặc định cho Owen/Ollama (giảm độ trễ GPU 6 GB). |
| `INTERNAL_API_KEY` | rỗng | Khóa tùy chọn cho header `X-Internal-Api-Key` (dùng với `require_internal_or_loopback`). |
| `DOCKER_SECCOMP_PROFILE` | `runner/seccomp_sandbox.json` | Đường dẫn custom seccomp profile gắn vào Docker Sandbox. |
| `AI_API_KEY` / `AI_BASE_URL` / `AI_MODEL` | rỗng / OpenAI URL / `gpt-4o-mini` | Cấu hình LLM ngoài tương thích OpenAI (không lưu key thật vào tài liệu). |
| `APP_ENV` | `development` | Môi trường chạy (`development` hoặc `production`). |
| `ALLOW_LOCAL_EXECUTION_FALLBACK` | `true` (dev) / `false` (prod) | Cho phép fallback sang `g++` cục bộ nếu không có Docker. |

---

## 8. Cách khởi tạo

Thực hiện tại thư mục gốc repository `Code_Analysis`:

```powershell
# Tạo virtual environment và cài dependencies
python -m venv .venv
.venv\Scripts\pip install -r requirements.txt
.venv\Scripts\pip install -r requirements-ml.txt
```

Nếu dùng LLM cục bộ với Ollama:
```powershell
ollama pull qwen3.5:4b
```

---

## 9. Cách chạy

- **Chạy đầy đủ hệ thống** (khuyến nghị, khởi động cả cổng `8000`, `8001` và Go Backend `8080`):
  ```powershell
  .venv\Scripts\python.exe start_all.py
  ```
- **Chạy thủ công dịch vụ Web UI + Compiler (cổng `8000`):**
  ```powershell
  .venv\Scripts\python.exe -m uvicorn server:app --host 127.0.0.1 --port 8000 --reload
  ```
- **Chạy thủ công dịch vụ AI Model (cổng `8001`):**
  ```powershell
  .venv\Scripts\python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8001
  ```
- **Chạy đơn lẻ không qua Go Backend** (tự động kiểm tra `g++` và Ollama):
  ```powershell
  .venv\Scripts\python.exe run.py
  ```

---

## 10. Cách kiểm tra hoạt động

- Kiểm tra health check của FastAPI:
  ```powershell
  curl http://127.0.0.1:8000/health
  curl http://127.0.0.1:8001/health
  ```
  Kết quả mong đợi: JSON có `"status": "ok"`, thông tin `runner`, `active_labels_count`, và trạng thái `owen`.
- Mở trình duyệt tới `http://127.0.0.1:8000/` để kiểm tra giao diện web và danh sách bài toán, hoặc `http://127.0.0.1:8000/docs` để xem tài liệu Swagger OpenAPI.

---

## 11. Các lỗi thường gặp

| Lỗi | Nguyên nhân | Cách khắc phục |
|---|---|---|
| `g++ compiler not found` / biên dịch lỗi | Chưa cài `g++` hoặc chưa thêm vào `PATH` và không có Docker | Cài MinGW-w64 (Windows) hoặc `g++` (Linux), hoặc build Docker runner image `code-analysis-runner:latest`. |
| Model trả về `available: false` | Thiếu checkpoint trong `models/` hoặc thiếu `torch`/`transformers`/`tree-sitter` | Cài đủ `requirements-ml.txt` và kiểm tra các file trong `models/astnn`, `models/codebert`, `models/classifier`. |
| Không kết nối được Ollama (`QWEN_BASE_URL`) | Dịch vụ Ollama chưa chạy hoặc chưa pull model `qwen3.5:4b` | Chạy `ollama serve` và `ollama pull qwen3.5:4b`. |
| `sqlite3.OperationalError: database is locked` | Nhiều tiến trình ghi đồng thời hoặc DB chưa khởi tạo schema | Đảm bảo Go Backend chạy migration trước hoặc kiểm tra quyền ghi vào `backend/data/code_analysis.db`. |

---

## 12. Liên kết đến tài liệu của các thành phần liên quan

- [WEB_RUNTIME_FILES.md](../WEB_RUNTIME_FILES.md) — Danh mục đầy đủ file/folder vận hành web và hướng dẫn khởi chạy toàn hệ thống.
- [backend/README.md](../backend/README.md) — Tài liệu Go Backend (Auth, Session, SQLite, Run/Submit proxy).
- [models/README.md](../models/README.md) — Tài liệu các checkpoint AI model (`astnn`, `codebert`, `classifier`).
- [scripts/README.md](../scripts/README.md) — Tài liệu các script huấn luyện, chuẩn bị dữ liệu và đánh giá.
- [testcase_generator/README.md](../testcase_generator/README.md) — Tài liệu công cụ sinh testcase cho `Dataset/TestCase`.
