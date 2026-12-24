# `backend/` — Go Backend (Authentication, Session, SQLite & Code/AI Orchestration)

## 1. Giới thiệu

Thư mục `backend/` chứa dịch vụ **Go Backend** (viết bằng Go 1.23+, module `code-analysis-backend`), chịu trách nhiệm quản lý người dùng, xác thực phiên đăng nhập, bảo vệ CSRF/Rate Limit, lưu trữ lịch sử bài nộp vào **SQLite (WAL mode)** và điều phối luồng **Run / Submit / AI Analysis** giữa Frontend và các dịch vụ Python FastAPI (`app/`).

---

## 2. Vai trò trong hệ thống

- Lắng nghe mặc định tại `http://127.0.0.1:8080`.
- Là cổng giao tiếp chính cho mọi thao tác cần xác thực từ trình duyệt (`AUTH_API_BASE` trong `app/static/js/app.js`):
  - Đăng ký, đăng nhập, đăng xuất, đổi mật khẩu.
  - Chạy thử code (`POST /api/code/run`) -> gọi sang **Compiler Service** (`http://127.0.0.1:8000/api/run`).
  - Nộp bài (`POST /api/code/submit`) -> gọi **Compiler Service** (`run_all=true`), sau đó gọi **AI Service** (`http://127.0.0.1:8001/api/models/predict` với `stage="models"`), tính đồng thuận nhãn (consensus) và lưu kết quả vào SQLite.
  - Phân tích Owen + RAG theo bài nộp (`POST /api/submissions/{id}/ai-analysis`) -> gọi **AI Service** với `stage="owen"` và lưu annotation vào SQLite.
  - Truy vấn lịch sử bài nộp, thống kê lỗi, trạng thái bài toán và cài đặt hiển thị nhãn lỗi của tài khoản.

---

## 3. Cấu trúc thư mục

```text
backend/
├── .env.example                # Mẫu biến môi trường cho Go Backend
├── go.mod                      # Khai báo Go module và dependencies (Go 1.23)
├── go.sum                      # Checksum dependencies
├── cmd/
│   ├── server/
│   │   └── main.go             # Entry point chính khởi động Go Backend HTTP server
│   └── loadtest/
│       └── main.go             # Công cụ load test hiệu năng backend (không dùng khi chạy web)
├── data/
│   └── code_analysis.db        # File cơ sở dữ liệu SQLite chính (tự tạo khi chạy nếu chưa có)
├── backups/                    # Thư mục lưu bản sao lưu SQLite định kỳ (VACUUM INTO)
├── migrations/
│   ├── embed.go                # Embed các file *.sql vào binary Go bằng //go:embed
│   ├── 001_init.sql            # Bảng users, sessions, submissions
│   ├── 002_submissions_index.sql
│   ├── 003_submission_request_id.sql
│   ├── 004_owen_rag_taxonomy.sql
│   ├── 005_error_annotations.sql
│   ├── 006_error_analysis_runs.sql
│   ├── 007_submission_labels.sql
│   ├── 008_verdict_consensus_owen.sql
│   └── rollback/               # Script rollback thủ công (không tự động chạy)
├── internal/
│   ├── config/config.go        # Đọc .env và biến môi trường
│   ├── database/
│   │   ├── sqlite.go           # Mở SQLite với WAL, foreign_keys, busy_timeout và WithTx retry
│   │   ├── migrate.go          # Tự động chạy migrations theo thứ tự khi khởi động
│   │   └── backup.go           # BackupScheduler sao lưu định kỳ bằng VACUUM INTO
│   ├── handlers/
│   │   ├── auth_handler.go     # Register, Login, Logout, Me, ChangePassword, CSRF
│   │   ├── code_handler.go     # Run, Submit
│   │   ├── submission_handler.go # Lịch sử submission, stats, annotations, ai-analysis, settings
│   │   └── health_handler.go   # GET /healthz, GET /api/health
│   ├── middleware/
│   │   ├── auth.go             # RequireAuth kiểm tra session cookie ca_session
│   │   ├── csrf.go             # CSRFProtect kiểm tra double-submit cookie/header
│   │   ├── cors.go             # CORS cho phép credentials từ ALLOWED_ORIGINS
│   │   ├── rate_limit.go       # Giới hạn tần suất cho login/register
│   │   └── logging.go          # Ghi log HTTP request
│   ├── models/                 # Struct dữ liệu: user, session, submission, error_annotation, primary_labels
│   ├── repositories/           # Truy vấn SQLite: user_repo, session_repo, submission_repo, error_annotation_repo
│   ├── routes/routes.go        # Đăng ký toàn bộ HTTP routes và chuỗi middleware
│   └── services/
│       ├── auth_service.go     # Hash mật khẩu (Argon2id), tạo/xác thực session token (HMAC-SHA256/SHA-256)
│       ├── code_service.go     # Điều phối Run, Submit, AI Analysis, lưu DB và đồng thuận nhãn
│       ├── compiler_client.go  # HTTP client gọi FastAPI /api/run
│       ├── ai_client.go        # HTTP client gọi FastAPI /api/models/predict
│       └── primary_labels.go   # Chuẩn hóa và đối chiếu nhãn lỗi chính
├── tests/                      # Integration tests (auth, submit, concurrent, WAL backup, ...)
└── loadtest_run/               # Dữ liệu/kết quả chạy load test (không dùng khi chạy web)
```

---

## 4. Giải thích các file và module quan trọng

| File/Folder | Chức năng | Vai trò cụ thể |
|---|---|---|
| `cmd/server/main.go` | Entry point | Nạp `.env`, mở SQLite, chạy migrations, khởi tạo repositories/services/handlers, bật BackupScheduler, dọn session hết hạn mỗi 15 phút và chạy HTTP server. |
| `internal/config/config.go` | Cấu hình | Đọc `backend/.env` và biến môi trường (server, SQLite, cookie, rate limit, URL/timeout cho Compiler & AI Service). |
| `internal/routes/routes.go` | Định tuyến API | Gắn toàn bộ endpoint `/healthz`, `/api/health`, `/api/auth/*`, `/api/code/*`, `/api/submissions/*`, `/api/account/*` với middleware `RequireAuth`, `CSRFProtect`, `RateLimiter`, `CORS`, `Logging`. |
| `internal/database/sqlite.go` | SQLite Driver & Tx | Cấu hình `WAL`, `foreign_keys=ON`, `synchronous=NORMAL`, `busy_timeout=5000`, pool tối đa 4 kết nối và retry khi gặp `SQLITE_BUSY`. |
| `internal/database/migrate.go` | Migration tự động | Chạy tuần tự `001`..`011` từ `migrations.FS` và ghi vào bảng `schema_migrations` (`12` bảng nghiệp vụ). |
| `internal/services/auth_service.go` | Xác thực & Session | Băm mật khẩu với Argon2id (`golang.org/x/crypto/argon2`, `m=64 MiB, t=3, p=2`), tạo session token ngẫu nhiên và lưu `token_hash` (HMAC-SHA256 nếu có pepper, hoặc SHA-256) vào bảng `sessions`. |
| `internal/services/code_service.go` | Điều phối Run/Submit/AI | Gọi `CompilerClient` và `AIClient`, tính `ConsensusLabel`/`ConsensusStatus`, lưu `submissions` và `error_annotations`. |
| `internal/services/compiler_client.go` | Giao tiếp Compiler | Gửi HTTP POST tới `COMPILER_SERVICE_URL` + `COMPILER_RUN_PATH` (mặc định `http://127.0.0.1:8000/api/run`). |
| `internal/services/ai_client.go` | Giao tiếp AI Service | Gửi HTTP POST tới `AI_SERVICE_URL` + `AI_PREDICT_PATH` (mặc định `http://127.0.0.1:8001/api/models/predict`). |

---

## 5. Luồng hoạt động

1. **Xác thực & Session:**
   - Client gọi `GET /api/auth/csrf` để nhận CSRF cookie (`ca_csrf`).
   - Khi đăng nhập (`POST /api/auth/login`), server kiểm tra mật khẩu Argon2id, tạo session lưu vào bảng `sessions` và trả HttpOnly cookie (`ca_session`).
   - Các request thay đổi trạng thái (`POST`/`PUT`/`DELETE`) đi qua `CSRFProtect` và `RequireAuth`.
2. **Luồng Submit (`POST /api/code/submit`):**
   - `CodeHandler.Submit` kiểm tra hợp lệ `problem_id` (`^p\d{5}$`), độ dài code (`MAX_CODE_BYTES`).
   - `CodeService` gọi `HTTPCompilerClient.Execute` (`run_all: true`) tới cổng `8000`.
   - Tiếp theo gọi `HTTPAIClient.Predict` (`stage: "models"`) tới cổng `8001` để lấy dự đoán từ ASTNN, CodeBERT, CodeClassifier.
   - Lưu bài nộp vào bảng `submissions` và trả kết quả cho Frontend.
3. **Luồng AI Analysis (`POST /api/submissions/{id}/ai-analysis`):**
   - Khóa theo `submission_id` để tránh chạy trùng lặp đồng thời.
   - Gọi `HTTPAIClient.Predict` (`stage: "owen"`) tới cổng `8001` và lưu chi tiết vào bảng `error_annotations`.

---

## 6. Dependency và môi trường

- **Go:** phiên bản `1.23` trở lên (`go.mod`).
- **Thư viện chính:**
  - `modernc.org/sqlite v1.34.4` (pure-Go SQLite driver, không cần CGO).
  - `golang.org/x/crypto v0.31.0` (băm mật khẩu Argon2id).
- **Dịch vụ phụ thuộc khi vận hành đầy đủ:**
  - Compiler Service (`server.py` / `app.main:app` trên cổng `8000`).
  - AI Service (`app.main:app` trên cổng `8001`).

---

## 7. Cấu hình

Sao chép `backend/.env.example` thành `backend/.env` trước khi chạy. Các biến chính trong `backend/.env`:

| Nhóm | Biến | Mặc định | Ghi chú |
|---|---|---|---|
| Server | `SERVER_HOST`, `SERVER_PORT`, `APP_ENV` | `127.0.0.1`, `8080`, `development` | Địa chỉ và môi trường chạy. |
| SQLite & Backup | `SQLITE_PATH`, `BACKUP_DIR`, `BACKUP_INTERVAL_MINUTES`, `BACKUP_MAX_KEEP` | `./data/code_analysis.db`, `./backups`, `60`, `24` | Đường dẫn DB và lịch sao lưu. |
| Session & Cookie | `COOKIE_NAME`, `CSRF_COOKIE_NAME`, `COOKIE_SECURE`, `COOKIE_SAMESITE`, `SESSION_TTL_HOURS`, `SESSION_TOKEN_PEPPER` | `ca_session`, `ca_csrf`, `false`, `Lax`, `24`, rỗng | `SESSION_TOKEN_PEPPER` là secret tùy chọn (nên đặt qua env khi lên production, không hardcode). |
| CORS & Rate Limit | `ALLOWED_ORIGINS`, `LOGIN_RATE_LIMIT_MAX`, `REGISTER_RATE_LIMIT_MAX` | `http://127.0.0.1:8000,http://localhost:8000`, `5`, `10` | Bảo vệ CORS và brute-force. |
| Downstream Services | `COMPILER_SERVICE_URL`, `COMPILER_RUN_PATH`, `COMPILER_TIMEOUT_SECONDS` | `http://127.0.0.1:8000`, `/api/run`, `45` | Kết nối FastAPI Compiler. |
| AI Service | `AI_SERVICE_URL`, `AI_PREDICT_PATH`, `AI_TIMEOUT_SECONDS`, `PIPELINE_VERSION` | `http://127.0.0.1:8001`, `/api/models/predict`, `60` (code default `180`), `v1` | Kết nối FastAPI AI Models. |

---

## 8. Cách khởi tạo

Thực hiện trong thư mục `backend/`:

```powershell
cd backend
go mod tidy
copy .env.example .env
```

Database SQLite (`./data/code_analysis.db`) và các bảng từ `migrations/*.sql` sẽ được **tự động khởi tạo và migrate** khi chạy `cmd/server/main.go`.

---

## 9. Cách chạy

- **Chạy trực tiếp Go Backend:**
  ```powershell
  cd backend
  go run ./cmd/server
  ```
- **Hoặc khởi động cùng toàn bộ hệ thống** từ thư mục gốc:
  ```powershell
  .venv\Scripts\python.exe start_all.py
  ```

---

## 10. Cách kiểm tra hoạt động

- Kiểm tra endpoint sức khỏe và kết nối SQLite:
  ```powershell
  curl http://127.0.0.1:8080/healthz
  curl http://127.0.0.1:8080/api/health
  ```
  Kết quả mong đợi: HTTP 200 với `{"db":"connected","status":"ok"}`.
- Chạy bộ kiểm thử của Go Backend:
  ```powershell
  cd backend
  go test ./...
  ```

---

## 11. Các lỗi thường gặp

| Lỗi | Nguyên nhân | Cách khắc phục |
|---|---|---|
| `compiler service unavailable` khi Run/Submit | Dịch vụ FastAPI cổng `8000` chưa chạy | Khởi động `server.py` hoặc `start_all.py` và kiểm tra `COMPILER_SERVICE_URL` trong `backend/.env`. |
| `ai service unavailable` khi Submit/AI Analysis | Dịch vụ FastAPI cổng `8001` chưa chạy hoặc timeout | Khởi động `app.main:app` trên cổng `8001`; tăng `AI_TIMEOUT_SECONDS` nếu lần đầu load model chậm. |
| Lỗi `403 Forbidden` (CSRF) từ trình duyệt | Frontend thiếu CSRF token hoặc `ALLOWED_ORIGINS` không khớp | Đảm bảo mở web đúng origin trong `ALLOWED_ORIGINS` (`http://127.0.0.1:8000` hoặc `http://localhost:8000`). |
| Cổng `8080` đã bị chiếm | Tiến trình Go Backend cũ chưa tắt | Tắt tiến trình cũ hoặc đổi `SERVER_PORT` trong `backend/.env`. |

---

## 12. Liên kết đến tài liệu của các thành phần liên quan

- [WEB_RUNTIME_FILES.md](../WEB_RUNTIME_FILES.md) — Danh mục file/folder vận hành web và hướng dẫn khởi chạy toàn hệ thống.
- [app/README.md](../app/README.md) — Tài liệu FastAPI Frontend, Compiler và AI Inference Service.
- [models/README.md](../models/README.md) — Tài liệu các checkpoint model AI.
