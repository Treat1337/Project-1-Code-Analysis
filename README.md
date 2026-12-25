# Nền tảng Hỗ trợ Học Lập trình C++ với AI — Code Analysis Platform

Nền tảng luyện tập lập trình Dark Theme dành riêng cho **C++**, tích hợp kho dữ liệu **Project_CodeNet** (hơn 3.800 bài toán), **AI Feedback** cục bộ (ASTNN + CodeBERT + CodeClassifier), hệ thống tài khoản đầy đủ (**đăng ký / đăng nhập / lịch sử Submit**) và **Go Backend** bảo mật cho xác thực và lưu trữ.

---

## Mục lục

1. [Kiến trúc hệ thống](#kiến-trúc-hệ-thống)
2. [Yêu cầu](#yêu-cầu)
3. [Cài đặt](#cài-đặt)
4. [Cấu hình môi trường](#cấu-hình-môi-trường)
5. [Khởi động](#khởi-động)
6. [Hướng dẫn sử dụng](#hướng-dẫn-sử-dụng)
7. [API Endpoint](#api-endpoint)
8. [Cơ sở dữ liệu SQLite](#cơ-sở-dữ-liệu-sqlite)
9. [Bảo mật](#bảo-mật)
10. [Giới hạn đã biết](#giới-hạn-đã-biết)

---

## Kiến trúc hệ thống

```
┌───────────────────────────────────────────────┐
│              Trình duyệt (Vanilla JS)         │
│         http://127.0.0.1:8000/index.html      │
└───────┬───────────────┬───────────────┬───────┘
        │               │               │
        ▼               ▼               ▼
 ┌─────────────┐ ┌─────────────┐ ┌──────────────┐
 │FastAPI 8000 │ │FastAPI 8001 │ │  Go Backend  │
 │  server.py  │ │ app/main.py │ │  port 8080   │
 │             │ │             │ │              │
 │ - Problems  │ │ - ASTNN     │ │ - Register   │
 │ - Compiler  │ │ - CodeBERT  │ │ - Login      │
 │ - AI Proxy  │ │ - CodeClass │ │ - Logout     │
 │ - index.html│ │ - /predict  │ │ - Run/Submit │
 └──────┬──────┘ └─────────────┘ │ - History    │
        │                        └──────┬───────┘
        ▼                               ▼
   g++ subprocess                  SQLite WAL
   (Docker nếu có)             backend/data/*.db
```

| Dịch vụ | Cổng | Mô tả |
|---------|------|-------|
| FastAPI `server.py` | **8000** | Phục vụ giao diện web, danh sách bài toán, biên dịch & chạy C++, AI feedback proxy |
| FastAPI `app/main.py` | **8001** | Dịch vụ AI cục bộ: ASTNN, CodeBERT, CodeClassifier |
| Go Backend | **8080** | Xác thực, session, Run proxy, Submit + lưu SQLite |

---

## Yêu cầu

| Phần mềm | Phiên bản | Ghi chú |
|---------|-----------|---------|
| Python | 3.10 + | uvicorn, fastapi, torch, transformers, … |
| Go | 1.23 + | Cho Go Backend |
| g++ | MinGW-w64 / GCC | Biên dịch code C++ người dùng |
| Docker | Tùy chọn | Sandbox cô lập khi chạy code (khuyến nghị production) |
| Ollama | Tùy chọn | AI Feedback bổ sung qua LLM cục bộ |

---

## Cài đặt

Dự án có sẵn bộ cài tự động **`install.bat`** + **`install.py`**, tự kiểm tra môi trường, cài các thành phần còn thiếu và in bảng tổng kết sau khi chạy xong.

> **Điều kiện tối thiểu:** đã cài **Python 3.10+** (khuyến nghị 3.12) và có trong `PATH` (khi cài nhớ tick **"Add python.exe to PATH"**). Những thành phần còn lại bộ cài sẽ kiểm tra và hướng dẫn xử lý.

> [!IMPORTANT]
> **Cần chuẩn bị dataset trước khi khởi chạy.** Bộ cài **không** tự tải dataset. Hãy tải [Project CodeNet](https://github.com/IBM/Project_CodeNet) rồi giải nén vào `Dataset/Project_CodeNet/` (xem [Dataset/README.md](Dataset/README.md)). Nếu thiếu, trang web vẫn mở được nhưng **danh sách bài toán sẽ trống**: một bài chỉ hiện ra khi có cả đề bài (`Dataset/Project_CodeNet/problem_descriptions/pXXXXX.html`) và bộ test (`Dataset/TestCase/pXXXXX/` hoặc `Dataset/Project_CodeNet/derived/input_output/data/pXXXXX/`). Nếu giải nén dataset khi server đang chạy, hãy khởi động lại để danh sách được nạp lại.
>
> **Bộ test mặc định chỉ có 1 test mỗi bài.** CodeNet chỉ kèm một cặp `input.txt` / `output.txt` cho mỗi bài, nên chấm bài sẽ kém tin cậy. Để có bộ test đầy đủ hơn (tối đa 10 test/bài, đã xác minh bằng lời giải Accepted chạy trong Docker), hãy chạy công cụ **`testcase_generator`** theo hướng dẫn trong [testcase_generator/README.md](testcase_generator/README.md). Kết quả được ghi vào `Dataset/TestCase/` và được ưu tiên dùng thay cho test mặc định.



### Cách 1 — Cài tự động (khuyến nghị, Windows)

Nhấp đúp **`install.bat`** ở thư mục gốc dự án, hoặc chạy trong terminal:

```bat
cd "Code_Analysis"
install.bat
```

`install.bat` sẽ tìm `python` (hoặc `py -3`), sau đó gọi `install.py` và truyền nguyên các tham số. Trên Linux/macOS (hoặc nếu muốn gọi trực tiếp) thì chạy:

```bash
python install.py
```

#### Các bước bộ cài thực hiện

| Bước | Thành phần | Hành vi |
|------|-----------|---------|
| 1/9 | Hệ điều hành | Kiểm tra Windows 10/11 64-bit (OS khác chỉ báo thông tin) |
| 2/9 | Python | Bắt buộc ≥ 3.10; nếu không đạt thì dừng cài |
| 3/9 | Git | Tùy chọn, chỉ cần khi `git clone`/`git pull` |
| 4/9 | Go | Bắt buộc ≥ 1.23 cho Go Backend; nếu thiếu thì in hướng dẫn cài (`winget install GoLang.Go` hoặc https://go.dev/dl/) |
| 5/9 | g++ | Tùy chọn, dùng làm fallback chạy C++ khi không có Docker |
| 6/9 | Docker Desktop / Engine | Nếu chưa có, **hỏi Y/N** rồi mới cài (qua winget, không được thì dùng bộ cài chính thức). Nếu đã cài nhưng Engine chưa chạy thì đề nghị mở Docker Desktop và chờ tối đa 120s |
| 7/9 | Ollama | Nếu chưa có, **hỏi Y/N** rồi mới cài. Nếu service chưa chạy thì tự chạy `ollama serve` (`QWEN_BASE_URL`, mặc định `http://127.0.0.1:11434`) |
| 8/9 | AI Models | Kiểm tra checkpoint cục bộ `models/astnn/`, `models/codebert/`, `models/classifier/` và model Ollama `QWEN_MODEL` (mặc định `qwen3.5:4b`). Nếu thiếu model Ollama thì **hỏi Y/N** trước khi `ollama pull` |
| 9/9 | Dependencies & cấu hình | Tạo `.env` và `backend/.env` từ `.env.example` (nếu chưa có), tạo `.venv`, cài `requirements.txt`, hỏi có cài `requirements-ml.txt` (torch, transformers, tree-sitter) không, chạy `go mod download` trong `backend/`, tạo thư mục `backend/data/` |
| — | Docker Build | Nếu Engine đã sẵn sàng và chưa có image thì build `code-analysis-runner:latest` (`RUNNER_IMAGE`) từ `runner/Dockerfile` |

Cuối cùng bộ cài in **bảng tổng kết** (Thành công / Thất bại / Bỏ qua / Thiếu / Cảnh báo), kèm nguyên nhân, hướng xử lý và chức năng bị ảnh hưởng của từng thành phần.

#### Tham số dòng lệnh

| Tham số | Tác dụng |
|---------|----------|
| `--check-only` | Chỉ kiểm tra, không cài, không tải, không build gì |
| `--yes` | Tự động trả lời **Y** cho mọi câu hỏi cài đặt / tải model (CI, kiểm thử) |
| `--no` | Tự động trả lời **N** cho mọi câu hỏi (không dùng chung với `--yes`) |
| `--skip-docker` | Bỏ qua bước chờ Docker Engine và build runner image |
| `--skip-ollama` | Bỏ qua bước khởi động Ollama và tải model |

Ví dụ:

```bat
install.bat --check-only
install.bat --yes --skip-ollama
python install.py --no --skip-docker
```

#### Mã thoát

| Mã | Ý nghĩa |
|----|---------|
| `0` | Hoàn tất, không có thành phần nào **Thất bại** |
| `1` | Có ít nhất một thành phần **Thất bại** (xem bảng tổng kết) |
| `130` | Người dùng hủy bằng **Ctrl+C** |

> [!NOTE]
> **An toàn dữ liệu:** bộ cài **không** cài đè hay cài lại Docker Desktop/Ollama đã có, **không** ghi đè `.env` có sẵn, và **không** xóa container, image, volume, database SQLite, dataset hay model. Bộ cài chạy được với đường dẫn có dấu tiếng Việt hoặc khoảng trắng.

> [!TIP]
> - Thiếu **Docker** thì không chạy được C++ trong sandbox (ở môi trường development vẫn còn fallback `g++` nếu máy có).
> - Thiếu **Ollama** hoặc model `qwen3.5:4b` thì AI Feedback / phân tích Owen không có LLM cục bộ; ASTNN, CodeBERT, CodeClassifier vẫn chạy độc lập.
> - Dự án **không** dùng `docker-compose` và **không** cần Node.js/npm (frontend là HTML/CSS/Vanilla JS).

Cài xong thì khởi động hệ thống bằng `python start_all.py` (xem mục [Khởi động](#khởi-động)).

### Cách 2 — Cài thủ công

**1. Mở thư mục dự án**

```bash
cd "Code_Analysis"
```

**2. Tạo virtual environment và cài Python dependencies**

```bash
python -m venv .venv
# Windows
.venv\Scripts\pip install -r requirements.txt
.venv\Scripts\pip install -r requirements-ml.txt   # ASTNN / CodeBERT (tùy chọn)
# Linux / macOS
.venv/bin/pip install -r requirements.txt
.venv/bin/pip install -r requirements-ml.txt
```

**3. Cài Go 1.23+** từ https://go.dev/dl/ rồi kiểm tra bằng `go version`.

**4. Tải Go dependencies cho Backend**

```bash
cd backend
go mod download
cd ..
```

**5. Tạo file cấu hình**

```bash
# Windows
copy .env.example .env
copy backend\.env.example backend\.env
# Linux / macOS
cp .env.example .env
cp backend/.env.example backend/.env
```

Chỉnh `backend/.env` nếu cần (xem mục [Cấu hình môi trường](#cấu-hình-môi-trường)).

**6. (Tùy chọn) Docker sandbox runner**

```bash
docker build -t code-analysis-runner:latest runner
```

**7. (Tùy chọn) Ollama + model LLM**

```bash
ollama serve
ollama pull qwen3.5:4b
```

---

## Cấu hình môi trường

File: `backend/.env`

| Biến | Mặc định | Mô tả |
|------|----------|-------|
| `SERVER_PORT` | `8080` | Cổng Go Backend |
| `SQLITE_PATH` | `./data/code_analysis.db` | Đường dẫn SQLite |
| `COOKIE_SECURE` | `false` | `true` cho production HTTPS |
| `SESSION_TTL_HOURS` | `24` | Thời gian sống của session (giờ) |
| `COMPILER_SERVICE_URL` | `http://127.0.0.1:8000` | URL FastAPI server.py |
| `COMPILER_RUN_PATH` | `/api/run` | Đường dẫn endpoint chạy code |
| `COMPILER_TIMEOUT_SECONDS` | `15` | Timeout biên dịch/chạy (giây) |
| `AI_SERVICE_URL` | `http://127.0.0.1:8001` | URL FastAPI app/main.py |
| `AI_PREDICT_PATH` | `/api/models/predict` | Đường dẫn endpoint AI |
| `AI_TIMEOUT_SECONDS` | `20` | Timeout gọi AI (giây) |
| `MAX_CODE_BYTES` | `65536` | Giới hạn kích thước code (bytes) |
| `PIPELINE_VERSION` | `v1` | Phiên bản pipeline AI |

> **Lưu ý:** Không commit file `.env` lên git. File này đã có trong `.gitignore`.

---

## Khởi động

### Cách 1 — Script tự động (khuyến nghị)

```bash
python start_all.py
```

Script sẽ tự động:
- Kiểm tra Python venv, Go, g++, file `.env`
- Tạo `.env` từ `.env.example` nếu chưa có
- Khởi động cả 3 dịch vụ và in log theo màu
- Nhấn **Ctrl+C** để dừng tất cả

### Cách 2 — Khởi động thủ công (3 terminal)

**Terminal 1 — FastAPI server.py (port 8000)**
```bash
.venv\Scripts\python -m uvicorn server:app --host 127.0.0.1 --port 8000 --reload
```

**Terminal 2 — FastAPI AI Service (port 8001)**
```bash
.venv\Scripts\python -m uvicorn app.main:app --host 127.0.0.1 --port 8001
```

**Terminal 3 — Go Backend (port 8080)**
```bash
cd backend
go run ./cmd/server
```

### Truy cập

Mở trình duyệt tại: **http://127.0.0.1:8000**

> SQLite database được tạo tự động tại `backend/data/code_analysis.db` khi Go Backend khởi động lần đầu.  
> Backup được lưu tại `backend/backups/` (mặc định mỗi 60 phút qua `BACKUP_INTERVAL_MINUTES=60`).

---

## Hướng dẫn sử dụng

### Đăng ký tài khoản

1. Nhấn nút **Login** ở góc phải Toolbar.
2. Chuyển tab **Register**.
3. Nhập **Username** (3–50 ký tự), **Email** (tùy chọn), **Password** (8+ ký tự, có chữ hoa, số và ký tự đặc biệt).
4. Nhấn **Create Account**.

### Đăng nhập

1. Nhấn nút **Login**.
2. Nhập **Username hoặc Email** và **Password**.
3. Nhấn **Sign In**.
4. Toolbar hiển thị **username** sau khi đăng nhập thành công.

### Run (Chạy code)

- Yêu cầu đăng nhập.
- Nhấn nút **Run** → code được gửi tới FastAPI server.py để biên dịch và chạy.
- **Kết quả Run KHÔNG được lưu vào lịch sử.**
- Hiển thị: stdout, stderr, exit code, thời gian thực thi.
- So sánh kết quả bỏ qua CRLF/LF và khoảng trắng đầu/cuối dòng; nếu các token giống nhau nhưng cách chia dòng khác, verdict là **Presentation Error**. Token nội dung khác là **Wrong Answer**.
- Nếu dùng Docker sandbox, build lại runner image sau khi cập nhật mã: `docker build -t code-analysis-runner:latest runner` (chạy tại thư mục gốc dự án).

### Submit (Nộp bài)

- Yêu cầu đăng nhập.
- Nhấn nút **Submit** → code được gửi tới Go Backend.
- Go Backend gọi Compiler trước, rồi chỉ gọi AI Service tuần tự khi verdict thuộc nhóm `WA` / `RE` / `TLE`.
- **Kết quả được lưu vào SQLite** theo tài khoản.
- Hiển thị: kết quả biên dịch, phân tích ASTNN + CodeBERT + CodeClassifier, tóm tắt lỗi.

### My Account & Lịch sử Submit

1. Nhấn vào **username** trên Toolbar → chọn **My Account**.
2. Xem thống kê: tổng submit, số Accepted/Rejected, tỷ lệ thành công.
3. Bảng lịch sử hỗ trợ: tìm kiếm, lọc theo trạng thái, sắp xếp, phân trang.
4. Nhấn vào một submission → xem chi tiết: source code (highlight C++), kết quả compiler, 3 mô hình AI.

### Đổi mật khẩu

Vào **My Account** → nhấn **Change Password** → nhập mật khẩu cũ và mới.

### Đăng xuất

Nhấn **username** → **Logout**.

---

## API Endpoint

### Go Backend (port 8080)

| Method | Endpoint | Auth | Mô tả |
|--------|----------|------|-------|
| `GET` | `/api/health` (và `/healthz`) | Không | Kiểm tra trạng thái |
| `GET` | `/api/auth/csrf` | Không | Lấy CSRF token |
| `POST` | `/api/auth/register` | Không | Đăng ký tài khoản |
| `POST` | `/api/auth/login` | Không | Đăng nhập |
| `POST` | `/api/auth/logout` | Cookie + CSRF | Đăng xuất |
| `GET` | `/api/auth/me` | Cookie | Thông tin tài khoản hiện tại |
| `POST` | `/api/auth/change-password` | Cookie + CSRF | Đổi mật khẩu |
| `POST` | `/api/code/run` | Cookie + CSRF | Chạy code (không lưu) |
| `POST` | `/api/code/submit` | Cookie + CSRF | Chấm compiler, chạy ba model gán nhãn ban đầu và lưu submission |
| `GET` | `/api/submissions` | Cookie | Danh sách submissions |
| `GET` | `/api/submissions/stats` | Cookie | Thống kê submissions |
| `GET` | `/api/submissions/labeled-error-stats` | Cookie | Thống kê dự đoán lỗi hợp lệ của ba model, được Owen thay thế khi có nhãn override, cùng fallback dữ liệu cũ |
| `GET` | `/api/submissions/{id}` | Cookie | Chi tiết một submission |
| `POST` | `/api/submissions/{id}/ai-analysis` | Cookie + CSRF | Phân tích Owen cho submission đã lưu; trả report và annotation lỗi riêng biệt |
| `DELETE` | `/api/submissions/{id}` | Cookie + CSRF | Xóa submission |

### FastAPI server.py (port 8000)

| Method | Endpoint | Mô tả |
|--------|----------|-------|
| `GET` | `/api/problems` | Danh sách bài toán |
| `GET` | `/api/problem/{id}` | Chi tiết bài toán |
| `POST` | `/api/run` | Biên dịch và chạy C++ |
| `POST` | `/api/ai-feedback` | AI Feedback (Ollama proxy) |

### FastAPI AI Service (port 8001)

| Method | Endpoint | Mô tả |
|--------|----------|-------|
| `POST` | `/api/models/predict` | `stage=models`: dự đoán riêng ASTNN/CodeBERT/CodeClassifier; `stage=owen`: Owen + RAG |
| `POST` | `/analyze` | ASTNN phân tích cấu trúc AST |
| `POST` | `/run` | Chạy code (AI service) |
| `POST` | `/classify` | CodeClassifier phân loại |

---

## Gán nhãn submission hai giai đoạn

Nhãn chính sử dụng đúng tám ID verdict hiện có: `accepted`, `compile_error`, `memory_limit_exceeded`, `output_limit_exceeded`, `presentation_error`, `runtime_error`, `time_limit_exceeded` và `wrong_answer`. Verdict compiler/test runner vẫn là kết quả chính thức riêng, không bị nhãn AI ghi đè.

- **Submit:** Go lưu kết quả compiler rồi gọi FastAPI với `stage="models"` để lấy dự đoán độc lập từ ASTNN, CodeBERT và CodeClassifier. Confidence và nhãn hỗ trợ thực tế của từng checkpoint được lưu cùng dự đoán; confidence không được so sánh giữa các model. Chỉ khi cả ba kết quả hợp lệ và đồng thuận mới tạo nhãn hiện tại ban đầu. Nếu thiếu model, bất đồng hoặc xung đột với bằng chứng compiler, submission vẫn được lưu nhưng nhãn hiện tại để trống.
- **AI Analysis:** Chỉ khi người dùng chủ động phân tích submission đã lưu, Go gọi `stage="owen"`. Owen chỉ thay nhãn hiện tại khi trả về một trong tám ID, có bằng chứng, trạng thái `classified`, không thiếu bằng chứng và không yêu cầu review. Kết quả không hợp lệ/lỗi giữ nguyên nhãn và annotations trước đó.
- **Compiler diagnostics:** Khi compiler verdict hoặc diagnostic xác nhận biên dịch thất bại, lỗi `SYNTAX_*` được chuẩn hóa về taxonomy `SYNTAX_ERROR`; các lỗi biên dịch khác dùng `COMPILE_LINK_OR_TYPE_ERROR`. Owen report được đánh dấu `compile_error` với bằng chứng từ compiler, không bị rơi vào `UNKNOWN_OR_INSUFFICIENT_INFO`. Legacy compile failures cũng không được tính vào unknown trong Account statistics.
- **Nguồn và dữ liệu:** `current_label` là nhãn hiệu lực duy nhất; `label_source` cho biết `models` hay `owen`. Dự đoán từng model và báo cáo Owen được lưu riêng. Nhãn cùng annotations được cập nhật trong một transaction; cập nhật model đến muộn không ghi đè nhãn Owen.
- **Account statistics:** Khi chưa có nhãn Owen, mỗi dự đoán hợp lệ từ ASTNN, CodeBERT và CodeClassifier được đếm riêng trong sáu nhãn lỗi hiển thị. Dự đoán không khả dụng, rỗng, không hợp lệ hoặc `accepted` bị bỏ qua. Khi nhãn Owen hợp lệ được lưu, các dự đoán model của submission đó không còn được cộng; chỉ nhãn Owen hiện tại được tính một lần.
- **Giới hạn checkpoint:** Các checkpoint đang cấu hình chỉ hỗ trợ một phần trong tám lớp. API trả `supported_labels` theo khả năng thực tế; lớp không được model hỗ trợ không bị suy đoán hoặc ánh xạ sang lớp khác. Vì vậy nhãn ban đầu có thể chưa được gán cho tới khi có kết quả đồng thuận hợp lệ.
- **Migration:** `backend/migrations/007_submission_labels.sql` mở rộng schema submissions theo hướng tương thích với dữ liệu cũ; submission chưa có nhãn hiện tại tiếp tục dùng dữ liệu annotation lịch sử làm fallback cho thống kê.

---

## Cơ sở dữ liệu SQLite

**Vị trí:** `backend/data/code_analysis.db`  
**Chế độ:** WAL (Write-Ahead Logging) — hiệu năng cao cho đọc/ghi đồng thời  
**Backup:** `backend/backups/backup_<timestamp>.db` (mặc định mỗi 60 phút qua `BACKUP_INTERVAL_MINUTES=60`)

### Schema

```sql
-- Bảng người dùng
CREATE TABLE users (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    username      TEXT NOT NULL UNIQUE,
    email         TEXT,
    password_hash TEXT NOT NULL,          -- Argon2id
    created_at    DATETIME DEFAULT CURRENT_TIMESTAMP
);

-- Bảng phiên đăng nhập
CREATE TABLE sessions (
    id         INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id    INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    token_hash TEXT NOT NULL UNIQUE,      -- SHA-256/HMAC của session token
    expires_at DATETIME NOT NULL,
    created_at DATETIME DEFAULT CURRENT_TIMESTAMP
);

-- Bảng lịch sử nộp bài
CREATE TABLE submissions (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id         INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    source_code     TEXT NOT NULL,
    language        TEXT NOT NULL DEFAULT 'cpp',
    problem_id      TEXT,
    status          TEXT NOT NULL DEFAULT 'processing',  -- processing/accepted/rejected/error
    compile_status  TEXT,                                -- ok/error
    analysis_result TEXT,                               -- JSON: kết quả 3 mô hình AI
    error_summary   TEXT,
    model_version   TEXT,
    request_id      TEXT UNIQUE,                        -- Idempotency key
    created_at      DATETIME DEFAULT CURRENT_TIMESTAMP
);
```

---

## Bảo mật

| Biện pháp | Chi tiết |
|-----------|---------|
| **Mật khẩu** | Argon2id (m=64 MiB, t=3, p=2) — không lưu plaintext |
| **Session Token** | 32 bytes `crypto/rand`, hashed SHA-256/HMAC trong DB |
| **Cookie** | `HttpOnly`, `SameSite=Lax` (mặc định, cấu hình qua `COOKIE_SAMESITE`), `Secure=true` trong production |
| **CSRF** | Double-submit cookie pattern — header `X-CSRF-Token` bắt buộc cho POST/PUT/DELETE |
| **Rate Limiting** | 5 login/phút, 10 register/phút mỗi IP (in-memory) |
| **Giới hạn code** | Tối đa 65 536 bytes, body 1 MiB |
| **SQL** | Parameterized queries, không concatenate string; transactions cho multi-step |
| **Source code** | Không ghi log source code trong Go Backend |
| **CORS** | Chỉ chấp nhận `http://127.0.0.1:8000` và `http://localhost:8000` |
| **Docker** | Sandbox: `--network=none`, `--read-only`, `--cap-drop=ALL`, `--memory=512m` (khi daemon chạy) |

---

## Giới hạn đã biết

| Giới hạn | Mô tả |
|---------|-------|
| **Docker** | Khi `APP_ENV=production` (hoặc `ALLOW_LOCAL_EXECUTION_FALLBACK=false`), `/api/run` trả HTTP `503` nếu Docker sandbox không sẵn sàng; ở `development` mới cho phép fallback `g++` cục bộ |
| **HTTPS** | Development dùng HTTP; đặt `COOKIE_SECURE=true` và cấu hình reverse proxy (nginx/caddy) cho production |
| **Rate limiter** | In-memory, reset khi khởi động lại; không hỗ trợ distributed rate limiting |
| **Email** | Đăng ký không xác minh email |
| **Session** | Đổi mật khẩu tự động thu hồi các session khác |
| **AI predictions** | Kết quả ASTNN/CodeBERT/CodeClassifier được đánh dấu *experimental* — không dùng để xác định Accepted/Rejected chính thức |
| **CORS server.py** | `server.py` chỉ là wrapper re-export `app.main:app`, dùng `allow_origin_regex=^https?://(localhost\|127\.0\.0\.1)(:\d+)?$` với `allow_credentials=True` |
| **E2E browser test** | Chưa có kiểm thử tự động end-to-end trong trình duyệt; toàn bộ tính năng đã kiểm thử qua unit test + integration test của Go Backend |

---

## Cấu trúc thư mục

```
Code_Analysis/
├── index.html                  # Giao diện Web IDE (Vanilla JS)
├── server.py                   # FastAPI: Problems, Compiler, AI proxy (port 8000)
├── app/
│   └── main.py                 # FastAPI: AI Models (port 8001)
├── backend/                    # Go Backend (port 8080)
│   ├── cmd/server/main.go      # Entry point
│   ├── internal/
│   │   ├── config/
│   │   ├── database/
│   │   ├── handlers/
│   │   ├── middleware/
│   │   ├── models/
│   │   ├── repositories/
│   │   ├── routes/
│   │   └── services/
│   ├── migrations/             # SQL migrations (001–011) + 1 rollback
│   ├── tests/                  # Integration tests
│   ├── data/                   # SQLite database (tự tạo)
│   ├── backups/                # Backup tự động
│   ├── .env                    # Cấu hình (không commit)
│   └── .env.example            # Template cấu hình
├── models/                     # Active ML checkpoints (ASTNN, CodeBERT, CodeClassifier 5-class)
├── artifacts/code-models/      # Experimental ML checkpoints (Config A/B, legacy 8-class)
├── start_all.py                # Script khởi động tất cả dịch vụ
├── requirements.txt
└── README.md
```

---


