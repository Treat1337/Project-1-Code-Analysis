# `testcase_generator/` — Công cụ Sinh và Xác minh Testcase Ngoại tuyến

## 1. Giới thiệu

`testcase_generator/` là một **package Python độc lập** chuyên dùng để tự động phân tích đề bài từ `Dataset/Project_CodeNet`, sinh các bộ dữ liệu kiểm thử đầu vào (`.in`) bằng phương pháp xác định (deterministic) hoặc thông qua **Owen (`qwen3.5:4b` qua Ollama)**, sau đó biên dịch và chạy lời giải chuẩn (*Accepted references*) trong **Docker Sandbox** để tạo đầu ra chuẩn (`.out`) và lưu vào `Dataset/TestCase/`.

> **Lưu ý vận hành:** `testcase_generator/` **KHÔNG phải là một service chạy thường trực** và **KHÔNG được Go Backend hay FastAPI gọi trực tiếp khi người dùng chạy web**. Đây là công cụ chạy theo lô (batch/CLI) ngoại tuyến; kết quả nó tạo ra trong `Dataset/TestCase/` được `app/services/testcase_loader.py` đọc lên khi website hoạt động.

---

## 2. Vai trò trong hệ thống

- Bổ sung và chuẩn hóa bộ test case chất lượng cao vào `Dataset/TestCase/<problem_id>/` cho hơn 3.800 bài toán CodeNet (mà không làm thay đổi dữ liệu gốc trong `Dataset/Project_CodeNet/`).
- Giúp API `GET /api/problem/{problem_id}` và `POST /api/run` (trong `app/`) có sẵn các cặp `.in`/`.out` đã được xác minh cùng tệp `manifest.json`.

---

## 3. Cấu trúc thư mục

```text
testcase_generator/
├── __init__.py
├── config.py                   # Đường dẫn Dataset, ngưỡng quality gate (TARGET_TESTCASES=10, MIN_VERIFIED_TESTCASES=5)
├── main.py                     # Entry point CLI (--mode single|resume|retry-failed|evaluate-pilot|all)
├── README.md                   # Tài liệu hướng dẫn sử dụng package
├── ai/
│   └── ollama_client.py        # Gọi Owen (Ollama) để phân tích đặc tả và sinh input khi bật --use-ai
├── dataset/
│   ├── description_parser.py   # Phân tích HTML mô tả bài toán để rút trích ràng buộc & sample I/O
│   ├── problem_loader.py       # Duyệt danh sách problem_id từ Project_CodeNet
│   └── reference_loader.py     # Nạp các mã nguồn C++ Accepted tham chiếu để tạo output chuẩn
├── execution/
│   └── reference_runner.py     # Biên dịch và thực thi mã tham chiếu cô lập trong Docker (network disabled)
├── generators/
│   └── testcase_generator.py   # DeterministicTestcaseGenerator sinh testcase theo luật & biên
├── storage/
│   ├── manifest_manager.py     # Quản lý manifest.json cho từng bài toán
│   └── testcase_writer.py      # Ghi các cặp file test_XXX.in / test_XXX.out hợp lệ
├── reports/
│   └── report_generator.py     # Xuất generation_report.json và failed_problems.json
└── tests/
    └── test_testcase_generator.py # Unit test cho package
```

---

## 4. Giải thích các file và module quan trọng

| File/Folder | Chức năng | Vai trò cụ thể |
|---|---|---|
| `testcase_generator/main.py` | CLI Entry point | Điều phối toàn bộ pipeline: nạp bài toán -> phân tích đề -> sinh input -> chạy reference trong Docker -> áp dụng quality gate -> lưu file & báo cáo. |
| `testcase_generator/config.py` | Cấu hình package | Quy định đường dẫn `Dataset/Project_CodeNet`, `Dataset/TestCase`, `RUNNER_IMAGE` (`code-analysis-runner:latest`), giới hạn `MAX_INPUT_BYTES` (16 KB), `TARGET_TESTCASES` (10), `MIN_VERIFIED_TESTCASES` (5). |
| `ai/ollama_client.py` | Phân tích đặc tả bằng AI | Giao tiếp Ollama cục bộ (`qwen3.5:4b`) khi bật cờ `--use-ai` để trích `constraints` và `edge_cases`, đồng thời phát hiện `insufficient_specification`. Kết quả thực tế được truyền trực tiếp vào `DeterministicTestcaseGenerator.generate(description, ai_analysis=...)` và lưu metadata (`ai_used`, `ai_constraints_count`, `ai_edge_cases_count`) trong `manifest.json`. |
| `generators/testcase_generator.py` | Sinh input xác định | `DeterministicTestcaseGenerator` tạo testcase cơ bản khi không dùng AI hoặc kết hợp bổ sung. |
| `execution/reference_runner.py` | Docker Sandbox Runner | Biên dịch và chạy code Accepted tham chiếu trong container `code-analysis-runner:latest` cô lập mạng và giới hạn tài nguyên. |
| `storage/testcase_writer.py` & `manifest_manager.py` | Lưu trữ kết quả | Chỉ ghi các cặp `.in`/`.out` đã xác minh thành công và cập nhật `manifest.json`. |
| `reports/report_generator.py` | Báo cáo & Resume | Ghi `Dataset/TestCase/generation_report.json` và `Dataset/TestCase/failed_problems.json` để hỗ trợ chạy tiếp (`--mode resume`). |

---

## 5. Luồng hoạt động (Đầu vào & Đầu ra)

1. **Đầu vào:** Đọc HTML đề bài (`problem_descriptions/pXXXXX.html`), metadata và các submission C++ `Accepted` từ `Dataset/Project_CodeNet/`.
2. **Phân tích & Sinh input:** Tạo tối đa `TARGET_TESTCASES` (10) input ứng viên (`.in`) theo hạn mức `2 normal / 2 boundary / 2 edge / 3 random / 1 stress`. Khi bật `--use-ai`, `constraints` và `edge_cases` từ `analyze_specification()` được truyền trực tiếp vào `DeterministicTestcaseGenerator.generate(..., ai_analysis=...)` (tự fallback an toàn về sinh tất định nếu Ollama lỗi/timeout).
3. **Xác minh đầu ra:** Biên dịch lời giải chuẩn trong Docker (`reference_runner.py`), chạy từng input (có retry nếu timeout) để thu `stdout` chuẩn (`.out`).
4. **Quality Gate & Lưu trữ:**
   - Nếu số testcase xác minh đạt `>= MIN_VERIFIED_TESTCASES` (5/10), trạng thái là `COMPLETED` và ghi các file vào `Dataset/TestCase/<problem_id>/`.
   - Nếu `< 5`, ghi nhận vào `failed_problems.json` (trạng thái `PARTIAL`/lỗi) để xử lý lại sau.

---

## 6. Dependency và môi trường

- **Python 3.10+** (`.venv`) với `requests` (`requirements.txt`).
- **Docker:** Bắt buộc phải có Docker đang chạy và đã build image `code-analysis-runner:latest` (từ `runner/Dockerfile`).
- **Ollama (tùy chọn):** Cần chạy `ollama serve` và có sẵn model `qwen3.5:4b` nếu chạy kèm cờ `--use-ai`.

---

## 7. Cấu hình

Các hằng số cấu hình nằm trực tiếp trong `testcase_generator/config.py`:
- `RUNNER_IMAGE = "code-analysis-runner:latest"`
- `TARGET_TESTCASES = 10`, `MIN_VERIFIED_TESTCASES = 5`
- `COMPILE_TIMEOUT_SECONDS = 15.0`, `CASE_TIMEOUT_SECONDS = 15.0`
- `MAX_INPUT_BYTES = 16 * 1024`, `MAX_OUTPUT_BYTES = 256 * 1024`

---

## 8. Cách khởi tạo

```powershell
# 1. Cài Python dependencies (từ thư mục gốc)
.venv\Scripts\pip install -r requirements.txt

# 2. Build Docker runner image (nếu chưa có)
docker build -t code-analysis-runner:latest .\runner

# 3. (Tùy chọn nếu dùng --use-ai) Đảm bảo Ollama có model qwen3.5:4b
ollama pull qwen3.5:4b
```

---

## 9. Cách chạy

Chạy từ thư mục gốc `Code_Analysis`:

```powershell
# Sinh testcase bằng Owen cho 1 bài toán cụ thể
.venv\Scripts\python.exe -m testcase_generator.main --mode single --problem-id p00001 --use-ai

# Chạy pilot giới hạn 30 bài với Owen, hỗ trợ resume
.venv\Scripts\python.exe -m testcase_generator.main --mode resume --limit 30 --use-ai

# Tiếp tục sinh cho các bài chưa hoàn thành
.venv\Scripts\python.exe -m testcase_generator.main --mode resume --use-ai

# Chạy lại các bài đã thất bại trước đó
.venv\Scripts\python.exe -m testcase_generator.main --mode retry-failed --use-ai

# Đánh giá các bài nộp sai trên tập testcase đã xác minh
.venv\Scripts\python.exe -m testcase_generator.main --mode evaluate-pilot --limit 30
```

> Bỏ cờ `--use-ai` nếu muốn chạy chế độ sinh mẫu xác định mặc định (không gọi Ollama). Hiện tại `--mode all` là alias an toàn của `resume` và nên đi kèm `--limit` trong giai đoạn pilot.

---

## 10. Cách kiểm tra hoạt động

- Chạy bộ unit test của package:
  ```powershell
  .venv\Scripts\python.exe -m unittest testcase_generator.tests.test_testcase_generator
  ```
- Kiểm tra thư mục `Dataset/TestCase/<problem_id>/` có `manifest.json` (`status: "COMPLETED"`) cùng các cặp `test_XXX.in` / `test_XXX.out`, và xem tổng hợp tại `Dataset/TestCase/generation_report.json`.

---

## 11. Các lỗi thường gặp

| Lỗi | Nguyên nhân | Cách khắc phục |
|---|---|---|
| `Docker unavailable` / không chạy được container | Docker Desktop/daemon chưa bật hoặc chưa build `code-analysis-runner:latest` | Khởi động Docker và chạy `docker build -t code-analysis-runner:latest .\runner`. |
| Lỗi kết nối Ollama khi dùng `--use-ai` | `ollama serve` chưa chạy hoặc chưa tải `qwen3.5:4b` | Chạy `ollama serve` và `ollama pull qwen3.5:4b`. |
| Bài toán rơi vào `failed_problems.json` | Lời giải tham chiếu lỗi biên dịch hoặc số testcase đạt `< 5` | Kiểm tra lý do trong `manifest.json` và chạy lại bằng `--mode retry-failed --use-ai`. |

---

## 12. Liên kết đến tài liệu của các thành phần liên quan

- [WEB_RUNTIME_FILES.md](../WEB_RUNTIME_FILES.md) — Xác nhận vai trò dữ liệu runtime từ `Dataset/TestCase/` và phân loại `testcase_generator/` là công cụ phát triển/tạo dữ liệu.
- [app/README.md](../app/README.md) — Cách `app/services/testcase_loader.py` đọc kết quả từ `Dataset/TestCase/`.
