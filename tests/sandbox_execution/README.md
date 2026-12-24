# `tests/sandbox_execution/` — Kiểm thử Sandbox & Judge Thực thi C++

## 1. Mục đích thư mục
Kiểm thử cơ chế so sánh output (`AC` / `WA` / `PE`), bộ checker xác định theo ưu tiên, chính sách chặn/cho phép fallback `g++` cục bộ khi Docker không sẵn sàng, và thực thi giới hạn `time_limit` / `memory_limit` thực tế.

## 2. Danh sách file

| File | Chức năng chính | Đầu vào / Đầu ra | Ghi chú |
|---|---|---|---|
| `__init__.py` | Đánh dấu Python package cho `unittest discover` | Không có | File trống |
| `test_deterministic_judge_pipeline.py` | Kiểm thử `OutputChecker` (exact, token, whitespace, float tolerance, unordered, case-sensitivity, special checker), priority resolver, monitor và timeout biên dịch `g++` | Chuỗi output mẫu, mock `subprocess.run` | `unittest.TestCase` |
| `test_output_comparison.py` | Kiểm thử so khớp CRLF/LF, khoảng trắng cuối dòng, `Presentation Error` vs `Wrong Answer` giữa `app.api.judge` và `runner.runner` | Output mẫu | `unittest.TestCase` |
| `test_problem_limits_enforcement.py` | Kiểm thử phân giải metadata giới hạn và thực thi tiến trình C++/Python chạm ngưỡng `time_limit` / `memory_limit` | Metadata mẫu + tiến trình con ngắn | `unittest.TestCase` |
| `test_sandbox_fallback.py` | Kiểm thử chính sách HTTP `503` khi `ALLOW_LOCAL_EXECUTION_FALLBACK=false` và cho phép fallback khi bật | `ApiRunRequest` + mock runner | `unittest.TestCase` |

## 3. Dependencies & cấu hình liên quan
- **Bắt buộc:**
  - Module nội bộ: `app.api.judge`, `app.schemas.schemas`, `app.services.judge_verdict`, `app.services.problem_constraints`, `app.services.testcase_loader`, `runner.runner`.
  - Gói Python: `fastapi`, `pydantic`.
- **Tùy chọn:** trình biên dịch `g++` (nếu test biên dịch/chạy thực tế).
- **Chỉ phục vụ kiểm thử:** mock `app.api.judge.subprocess.run`, `TestCaseResolution` và tiến trình con giới hạn thời gian ngắn.

## 4. Cách sử dụng
Chạy từ thư mục gốc `Code_Analysis`:

```powershell
.venv\Scripts\python.exe -m unittest discover -s tests/sandbox_execution -p "test_*.py" -v
```

## 5. Lưu ý & giới hạn thực tế
- `test_problem_limits_enforcement.py` thực thi tiến trình con thật để đo timeout và giới hạn bộ nhớ; trên máy tải nặng thời gian đo có thể dao động nhẹ.
- Không yêu cầu Docker daemon đang chạy (các ca kiểm thử Docker batch dùng mock).
