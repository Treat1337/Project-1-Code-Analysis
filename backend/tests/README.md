# `backend/tests/` — Bộ kiểm thử Tích hợp Go Backend

## 1. Mục đích thư mục
Chứa toàn bộ 10 file kiểm thử tích hợp và đơn vị cho Go Backend (xác thực, session, CSRF, rate limit, submit/run, concurrency, SQLite WAL backup/restore, giới hạn bài toán và chính sách nhãn Owen).

Thư mục được **giữ chung trong một Go package `package tests`** vì các file chia sẻ trực tiếp nhiều helper không export (ví dụ `setupTestServer`, `setupCodeTestEnv`, `registerAndLogin`, `newCookieClient`, `postJSON`, `getJSON`, `verifyDBIntegrity`). Tách sang thư mục con trong Go sẽ tạo package riêng và làm gãy quyền truy cập symbol không export.

## 2. Danh sách file

| File | Chức năng chính | Đầu vào / Đầu ra | Ghi chú |
|---|---|---|---|
| `audit_stability_test.go` | Kiểm thử ổn định khi nhãn bất đồng và chạy Owen đồng thời/trùng lặp | SQLite tạm | `package tests` |
| `auth_integration_test.go` | Kiểm thử vòng đời auth, session hết hạn qua restart và rate limit brute-force | SQLite tạm | Định nghĩa `setupTestServer`, `newCookieClient`, `postJSON` |
| `code_submit_integration_test.go` | Kiểm thử workflow Run/Submit, gán nhãn 2 giai đoạn, fallback Owen và xử lý lỗi biên dịch/AI/DB | SQLite tạm + stub HTTP | Định nghĩa `setupCodeTestEnv`, `registerAndLogin`, `defaultWorkingCompiler`, `defaultWorkingAI` |
| `concurrent_submit_integration_test.go` | Kiểm thử submit đồng thời nhiều user/1 user, đọc lịch sử song song và benchmark scaling | SQLite tạm + stub HTTP | Định nghĩa `getJSON`, `verifyDBIntegrity`, `percentileDuration` |
| `owen_four_label_policy_test.go` | Kiểm thử ma trận 15 kịch bản chính sách 4 nhãn Owen | Dữ liệu trong bộ nhớ | `package tests` |
| `problem_limits_test.go` | Kiểm thử nạp và truyền giới hạn `time_limit`/`memory_limit` từ CSV | CSV tạm trong `t.TempDir()` | `package tests` |
| `problem_status_integration_test.go` | Kiểm thử vòng đời trạng thái bài toán và cô lập theo người dùng | SQLite tạm | Dùng helper của `package tests` |
| `submission_stats_integration_test.go` | Kiểm thử thống kê lỗi biên dịch đã xác minh và thống kê nhãn hiện tại | SQLite tạm | Dùng helper của `package tests` |
| `verdict_consensus_owen_test.go` | Kiểm thử ma trận đồng thuận verdict-first và ghi đè nhãn Owen | Dữ liệu trong bộ nhớ | `package tests` |
| `wal_backup_integration_test.go` | Kiểm thử backup scheduler, dữ liệu WAL, retention, xử lý lỗi backup, shutdown và restore | SQLite tạm trong `t.TempDir()` | `package tests` |

## 3. Dependencies & cấu hình liên quan
- **Bắt buộc:** Go toolchain (`go.mod` trong `backend/`), các package nội bộ `backend/internal/...`.
- **Tùy chọn:** trình biên dịch C hỗ trợ race detector khi chạy cờ `-race`.
- **Chỉ phục vụ kiểm thử:** toàn bộ DB và file backup được tạo trong `t.TempDir()`, không chạm vào `backend/data/`.

## 4. Cách sử dụng
Chạy từ thư mục `backend/`:

```powershell
cd backend
go build ./...
go test -race -count=1 ./...
```

## 5. Lưu ý & giới hạn thực tế
- Giữ nguyên cấu trúc phẳng theo quy tắc Go package để không phải nhân bản hoặc export các helper dùng riêng cho test.
