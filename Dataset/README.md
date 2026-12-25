# Dataset

[Tiếng Việt](#tiếng-việt) | [English](#english)

---

## Tiếng Việt

### 1. Giới thiệu & Nguồn tải

Dự án sử dụng **Project CodeNet**, bộ dữ liệu mã nguồn quy mô lớn do IBM nghiên cứu và phát hành (~14 triệu mẫu mã nguồn, hơn 500 triệu dòng lệnh, hơn 50 ngôn ngữ lập trình và hơn 4.000 bài toán thuật toán từ Aizu Online Judge và AtCoder). Dự án khai thác chuyên sâu **phân tập C++** cùng kho tri thức bổ trợ nội bộ để phục vụ cả quy trình huấn luyện/đánh giá AI lẫn vận hành hệ thống Web IDE chấm bài trực tuyến.

- **GitHub Repository:** https://github.com/IBM/Project_CodeNet
- **Cách thiết lập:** Tải bộ dữ liệu từ nguồn chính thức ở trên, giải nén và đặt vào thư mục `Dataset/Project_CodeNet/` trước khi chạy các kịch bản tiền xử lý, huấn luyện hoặc khởi chạy hệ thống Web.

### 2. Cấu trúc thư mục

```text
Dataset/
├── README.md
├── knowledge.json                 # Kho tài liệu kiến thức lỗi phục vụ truy xuất (TF-IDF / Label-based RAG)
├── TestCase/                      # 428 thư mục bộ kiểm thử (input/output) dùng cho chạy thử & chấm bài
├── Project_CodeNet/
│   ├── data/                      # 3.997 thư mục mã nguồn bài nộp khớp 1–1 với metadata (p00000, p00001, ...)
│   ├── metadata/                  # 3.997 tệp CSV (p*.csv): problem_id, user_id, ngôn ngữ, verdict, cpu_time, memory, code_size...
│   ├── problem_descriptions/      # 3.999 tệp mô tả đề bài định dạng HTML (đề bài, ràng buộc, input/output mẫu)
│   └── derived/                   # Dữ liệu bổ trợ sẵn có (benchmarks, duplicates, input_output: 3.867 cặp đầy đủ)
└── <các tệp CSV sau tiền xử lý>   # Sinh ra cục bộ (không có sẵn trong bản tải gốc), ví dụ:
                                   # codenet_cpp_master.csv, codenet_config_a.csv, codenet_config_b.csv,
                                   # codenet_verdicts.csv, codenet_verdicts_smoke.csv
```

> Lưu ý: Tùy bố cục mã nguồn hiện tại của repo, các script lọc và chuẩn bị dữ liệu C++ nằm trong `scripts/` hoặc bên trong `Dataset/Project_CodeNet/`.

### 3. Quy mô & Phân bố nhãn C++ gốc

Kết quả kiểm kê trực tiếp trên đĩa (**3.997** tệp metadata C++ `p*.csv`, `3.982` bài toán C++ duy nhất, khớp 1–1 với **3.997** thư mục `data/p*` sau khi đã dọn sạch 56 thư mục thiếu metadata CSV và 2 tệp JSONL `0 byte` trong `Dataset/owen_pipeline/`) ghi nhận tổng cộng **7.982.624** bản ghi bài nộp C++ hợp lệ (`invalid_metadata_rows = 0`) với phân bố trạng thái (verdict) tự nhiên mất cân bằng rõ rệt:

| Verdict gốc | Số lượng mẫu | Tỷ lệ |
| :--- | ---: | ---: |
| `Accepted` | 4.341.215 | 54,38% |
| `Wrong Answer` | 2.563.852 | 32,12% |
| `Compile Error` | 373.393 | 4,68% |
| `Runtime Error` | 338.757 | 4,24% |
| `Time Limit Exceeded` | 325.342 | 4,08% |
| `WA: Presentation Error` | 24.442 | 0,31% |
| `Memory Limit Exceeded` | 14.578 | 0,18% |
| `Output Limit Exceeded` | 778 | 0,01% |
| 4 lỗi hạ tầng/truy vấn OJ khác | 267 | <0,01% |

### 4. Tác dụng trong tiền xử lý, huấn luyện & đánh giá AI

- **Chuẩn hóa dữ liệu & chống rò rỉ (Data Leakage):**
  - Tiền xử lý làm sạch mã nguồn C++ (loại comment, chuẩn hóa dòng trống, `strip_cpp_boilerplate`) và khử trùng lặp hai mức bằng mã băm `raw_hash` và `normalized_hash` (đảm bảo `hash_overlap = 0`).
  - Trích xuất **16 đặc trưng tĩnh C++** (số vòng lặp, độ sâu lồng vòng lặp, kích thước cấp phát mảng theo `log1p`, đệ quy, tối ưu nhập/xuất nhanh, độ phức tạp vòng...) phục vụ cả ba mô hình phân loại.
  - Áp dụng chia tập tách biệt bài toán (`unseen_problem` / `problem-disjoint`) bằng `GroupShuffleSplit` theo `problem_id` tỷ lệ **70% Train / 15% Val / 15% Test** (`problem_overlap = 0`), kết hợp trọng số cân bằng lớp nhằm đánh giá trung thực khả năng tổng quát hóa trên đề bài mới.
- **Tạo các tập dữ liệu chuẩn hóa phục vụ thực nghiệm:**
  - `codenet_cpp_master.csv`: **11.981** mẫu sạch trên **3.774** bài toán (lấy mẫu phân tầng 12.000 ứng viên, tối đa 25 bài/đề, `seed=42`, loại 19 mẫu rỗng/trùng/lỗi định dạng).
  - Các cấu hình suy xuất từ dữ liệu chuẩn: bộ đối chứng **5 lớp** (`config_5_label_legacy`, tập thử nghiệm 10.026 mẫu: 7.253 Train / 959 Val / 1.814 Test và tập cache 7.423.293 mẫu), **Config A** nhị phân (`accepted` / `defective`, 11.437 mẫu), **Config B** 3 lớp (`accepted` / `wrong_answer` / `runtime_or_tle`, 11.310 mẫu), và cấu hình hiện hành **`config_3_label`** 3 lớp lỗi (`wrong_answer`, `runtime_error`, `time_limit_exceeded`).

### 5. Tác dụng hỗ trợ hệ thống Web

- **Ngân hàng đề bài cho Web IDE:** Các tệp HTML trong `problem_descriptions/` và thông tin `metadata/` được dịch vụ FastAPI Judge (`:8000`) nạp và chuyển qua Go Backend (`:8080`) để hiển thị danh sách bài tập, mô tả đề, ràng buộc thời gian/bộ nhớ và dữ liệu vào/ra mẫu trên giao diện `index.html` (ví dụ bài `p00001` — *List of Top 3 Hills*).
- **Chấm bài & chạy thử tự động (`Run` / `Submit`):** Bộ kiểm thử trong `TestCase/` và `derived/input_output/` phục vụ biên dịch (`g++ -std=c++17`) và chạy mã nguồn cô lập trong **Docker Sandbox**, tách bạch luồng `Run` (chạy thử stdin tùy chỉnh, không lưu lịch sử) và `Submit` (chấm toàn bộ test case, trả về **8 nhãn Official Verdict**).
- **Hỗ trợ phản hồi học tập chuyên sâu (Owen + Label-based RAG):** Kho mã nguồn trong `data/` cung cấp các bài mẫu tương đồng kết hợp với `knowledge.json` (18 nhãn chẩn đoán chuẩn) để mô hình cục bộ **Owen** (`qwen3.5:4b` qua Ollama) giải thích nguyên nhân lỗi bằng ngôn ngữ tự nhiên dựa trên bằng chứng thực thi.
- **Xác thực test case do AI sinh ra:** Các bài nộp `Accepted` từ Project CodeNet đóng vai trò chương trình tham chiếu để kiểm tra định dạng, khả năng thực thi và khả năng phân biệt code đúng/sai đối với test case sinh tự động.
- **Lưu trữ tiến độ & thống kê người dùng:** Thông tin bài toán và kết quả chấm xác thực là nguồn dữ liệu nền cho lịch sử nộp bài và biểu đồ phân bố lỗi cá nhân trên trang **My Account** (lưu trong SQLite).

### 6. Lưu ý & Giới hạn dữ liệu

- **Không có sẵn phản hồi văn bản (feedback):** Project CodeNet chỉ chứa mã nguồn, metadata và verdict kỹ thuật — không kèm lời giảng giải lỗi cho sinh viên. Phần giải thích sư phạm do phân hệ Owen + RAG đảm nhận.
- **Không có sẵn `compiler_message`:** Các tệp CSV gốc không chứa thông báo lỗi biên dịch của `g++`; trong hệ thống thực tế, lỗi biên dịch và Official Verdict luôn do `g++` / Docker Sandbox quyết định (nguyên tắc *Verdict-First*).
- **Đánh giá ngoài miền (OOD):** Vì Project CodeNet được thu thập từ **Aizu Online Judge** và **AtCoder**, khi kiểm thử trên bộ dữ liệu ngoài (ví dụ Codeforces) cần tránh lấy lại dữ liệu từ hai nguồn trên để tránh trùng lặp.
- **Quản lý Git & dung lượng:** Dữ liệu thô gồm hàng triệu tệp nhỏ và chiếm hàng chục GB trên đĩa; **không commit** `Dataset/Project_CodeNet/` hay các tệp CSV lớn lên Git (đã được loại trừ trong `.gitignore`).

---

## English

### 1. Overview & Download

This project utilizes **Project CodeNet**, a large-scale code dataset released by IBM (~14 million code samples, >500 million lines of code, >50 programming languages, and >4,000 algorithmic problems collected from Aizu Online Judge and AtCoder). The project focuses on the **C++ subset**, paired with an internal diagnostic knowledge base, to support both AI model training/evaluation and the online Web IDE judge platform.

- **GitHub Repository:** https://github.com/IBM/Project_CodeNet
- **Setup:** Download the dataset from the official repository above, extract it into `Dataset/Project_CodeNet/`, and keep `knowledge.json` and `TestCase/` under `Dataset/` before running preprocessing, training, or the web services.

### 2. Directory Structure

```text
Dataset/
├── README.md
├── knowledge.json                 # Diagnostic knowledge base for TF-IDF / Label-based RAG retrieval
├── TestCase/                      # 428 test-case directories (input/output) for execution and grading
├── Project_CodeNet/
│   ├── data/                      # 3,997 submission source directories matched 1-to-1 with metadata (p00000, p00001, ...)
│   ├── metadata/                  # 3,997 CSV files (p*.csv): IDs, language, verdict, cpu_time, memory, code_size
│   ├── problem_descriptions/      # 3,999 HTML problem statements (constraints and sample I/O)
│   └── derived/                   # Precomputed auxiliary artifacts (benchmarks, duplicates, input_output: 3,867 complete pairs)
└── <generated CSV datasets>       # Locally generated during preprocessing (not included in raw download),
                                   # e.g., codenet_cpp_master.csv, codenet_config_a.csv, codenet_config_b.csv,
                                   # codenet_verdicts.csv, codenet_verdicts_smoke.csv
```

### 3. Role in AI Training & Evaluation

- **Raw C++ Scale & Imbalance:** Auditing the **3,997** metadata CSVs currently on disk yields **7,982,624 valid C++ submissions** across **3,982 unique problems** (`invalid_metadata_rows = 0`), matched 1-to-1 with **3,997** `data/p*` dirs after removing 56 orphan dirs without metadata CSVs and 2 empty 0-byte JSONL files under `Dataset/owen_pipeline/`.
- **Leakage-Free Preprocessing Pipeline:** Cleans C++ code (comment stripping, boilerplate removal), deduplicates submissions via two-level hashing (`raw_hash` and `normalized_hash`, ensuring `hash_overlap = 0`), extracts **16 static C++ complexity/allocation metrics**, and enforces **70/15/15 problem-disjoint (`unseen_problem`)** splits grouped by `problem_id` (`problem_overlap = 0`) with class-imbalance weighting.
- **Standardized Datasets:** Produces `codenet_cpp_master.csv` (**11,981** clean samples across **3,774** problems; stratified cap of 25 per problem, `seed=42`) and task-specific datasets: the **5-class** baseline (`config_5_label_legacy`, 10,026 samples; Test = 1,814 and 7,423,293-row disk cache), **Config A** (binary, 11,437 samples), **Config B** (3-class, 11,310 samples), and the active **3-class error-only (`config_3_label`)** configuration (`wrong_answer`, `runtime_error`, `time_limit_exceeded`).

### 4. Role in Web Platform Support

- **Problem Bank for the Web IDE:** HTML statements (`problem_descriptions/`) and `metadata/` are served via the FastAPI Judge service (`:8000`) through the Go Backend (`:8080`) to populate the LeetCode-style Web IDE (`index.html`), including problem text, constraints, and sample I/O (e.g., `p00001`).
- **Automated Code Execution & Grading:** `TestCase/` and `derived/input_output/` back the isolated **Docker Sandbox** (`g++ -std=c++17`) for both `Run` (custom stdin preview, not persisted) and `Submit` (full test-suite evaluation returning the **8 Official Verdicts**).
- **Deep Error Diagnosis & RAG Feedback:** `data/` supplies similar C++ reference submissions alongside `knowledge.json` (18 diagnostic labels) for **Owen** (`qwen3.5:4b` via Ollama) to generate evidence-grounded natural-language explanations.
- **Test Case Validation & User Analytics:** `Accepted` submissions serve as reference solutions to validate AI-generated test cases, while problems and verified verdicts feed submission history and per-user error statistics on the **My Account** page (SQLite).

### 5. Limitations & Notes

- **No Built-In Natural-Language Feedback:** Project CodeNet provides execution verdicts and metadata only — not pedagogical explanations (handled by Owen + Label-based RAG).
- **No Raw Compiler Diagnostics:** Raw metadata CSVs do not include `g++` stderr messages; official verdicts and compile diagnostics are always produced directly by `g++` inside the Docker Sandbox (*Verdict-First*).
- **OOD Evaluation Hygiene:** Because Project CodeNet originates from **Aizu Online Judge** and **AtCoder**, exclude those platforms when evaluating out-of-distribution generalization on external sources (e.g., Codeforces).
- **Git & Disk Footprint:** Raw data consists of millions of small files spanning tens of GB; keep it local and ignored via `.gitignore` rather than committing it to Git.

---

### Trích dẫn / Citation

Puri, R., Kung, D. S., Janssen, G., Zhang, W., Domeniconi, G., Zolotov, V., ... & Reiss, F. (2021). *CodeNet: A Large-Scale AI for Code Dataset for Learning a Diversity of Coding Tasks*. Proceedings of the Neural Information Processing Systems Track on Datasets and Benchmarks (NeurIPS 2021).