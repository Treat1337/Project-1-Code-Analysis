"""
app/services/taxonomy.py — Fixed, versioned C/C++ Error Taxonomy for Owen & Label-based RAG.

Defines the official 18-label taxonomy across 7 groups, synchronizes it into
SQLite, and provides CRUD + versioning helpers for Admin management.
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from app.config import TAXONOMY_VERSION
from app.services.db_store import db_session, ensure_schema


@dataclass(frozen=True)
class ErrorLabelSpec:
    label_id: str
    name_en: str
    name_vi: str
    group_name: str
    description: str
    detection_criteria: str
    bad_example: str
    good_example: str
    common_causes: str
    fix_guide: str
    rag_topics: list[str]
    is_active: bool = True
    taxonomy_version: str = TAXONOMY_VERSION


DEFAULT_TAXONOMY: list[ErrorLabelSpec] = [
    # 1. Nhóm Lỗi Logic & Thuật Toán
    ErrorLabelSpec(
        label_id="LOGIC_WRONG_CONDITION_OR_BRANCH",
        name_en="Wrong Logic Condition or Branch",
        name_vi="Sai điều kiện logic hoặc phân nhánh",
        group_name="Logic & Algorithm",
        description="Lỗi ở biểu thức điều kiện, cận vòng lặp (i < n vs i <= n), so sánh sai, nhầm = với ==, hoặc phân nhánh if/else sai.",
        detection_criteria="Biểu thức điều kiện if/while/for sai toán tử so sánh, sai cận biên, dùng phép gán '=' trong điều kiện, hoặc nhánh else xử lý sai trường hợp.",
        bad_example="for (int i = 0; i <= n; i++) { sum += a[i]; } // off-by-one",
        good_example="for (int i = 0; i < n; i++) { sum += a[i]; }",
        common_causes="Nhầm lẫn chỉ số 0-based và 1-based; nhầm toán tử &&/|| hoặc ==/=; thiếu ngoặc khi kết hợp điều kiện.",
        fix_guide="Kiểm tra lại cận vòng lặp, bảng chân trị của điều kiện if/else và ranh giới 0-based/1-based.",
        rag_topics=["conditional logic", "off-by-one loop bounds", "comparison operators", "if-else branching"],
    ),
    ErrorLabelSpec(
        label_id="LOGIC_WRONG_COMPUTATION_OR_ALGORITHM",
        name_en="Wrong Computation or Algorithm",
        name_vi="Tính toán sai hoặc sai thuật toán",
        group_name="Logic & Algorithm",
        description="Công thức tính toán sai, chọn sai thuật toán, trả về giá trị sai, cập nhật biến trạng thái/tích lũy sai hoặc thiếu bước xử lý.",
        detection_criteria="Code biên dịch và chạy bình thường nhưng công thức toán học, bước chuyển trạng thái DP/greedy, hoặc giá trị return không đúng yêu cầu đề bài.",
        bad_example="int avg = a + b / 2; // missing parentheses",
        good_example="int avg = (a + b) / 2;",
        common_causes="Sai thứ tự ưu tiên toán tử, thiếu bước reset biến giữa các test case, thuật toán tham lam không chứng minh được tính đúng.",
        fix_guide="Kiểm tra công thức với test tay nhỏ, xác minh biến tích lũy được reset đúng và kiểm tra lại tính đúng đắn của thuật toán.",
        rag_topics=["algorithm correctness", "operator precedence", "state update", "accumulator initialization"],
    ),
    ErrorLabelSpec(
        label_id="LOGIC_MISSING_EDGE_CASE",
        name_en="Missing Edge Case Handling",
        name_vi="Không xử lý trường hợp biên",
        group_name="Logic & Algorithm",
        description="Quên xử lý input rỗng, n = 0, n = 1, số âm, giá trị cực đại/cực tiểu hoặc trường hợp đặc biệt của đề bài.",
        detection_criteria="Thuật toán đúng với trường hợp tổng quát nhưng fail khi input ở biên nhỏ nhất/lớn nhất hoặc phần tử đặc biệt.",
        bad_example="int maxVal = 0; for (int x : a) maxVal = max(maxVal, x); // fails when all elements < 0",
        good_example="int maxVal = a.empty() ? 0 : a[0]; for (int x : a) maxVal = max(maxVal, x);",
        common_causes="Khởi tạo min/max bằng 0 thay vì phần tử đầu tiên hoặc hằng số cực trị; bỏ qua n=0/n=1.",
        fix_guide="Liệt kê các biên từ ràng buộc đề bài (rỗng, 0, 1, âm, max N) và bổ sung nhánh xử lý riêng.",
        rag_topics=["edge cases", "boundary inputs", "empty input", "negative numbers"],
    ),
    ErrorLabelSpec(
        label_id="PERF_INEFFICIENT_LOGIC",
        name_en="Inefficient Time or Memory Complexity",
        name_vi="Thuật toán hoặc cấu trúc dữ liệu kém hiệu quả",
        group_name="Logic & Algorithm",
        description="Code đúng logic nhưng độ phức tạp thời gian/bộ nhớ quá cao (TLE/MLE) do vòng lặp lồng nhau, thuật toán/cấu trúc dữ liệu kém tối ưu, tính lặp hoặc copy dữ liệu lớn.",
        detection_criteria="Dùng O(N^2) với N >= 10^5, truyền vector/string lớn theo giá trị trong vòng lặp/đệ quy, hoặc đệ quy không memoization.",
        bad_example="for (int i = 0; i < n; i++) for (int j = i + 1; j < n; j++) ...",
        good_example="sort(a.begin(), a.end()); // O(N log N) or hash map O(N)",
        common_causes="Vòng lặp lồng nhau không cần thiết, thiếu memoization/DP, truyền container theo giá trị thay vì const reference.",
        fix_guide="Giảm bậc độ phức tạp bằng sắp xếp, hai con trỏ, hash map hoặc DP; truyền tham chiếu hằng `const T&`.",
        rag_topics=["time complexity", "memory optimization", "pass by const reference", "memoization"],
    ),
    # 2. Nhóm Lỗi Bộ Nhớ, Con Trỏ & Thực Thi
    ErrorLabelSpec(
        label_id="MEMORY_INVALID_ACCESS_OR_BOUNDS",
        name_en="Invalid Memory Access or Out-of-Bounds",
        name_vi="Truy cập bộ nhớ không hợp lệ hoặc ngoài phạm vi",
        group_name="Memory & Runtime",
        description="Đọc/ghi vượt kích thước mảng/vector, tràn buffer, dereference con trỏ null hoặc con trỏ không hợp lệ.",
        detection_criteria="Chỉ số mảng/vector âm hoặc >= size, truy cập a[i+1] khi i = n-1, hoặc dereference con trỏ có thể là nullptr.",
        bad_example="int a[5]; for (int i = 0; i <= 5; i++) a[i] = i;",
        good_example="vector<int> a(5); for (int i = 0; i < 5; i++) a[i] = i;",
        common_causes="Không kiểm tra `idx >= 0 && idx < n` trước khi truy cập; khai báo mảng tĩnh nhỏ hơn giới hạn N của đề bài.",
        fix_guide="Kiểm tra cận chỉ số trước khi truy cập, dùng `vector` với kích thước N+5 và kiểm tra con trỏ khác `nullptr`.",
        rag_topics=["out of bounds", "null pointer dereference", "buffer overflow", "vector bounds"],
    ),
    ErrorLabelSpec(
        label_id="MEMORY_LIFECYCLE_ERROR",
        name_en="Memory Lifecycle Error",
        name_vi="Lỗi vòng đời bộ nhớ (Leak, UAF, Double Free)",
        group_name="Memory & Runtime",
        description="Use-after-free, double free, memory leak do quên giải phóng, con trỏ treo (dangling pointer) hoặc trả về tham chiếu tới biến cục bộ.",
        detection_criteria="Dùng `new`/`malloc` không có `delete`/`free`, giải phóng hai lần, truy cập con trỏ sau `delete`, hoặc return `&local_var`.",
        bad_example="int* f() { int x = 10; return &x; } // dangling pointer",
        good_example="int f() { int x = 10; return x; }",
        common_causes="Quản lý bộ nhớ thủ công bằng raw pointer thay vì RAII/smart pointers hoặc container chuẩn.",
        fix_guide="Ưu tiên `std::vector`, `std::unique_ptr`, không trả về địa chỉ/tham chiếu biến cục bộ.",
        rag_topics=["use after free", "memory leak", "double free", "dangling pointer", "RAII"],
    ),
    ErrorLabelSpec(
        label_id="RUNTIME_ARITHMETIC_OR_EXCEPTION",
        name_en="Runtime Arithmetic Error or Unhandled Exception",
        name_vi="Lỗi số học khi chạy hoặc ngoại lệ không được xử lý",
        group_name="Memory & Runtime",
        description="Chia hoặc chia lấy dư cho 0, phép toán số học không hợp lệ, ngoại lệ `std::stoi`/`at()` không bắt hoặc hành vi không xác định (UB).",
        detection_criteria="Biểu thức `a / b` hoặc `a % b` khi `b` có thể bằng 0; gọi `.at()`/`stoi()` trên dữ liệu không hợp lệ; shift bit quá độ rộng kiểu.",
        bad_example="int res = total / count; // count may be 0",
        good_example="int res = (count == 0) ? 0 : (total / count);",
        common_causes="Không kiểm tra mẫu số bằng 0 trước phép chia/modulo.",
        fix_guide="Kiểm tra điều kiện `divisor != 0` trước khi chia hoặc modulo; kiểm tra phạm vi trước khi shift/chuyển đổi.",
        rag_topics=["division by zero", "modulo by zero", "undefined behavior", "exceptions"],
    ),
    ErrorLabelSpec(
        label_id="RUNTIME_LOOP_OR_STACK_OVERFLOW",
        name_en="Infinite Loop or Stack Overflow",
        name_vi="Vòng lặp vô hạn hoặc tràn ngăn xếp",
        group_name="Memory & Runtime",
        description="Vòng lặp `while`/`for` không có điều kiện dừng hợp lệ, đệ quy thiếu base case hoặc đệ quy quá sâu/mảng cục bộ quá lớn gây tràn stack.",
        detection_criteria="Biến điều kiện vòng lặp không thay đổi, đệ quy thiếu điều kiện dừng hoặc độ sâu ~10^5, hoặc mảng cục bộ > vài MB trong hàm.",
        bad_example="int f(int n) { return n + f(n - 1); } // missing base case",
        good_example="int f(int n) { return n <= 0 ? 0 : n + f(n - 1); }",
        common_causes="Quên cập nhật biến lặp trong `while`, thiếu base case đệ quy, khai báo mảng `int a[1000000]` bên trong `main()`.",
        fix_guide="Đảm bảo điều kiện dừng luôn đạt được; đưa mảng lớn ra ngoài hàm hoặc dùng `std::vector`; chuyển đệ quy sâu sang vòng lặp.",
        rag_topics=["infinite loop", "stack overflow", "recursion base case", "heap vs stack"],
    ),
    # 3. Nhóm Lỗi Biến & Kiểu Dữ Liệu
    ErrorLabelSpec(
        label_id="TYPE_DECLARATION_OR_SCOPE",
        name_en="Variable Declaration, Initialization, or Scope Error",
        name_vi="Lỗi khai báo, khởi tạo hoặc phạm vi biến",
        group_name="Variables & Types",
        description="Dùng biến chưa khởi tạo (giá trị rác), định danh chưa khai báo, hoặc che khuất biến (variable shadowing) gây đọc/ghi nhầm biến.",
        detection_criteria="Biến cục bộ kiểu nguyên thủy đọc trước khi gán; khai báo lại cùng tên biến trong khối lồng nhau; dùng biến ngoài scope.",
        bad_example="int sum; for (int i = 0; i < n; i++) sum += a[i]; // sum uninitialized",
        good_example="int sum = 0; for (int i = 0; i < n; i++) sum += a[i];",
        common_causes="Quên `= 0` khi khai báo biến tổng/đếm; đặt tên biến trùng trong vòng lặp lồng nhau.",
        fix_guide="Luôn khởi tạo biến khi khai báo và tránh đặt trùng tên biến ở scope trong.",
        rag_topics=["uninitialized variable", "variable shadowing", "variable scope"],
    ),
    ErrorLabelSpec(
        label_id="TYPE_MISMATCH_OR_OVERFLOW",
        name_en="Type Mismatch or Integer Overflow",
        name_vi="Sai kiểu dữ liệu hoặc tràn số nguyên",
        group_name="Variables & Types",
        description="Tràn số `int` (cần `long long`), mất độ chính xác số thực (`int/int` thay vì `double`), xung đột `signed`/`unsigned`, hoặc ép kiểu sai.",
        detection_criteria="Phép nhân/cộng vượt 2*10^9 dùng `int`; chia hai số nguyên khi cần kết quả thực; `i < v.size() - 1` khi `v.empty()` (underflow `size_t`).",
        bad_example="int ans = n * (n + 1) / 2; // overflows 32-bit int when n = 10^5",
        good_example="long long ans = 1LL * n * (n + 1) / 2;",
        common_causes="Không dùng `long long`/`1LL`; dùng `v.size() - 1` kiểu `size_t` khi vector rỗng.",
        fix_guide="Dùng `long long` cho tích/tổng lớn; ép kiểu `(int)v.size()` hoặc kiểm tra `!v.empty()`; dùng `1.0 * a / b` cho số thực.",
        rag_topics=["integer overflow", "long long", "signed unsigned mismatch", "floating point precision"],
    ),
    # 4. Nhóm Lỗi Nhập Xuất — I/O
    ErrorLabelSpec(
        label_id="IO_INPUT_ERROR",
        name_en="Input Parsing or Reading Error",
        name_vi="Lỗi đọc hoặc phân tích dữ liệu đầu vào",
        group_name="Input / Output",
        description="Đọc sai định dạng input, thiếu vòng lặp đọc hết input, trôi lệnh `getline` sau `cin >>`, hoặc đọc sai thứ tự/số lượng biến.",
        detection_criteria="Dùng `getline` ngay sau `cin >>` mà không bỏ `\n`; đọc thiếu biến hoặc không đọc hết nhiều test case.",
        bad_example="int n; string s; cin >> n; getline(cin, s); // reads empty line",
        good_example="int n; string s; cin >> n; cin.ignore(); getline(cin, s);",
        common_causes="Không xử lý ký tự xuống dòng còn sót trong buffer; đọc sai thứ tự input của đề.",
        fix_guide="Dùng `cin >> ws` hoặc `cin.ignore()` trước `getline`; kiểm tra kỹ định dạng Input trong đề bài.",
        rag_topics=["cin getline", "input parsing", "EOF loop", "whitespace handling"],
    ),
    ErrorLabelSpec(
        label_id="IO_OUTPUT_ERROR",
        name_en="Output Formatting or Value Error",
        name_vi="Lỗi định dạng hoặc giá trị đầu ra",
        group_name="Input / Output",
        description="Sai dấu cách/xuống dòng, thiếu `fixed << setprecision`, in thừa dữ liệu debug hoặc thiếu kết quả cần in.",
        detection_criteria="In thiếu `\n` giữa các test case, sai số chữ số thập phân, in chữ hoa/thường sai (`yes` vs `YES`), hoặc để sót `cout << debug`.",
        bad_example="cout << ans; // missing newline or setprecision for floating point",
        good_example="cout << fixed << setprecision(6) << ans << '\\n';",
        common_causes="Quên xuống dòng, quên `setprecision`, hoặc quên xóa lệnh in debug.",
        fix_guide="Đối chiếu từng ký tự định dạng Output với Sample Output và xóa toàn bộ lệnh in debug.",
        rag_topics=["output formatting", "setprecision", "trailing whitespace", "newline"],
    ),
    # 5. Nhóm Lỗi Cú Pháp & Biên Dịch
    ErrorLabelSpec(
        label_id="SYNTAX_ERROR",
        name_en="Syntax Error",
        name_vi="Lỗi cú pháp",
        group_name="Syntax & Compilation",
        description="Thiếu dấu `;`, thiếu ngoặc `{}`/`()`, khai báo không hợp lệ khiến trình biên dịch báo lỗi cú pháp ngay từ đầu.",
        detection_criteria="Compiler diagnostic báo `expected ';'`, `expected '}'`, `expected ')'`, hoặc `expected expression`.",
        bad_example="int main() { int x = 5 return 0; }",
        good_example="int main() { int x = 5; return 0; }",
        common_causes="Gõ thiếu dấu chấm phẩy, đóng/mở ngoặc không cân xứng.",
        fix_guide="Đọc số dòng trong thông báo lỗi trình biên dịch để bổ sung dấu `;` hoặc ngoặc còn thiếu.",
        rag_topics=["syntax error", "missing semicolon", "mismatched braces"],
    ),
    ErrorLabelSpec(
        label_id="COMPILE_LINK_OR_TYPE_ERROR",
        name_en="Compilation, Linking, or Type Error",
        name_vi="Lỗi biên dịch, liên kết hoặc kiểu khi biên dịch",
        group_name="Syntax & Compilation",
        description="Dùng định danh chưa khai báo (ví dụ biến/hàm chưa được khai báo), thiếu `#include`, gọi hàm sai chữ ký/kiểu tham số, lỗi template hoặc tham chiếu chưa được định nghĩa (undefined reference).",
        detection_criteria="Compiler diagnostic báo `was not declared in this scope`, `use of undeclared identifier`, `undeclared identifier`, `no matching function for call`, `undefined reference`, hoặc lỗi template.",
        bad_example="int main() { cout << c++; } // c was not declared",
        good_example="#include <vector>\nusing namespace std;\nint main() { vector<int> a; return 0; }",
        common_causes="Thiếu header chuẩn (`<algorithm>`, `<vector>`, `<cmath>`), sai tên/tham số hàm hoặc thiếu định nghĩa hàm.",
        fix_guide="Thêm đầy đủ `#include` cần thiết và kiểm tra lại chữ ký hàm, kiểu trả về.",
        rag_topics=["undeclared identifier", "undeclared variable", "was not declared in this scope", "missing include", "undefined reference", "template error", "function signature"],
    ),
    # 6. Nhóm Lỗi Thiết Kế & Cấu Trúc
    ErrorLabelSpec(
        label_id="DESIGN_STRUCTURE_ISSUE",
        name_en="Code Design or Structure Issue",
        name_vi="Vấn đề thiết kế hàm hoặc cấu trúc chương trình",
        group_name="Design & Structure",
        description="Tổ chức hàm, quản lý trạng thái toàn cục, phân chia module hoặc cấu trúc dữ liệu rời rạc gây khó bảo trì hoặc dễ phát sinh bug.",
        detection_criteria="Lạm dụng biến toàn cục không reset giữa các lần gọi, hàm quá dài trộn lẫn I/O và xử lý, hoặc thiết kế đệ quy/state rối rắm.",
        bad_example="int g[100]; // global state mutated across test cases without reset",
        good_example="void solve() { vector<int> g(n, 0); ... }",
        common_causes="Dùng biến toàn cục cho mọi thứ, nhồi toàn bộ logic vào `main()` không tách hàm.",
        fix_guide="Đóng gói trạng thái trong hàm/struct rõ ràng và tách biệt phần đọc input, xử lý, xuất output.",
        rag_topics=["code structure", "global state", "modular functions", "data structure design"],
    ),
    # 7. Nhóm Nhãn Đặc Biệt
    ErrorLabelSpec(
        label_id="QUALITY_NO_ERROR",
        name_en="No Error Detected",
        name_vi="Chưa phát hiện lỗi",
        group_name="Special",
        description="Mã nguồn hợp lệ, đúng logic, không phát hiện lỗi cú pháp, bộ nhớ hay hiệu năng đáng kể dựa trên bằng chứng hiện có.",
        detection_criteria="Verdict Accepted hoặc kiểm tra tĩnh/logic không tìm thấy khiếm khuyết có bằng chứng.",
        bad_example="// N/A (nhãn dành cho code không phát hiện lỗi)",
        good_example="#include <iostream>\nusing namespace std;\nint main() { int a, b; if (cin >> a >> b) cout << a + b << '\\n'; return 0; }",
        common_causes="Chương trình đã xử lý đúng yêu cầu và các trường hợp biên.",
        fix_guide="Không cần sửa lỗi.",
        rag_topics=["clean code", "accepted solution"],
    ),
    ErrorLabelSpec(
        label_id="QUALITY_POTENTIAL_ISSUE",
        name_en="Potential Issue Requiring Review",
        name_vi="Có vấn đề tiềm ẩn cần kiểm tra",
        group_name="Special",
        description="Có dấu hiệu rủi ro tiềm ẩn (ví dụ: thiếu kiểm tra biên nhẹ, phụ thuộc giả định ngầm) nhưng chưa đủ chắc chắn để kết luận lỗi trực tiếp.",
        detection_criteria="Không thấy lỗi crash/WA rõ ràng trong ngữ cảnh hiện tại nhưng có pattern dễ gây lỗi nếu input thay đổi.",
        bad_example="cin >> n; int a[1000]; // assumes n <= 1000 without checking",
        good_example="cin >> n; vector<int> a(n);",
        common_causes="Giả định ngầm về kích thước hoặc định dạng đầu vào.",
        fix_guide="Xem xét bổ sung kiểm tra ràng buộc hoặc dùng container động để an toàn hơn.",
        rag_topics=["defensive programming", "potential risk", "input validation"],
    ),
    ErrorLabelSpec(
        label_id="UNKNOWN_OR_INSUFFICIENT_INFO",
        name_en="Unknown Error or Insufficient Evidence",
        name_vi="Không đủ bằng chứng hoặc chưa phân loại được",
        group_name="Special",
        description="Thiếu thông tin đề bài, thiếu compiler diagnostic hoặc bằng chứng trong source code không đủ để kết luận nguyên nhân lỗi.",
        detection_criteria="Code bị cắt cụt, thiếu đề bài để xác minh logic đúng/sai, hoặc lỗi chưa khớp rõ ràng với nhãn nào.",
        bad_example="// Incomplete snippet without problem statement",
        good_example="// Provide complete code and problem context for accurate classification",
        common_causes="Thiếu đề bài, thiếu log lỗi biên dịch/runtime hoặc code không đầy đủ.",
        fix_guide="Cung cấp đầy đủ mã nguồn, đề bài và thông báo lỗi thực thi để phân tích chính xác hơn.",
        rag_topics=["insufficient evidence", "general debugging"],
    ),
]


def seed_default_taxonomy(db_path: Path | None = None) -> int:
    """Ensure the fixed taxonomy version and all 18 official labels exist in SQLite."""
    ensure_schema(db_path)
    inserted = 0
    with db_session(db_path) as conn:
        conn.execute(
            """
            INSERT OR IGNORE INTO taxonomy_versions (version, description, created_by)
            VALUES (?, ?, ?)
            """,
            (
                TAXONOMY_VERSION,
                "Official 18-label C/C++ error taxonomy across 7 groups",
                "system",
            ),
        )
        for spec in DEFAULT_TAXONOMY:
            cur = conn.execute(
                """
                INSERT OR IGNORE INTO error_labels (
                    label_id, name_en, name_vi, group_name, description,
                    detection_criteria, bad_example, good_example,
                    common_causes, fix_guide, rag_topics, is_active, taxonomy_version
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    spec.label_id,
                    spec.name_en,
                    spec.name_vi,
                    spec.group_name,
                    spec.description,
                    spec.detection_criteria,
                    spec.bad_example,
                    spec.good_example,
                    spec.common_causes,
                    spec.fix_guide,
                    json.dumps(spec.rag_topics, ensure_ascii=False),
                    1 if spec.is_active else 0,
                    spec.taxonomy_version,
                ),
            )
            if cur.rowcount > 0:
                inserted += 1
    return inserted


def _row_to_label(row: Any) -> dict[str, Any]:
    topics = []
    try:
        topics = json.loads(row["rag_topics"] or "[]")
    except (ValueError, TypeError):
        topics = []
    return {
        "label_id": row["label_id"],
        "name_en": row["name_en"],
        "name_vi": row["name_vi"],
        "group_name": row["group_name"],
        "description": row["description"],
        "detection_criteria": row["detection_criteria"],
        "bad_example": row["bad_example"],
        "good_example": row["good_example"],
        "common_causes": row["common_causes"],
        "fix_guide": row["fix_guide"],
        "rag_topics": topics,
        "is_active": bool(row["is_active"]),
        "taxonomy_version": row["taxonomy_version"],
        "doc_count": int(row["doc_count"]) if "doc_count" in row.keys() else 0,
        "verified_count": int(row["verified_count"]) if "verified_count" in row.keys() else 0,
    }


def list_labels(
    *,
    active_only: bool = False,
    db_path: Path | None = None,
) -> list[dict[str, Any]]:
    seed_default_taxonomy(db_path)
    with db_session(db_path) as conn:
        where = "WHERE l.is_active = 1" if active_only else ""
        rows = conn.execute(
            f"""
            SELECT l.*,
                   (SELECT COUNT(1) FROM rag_documents d WHERE d.label_id = l.label_id) AS doc_count,
                   (SELECT COUNT(1) FROM owen_annotations a
                    WHERE a.verification_status = 'VERIFIED'
                      AND a.verified_labels_json LIKE '%' || l.label_id || '%') AS verified_count
            FROM error_labels l
            {where}
            ORDER BY l.group_name, l.label_id
            """
        ).fetchall()
    return [_row_to_label(r) for r in rows]


def get_label(label_id: str, db_path: Path | None = None) -> dict[str, Any] | None:
    seed_default_taxonomy(db_path)
    with db_session(db_path) as conn:
        row = conn.execute(
            """
            SELECT l.*,
                   (SELECT COUNT(1) FROM rag_documents d WHERE d.label_id = l.label_id) AS doc_count,
                   (SELECT COUNT(1) FROM owen_annotations a
                    WHERE a.verification_status = 'VERIFIED'
                      AND a.verified_labels_json LIKE '%' || l.label_id || '%') AS verified_count
            FROM error_labels l
            WHERE l.label_id = ?
            """,
            (label_id,),
        ).fetchone()
    return _row_to_label(row) if row else None


def get_valid_label_ids(active_only: bool = True, db_path: Path | None = None) -> set[str]:
    return {item["label_id"] for item in list_labels(active_only=active_only, db_path=db_path)}


def upsert_label(
    payload: dict[str, Any],
    *,
    actor: str = "admin",
    db_path: Path | None = None,
) -> dict[str, Any]:
    seed_default_taxonomy(db_path)
    label_id = str(payload["label_id"]).strip().upper()
    version = str(payload.get("taxonomy_version") or TAXONOMY_VERSION).strip()
    rag_topics = payload.get("rag_topics", [])
    if isinstance(rag_topics, str):
        rag_topics = [t.strip() for t in rag_topics.split(",") if t.strip()]

    with db_session(db_path) as conn:
        conn.execute(
            """
            INSERT OR IGNORE INTO taxonomy_versions (version, description, created_by)
            VALUES (?, ?, ?)
            """,
            (version, f"Updated by {actor}", actor),
        )
        conn.execute(
            """
            INSERT INTO error_labels (
                label_id, name_en, name_vi, group_name, description,
                detection_criteria, bad_example, good_example,
                common_causes, fix_guide, rag_topics, is_active, taxonomy_version,
                updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, CURRENT_TIMESTAMP)
            ON CONFLICT(label_id) DO UPDATE SET
                name_en = excluded.name_en,
                name_vi = excluded.name_vi,
                group_name = excluded.group_name,
                description = excluded.description,
                detection_criteria = excluded.detection_criteria,
                bad_example = excluded.bad_example,
                good_example = excluded.good_example,
                common_causes = excluded.common_causes,
                fix_guide = excluded.fix_guide,
                rag_topics = excluded.rag_topics,
                is_active = excluded.is_active,
                taxonomy_version = excluded.taxonomy_version,
                updated_at = CURRENT_TIMESTAMP
            """,
            (
                label_id,
                str(payload["name_en"]).strip(),
                str(payload["name_vi"]).strip(),
                str(payload.get("group_name") or "Custom").strip(),
                str(payload["description"]).strip(),
                str(payload.get("detection_criteria") or "").strip(),
                str(payload.get("bad_example") or "").strip(),
                str(payload.get("good_example") or "").strip(),
                str(payload.get("common_causes") or "").strip(),
                str(payload.get("fix_guide") or "").strip(),
                json.dumps(rag_topics, ensure_ascii=False),
                1 if payload.get("is_active", True) else 0,
                version,
            ),
        )
    result = get_label(label_id, db_path=db_path)
    assert result is not None
    return result


def get_taxonomy_summary_for_prompt(db_path: Path | None = None) -> str:
    """Compact taxonomy reference injected into Owen's system/user prompt."""
    labels = list_labels(active_only=True, db_path=db_path)
    lines = ["Approved Error Taxonomy (ONLY use these exact label_id values):"]
    for lbl in labels:
        lines.append(
            f"- {lbl['label_id']} [{lbl['group_name']}]: {lbl['name_en']} — {lbl['description']} "
            f"(Criteria: {lbl['detection_criteria']})"
        )
    return "\n".join(lines)
