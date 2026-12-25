# `tests/` — Bộ kiểm thử Python cho `Code_Analysis`

Thư mục `tests/` được tổ chức thành 4 thư mục con theo nhiệm vụ chính để dễ tra cứu và chạy kiểm thử hồi quy:

| Thư mục con | Phạm vi kiểm thử | Số file test |
|---|---|---:|
| [`models_ml/`](models_ml/README.md) | Tiền xử lý, dataset split/balance, static features, ASTNN, CodeBERT, CodeClassifier và training budget | 6 |
| [`sandbox_execution/`](sandbox_execution/README.md) | Bộ so khớp output, chính sách Docker sandbox fallback, thực thi giới hạn thời gian/bộ nhớ và pipeline judge xác định | 4 |
| [`labeling_rag/`](labeling_rag/README.md) | Taxonomy cố định, kiểm chứng Owen, RAG theo nhãn, độ ổn định Ollama và gán nhãn 2 giai đoạn | 3 |
| [`architecture_api/`](architecture_api/README.md) | Kiến trúc đã tách module, API endpoints, backward-compat imports, services và bộ nạp testcase | 3 |

## Chạy toàn bộ test

Từ thư mục gốc `Code_Analysis`:

```powershell
# Chạy unittest (bỏ qua test_config_3_label_pipeline.py kiểu hàm pytest)
.venv\Scripts\python.exe -m unittest discover -s tests -p "test_*.py" -v

# Chạy file test kiểu pytest trong models_ml
.venv\Scripts\python.exe -m pytest tests/models_ml/test_config_3_label_pipeline.py -v
```
