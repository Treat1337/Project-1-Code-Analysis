"""
tests/test_owen_rag_system.py — Comprehensive tests for Fixed Taxonomy,
Owen Annotation Validation, Label Verification + Audit, Per-Label RAG Isolation,
Admin RBAC, Owen+RAG Pipeline, and Evaluation Metrics.
"""
from __future__ import annotations

import hashlib
import io
import json
import shutil
import sqlite3
import subprocess
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest.mock import patch

from fastapi import HTTPException
from starlette.requests import Request

from app.api.admin_rag import api_admin_list_rag_docs, require_admin
from app.main import health
from app.services.db_store import db_session, ensure_schema
from app.services.evaluation import evaluate_owen_annotations, evaluate_rag_quality
from app.services.label_rag import (
    add_or_update_document,
    delete_document,
    extract_text_from_upload,
    list_documents,
    retrieve_for_label,
    retrieve_for_labels,
)
from app.services.label_verifier import (
    export_verified_dataset,
    get_audit_history,
    review_annotation,
)
from app.services.owen_annotator import (
    annotate_submission,
    run_batch_annotation,
    validate_owen_output,
    normalize_primary_label,
)
from app.services.owen_rag_pipeline import (
    analyze_accepted_optimization,
    analyze_accepted_potential_issues,
    run_owen_rag_analysis,
)
from app.services.taxonomy import DEFAULT_TAXONOMY, list_labels, seed_default_taxonomy


def _setup_users_and_sessions(db_path: Path) -> tuple[str, str]:
    """Create Go-compatible users/sessions tables with one admin and one regular user."""
    conn = sqlite3.connect(str(db_path))
    try:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS users (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                username TEXT NOT NULL UNIQUE,
                email TEXT,
                password_hash TEXT NOT NULL,
                role TEXT NOT NULL DEFAULT 'user',
                created_at DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP
            );
            CREATE TABLE IF NOT EXISTS sessions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id INTEGER NOT NULL,
                token_hash TEXT NOT NULL UNIQUE,
                expires_at DATETIME NOT NULL,
                created_at DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP
            );
            """
        )
        conn.execute(
            "INSERT INTO users (username, password_hash, role) VALUES ('admin_user', 'h', 'admin')"
        )
        conn.execute(
            "INSERT INTO users (username, password_hash, role) VALUES ('normal_user', 'h', 'user')"
        )
        admin_tok = "tok_admin_123"
        user_tok = "tok_user_123"
        conn.execute(
            "INSERT INTO sessions (user_id, token_hash, expires_at) VALUES (1, ?, '2099-01-01T00:00:00Z')",
            (hashlib.sha256(admin_tok.encode()).hexdigest(),),
        )
        conn.execute(
            "INSERT INTO sessions (user_id, token_hash, expires_at) VALUES (2, ?, '2099-01-01T00:00:00Z')",
            (hashlib.sha256(user_tok.encode()).hexdigest(),),
        )
        conn.commit()
    finally:
        conn.close()
    return admin_tok, user_tok


class OwenRagSystemTests(unittest.TestCase):
    def test_taxonomy_has_18_official_labels(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            db = Path(tmp) / "test.db"
            seed_default_taxonomy(db)
            labels = list_labels(db_path=db)
            self.assertEqual(len(labels), 18)
            ids = {l["label_id"] for l in labels}
            self.assertEqual(ids, {s.label_id for s in DEFAULT_TAXONOMY})

    def test_owen_validation_rejects_unknown_label_and_clamps_lines(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            db = Path(tmp) / "test.db"
            seed_default_taxonomy(db)
            raw = json.dumps({
                "submission_id": "S1",
                "classification_status": "classified",
                "labels": [
                    {
                        "label_id": "FAKE_INVENTED_LABEL",
                        "confidence": 0.9,
                        "severity": "high",
                        "evidence": "invented",
                        "suspected_lines": [1],
                        "explanation": "invalid label",
                    },
                    {
                        "label_id": "LOGIC_WRONG_CONDITION_OR_BRANCH",
                        "confidence": 0.85,
                        "severity": "high",
                        "evidence": "for (int i = 0; i <= n; i++)",
                        "suspected_lines": [3, 999],
                        "explanation": "off-by-one loop bound",
                    },
                ],
                "insufficient_evidence": False,
                "needs_review": False,
            })
            out, warnings = validate_owen_output(
                raw,
                submission_id="S1",
                problem_id="p00001",
                source_code="line1\nline2\nline3\nline4\n",
                db_path=db,
            )
            self.assertEqual([l.label_id for l in out.labels], ["LOGIC_WRONG_CONDITION_OR_BRANCH"])
            self.assertEqual(out.labels[0].suspected_lines, [3])
            self.assertTrue(out.needs_review)
            self.assertTrue(any("FAKE_INVENTED_LABEL" in w for w in warnings))

    def test_batch_annotation_resume_and_verification_audit(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            db = root / "test.db"
            out_dir = root / "pipeline"
            ensure_schema(db)

            def fake_llm(_prompt: str) -> tuple[str, str]:
                return (
                    json.dumps({
                        "submission_id": "X",
                        "classification_status": "classified",
                        "labels": [{
                            "label_id": "SYNTAX_ERROR",
                            "confidence": 0.95,
                            "severity": "high",
                            "evidence": "int x = 5 without semicolon",
                            "suspected_lines": [2],
                            "explanation": "Missing semicolon at line 2",
                            "suggested_fix": "Add ';' at end of line 2",
                        }],
                        "insufficient_evidence": False,
                        "needs_review": False,
                    }),
                    "qwen3.5:4b",
                )

            records = [
                {"submission_id": "SUB1", "problem_id": "p00001", "verdict": "CE", "source_code": "int main() {\nint x = 5\nreturn 0;\n}"},
                {"submission_id": "SUB2", "problem_id": "p00001", "verdict": "CE", "source_code": "int main() {\nint y = 6\nreturn 0;\n}"},
            ]
            res1 = run_batch_annotation(records, output_dir=out_dir, batch_size=1, resume=True, llm_caller=fake_llm, db_path=db)
            self.assertEqual(res1["processed"], 2)
            # Resume should skip both already-annotated records
            res2 = run_batch_annotation(records, output_dir=out_dir, batch_size=1, resume=True, llm_caller=fake_llm, db_path=db)
            self.assertEqual(res2["skipped_already_annotated"], 2)
            self.assertEqual(res2["processed"], 0)

            # Admin review & export
            review_annotation(submission_id="SUB1", action="ACCEPT", actor="admin1", note="Confirmed", db_path=db)
            review_annotation(submission_id="SUB2", action="REJECT", actor="admin1", note="Wrong", db_path=db)
            hist = get_audit_history("SUB1", db_path=db)
            self.assertEqual(len(hist), 1)
            self.assertEqual(hist[0]["new_status"], "VERIFIED")

            exp = export_verified_dataset(output_dir=out_dir, db_path=db)
            self.assertEqual(exp["verified_count"], 1)

    def test_rag_isolation_dedup_update_delete_and_docx(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            db = Path(tmp) / "test.db"
            ensure_schema(db)

            doc1 = add_or_update_document(
                label_id="RUNTIME_ARITHMETIC_OR_EXCEPTION",
                filename="div_zero.md",
                file_type="md",
                content="Always check divisor != 0 before performing integer division or modulo.",
                uploaded_by="admin",
                db_path=db,
            )
            self.assertFalse(doc1["reused_existing_embeddings"])

            # Unchanged content_hash -> reuse embeddings
            doc1_same = add_or_update_document(
                label_id="RUNTIME_ARITHMETIC_OR_EXCEPTION",
                filename="div_zero.md",
                file_type="md",
                content="Always check divisor != 0 before performing integer division or modulo.",
                uploaded_by="admin",
                document_id=doc1["document_id"],
                db_path=db,
            )
            self.assertTrue(doc1_same["reused_existing_embeddings"])

            # Strict label isolation: querying SYNTAX_ERROR must NOT return div_zero.md
            syntax_hits = retrieve_for_label(
                label_id="SYNTAX_ERROR",
                query="divisor != 0 integer division",
                top_k=5,
                db_path=db,
            )
            self.assertTrue(all(h["label_id"] == "SYNTAX_ERROR" for h in syntax_hits))
            self.assertFalse(any(h["document_id"] == doc1["document_id"] for h in syntax_hits))

            # Delete document removes chunks too
            self.assertTrue(delete_document(doc1["document_id"], db_path=db))
            with db_session(db) as conn:
                cnt = conn.execute(
                    "SELECT COUNT(1) FROM rag_chunks WHERE document_id = ?",
                    (doc1["document_id"],),
                ).fetchone()[0]
            self.assertEqual(cnt, 0)

            # DOCX extraction
            buf = io.BytesIO()
            with zipfile.ZipFile(buf, "w") as zf:
                zf.writestr(
                    "word/document.xml",
                    '<?xml version="1.0"?><w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"><w:body><w:p><w:r><w:t>Hello DOCX RAG</w:t></w:r></w:p></w:body></w:document>',
                )
            txt, ftype = extract_text_from_upload("guide.docx", buf.getvalue())
            self.assertEqual(ftype, "docx")
            self.assertIn("Hello DOCX RAG", txt)

    def test_rag_retrieves_each_label_only_once(self) -> None:
        hit = {
            "document_id": "doc_syntax",
            "chunk_id": "doc_syntax_c000",
            "filename": "syntax.md",
            "content": "Syntax guidance",
            "score": 0.9,
        }
        with patch("app.services.label_rag.retrieve_for_label", return_value=[hit]) as retrieve:
            results = retrieve_for_labels(
                label_ids=["SYNTAX_ERROR", "SYNTAX_ERROR", "COMPILE_LINK_OR_TYPE_ERROR"],
                query="compiler error",
            )

        self.assertEqual(retrieve.call_count, 2)
        self.assertEqual(
            list(results),
            ["SYNTAX_ERROR", "COMPILE_LINK_OR_TYPE_ERROR"],
        )
        self.assertEqual(results["SYNTAX_ERROR"], [hit])

    def test_owen_rag_pipeline_and_admin_rbac_api(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            db = Path(tmp) / "test.db"
            ensure_schema(db)
            admin_tok, user_tok = _setup_users_and_sessions(db)

            def fake_llm(_prompt: str) -> tuple[str, str]:
                return (
                    json.dumps({
                        "submission_id": "live_analysis",
                        "classification_status": "classified",
                        "labels": [{
                            "label_id": "MEMORY_INVALID_ACCESS_OR_BOUNDS",
                            "confidence": 0.91,
                            "severity": "high",
                            "evidence": "a[5] accessed on array of size 5",
                            "suspected_lines": [3],
                            "explanation": "Index 5 is out of bounds for array of length 5.",
                            "suggested_fix": "Use i < 5 instead of i <= 5.",
                        }],
                        "insufficient_evidence": False,
                        "needs_review": False,
                    }),
                    "qwen3.5:4b",
                )

            with patch("app.config.APP_DB_PATH", db):
                report = run_owen_rag_analysis(
                    code="int main() {\nint a[5];\na[5] = 1;\nreturn 0;\n}",
                    llm_caller=fake_llm,
                    db_path=db,
                )
                self.assertEqual(report["pipeline_version"], "owen-rag-v1")
                self.assertFalse(report["is_verified_ground_truth"])
                self.assertEqual(report["labels"][0]["label_id"], "MEMORY_INVALID_ACCESS_OR_BOUNDS")
                self.assertIn("MEMORY_INVALID_ACCESS_OR_BOUNDS", report["rag_references"])

                # Unauthenticated -> 401
                req_unauth = Request({"type": "http", "headers": []})
                with self.assertRaises(HTTPException) as ctx1:
                    require_admin(req_unauth)
                self.assertEqual(ctx1.exception.status_code, 401)

                # Non-admin user -> 403
                req_user = Request({
                    "type": "http",
                    "headers": [(b"cookie", f"ca_session={user_tok}".encode())],
                })
                with self.assertRaises(HTTPException) as ctx2:
                    require_admin(req_user)
                self.assertEqual(ctx2.exception.status_code, 403)

                # Admin user -> succeeds
                req_admin = Request({
                    "type": "http",
                    "headers": [(b"cookie", f"ca_session={admin_tok}".encode())],
                })
                admin_identity = require_admin(req_admin)
                self.assertEqual(admin_identity["role"], "admin")
                docs_res = api_admin_list_rag_docs(admin=admin_identity)
                self.assertIn("documents", docs_res)

                # Legacy 3 models removed from /health
                health_data = health()
                self.assertEqual(health_data["pipeline_version"], "owen-rag-v1")
                self.assertNotIn("classifier", health_data)
                self.assertNotIn("models", health_data)

    def test_compiler_undeclared_identifier_overrides_ignored_llm_result(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            db = Path(tmp) / "test.db"
            ensure_schema(db)
            code = "#include <iostream>\nint main() {\n  std::cout << c++;\n  return 0;\n}"
            diagnostic = "main.cpp:3:16: error: ‘c’ was not declared in this scope"

            def fake_llm(prompt: str) -> tuple[str, str]:
                self.assertIn(diagnostic, prompt)
                self.assertIn("3:   std::cout << c++;", prompt)
                return (
                    json.dumps({
                        "submission_id": "live_analysis",
                        "classification_status": "no_error",
                        "labels": [{
                            "label_id": "QUALITY_NO_ERROR",
                            "confidence": 0.9,
                            "severity": "low",
                            "evidence": "No obvious issue found.",
                            "suspected_lines": [],
                            "explanation": "No error detected.",
                        }],
                        "insufficient_evidence": False,
                        "needs_review": False,
                    }),
                    "test-model",
                )

            report = run_owen_rag_analysis(
                code=code,
                original_verdict="Compilation Error",
                compiler_diagnostics=diagnostic,
                llm_caller=fake_llm,
                db_path=db,
            )

        compile_labels = [
            label for label in report["labels"]
            if label["label_id"] == "COMPILE_LINK_OR_TYPE_ERROR"
        ]
        self.assertEqual(len(compile_labels), 1)
        self.assertEqual(compile_labels[0]["suspected_lines"], [3])
        self.assertIn("‘c’ was not declared", compile_labels[0]["evidence"])
        self.assertEqual(compile_labels[0]["evidence_source"], "compiler_diagnostic")
        self.assertEqual(report["analysis_status"], "classified")
        self.assertEqual(report["error_annotations"], [])
        self.assertIn("chưa được khai báo", report["overall_assessment"])

    def test_compiler_and_owen_duplicate_label_are_merged(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            db = Path(tmp) / "test.db"
            ensure_schema(db)
            code = "#include <iostream>\nint main() {\n  std::cout << ans;\n  return 0;\n}"
            diagnostic = "main.cpp:3:16: error: ‘ans’ was not declared in this scope"

            def fake_llm(_prompt: str) -> tuple[str, str]:
                return (
                    json.dumps({
                        "submission_id": "live_analysis",
                        "classification_status": "classified",
                        "labels": [{
                            "label_id": "COMPILE_LINK_OR_TYPE_ERROR",
                            "confidence": 0.9,
                            "severity": "high",
                            "evidence": "ans is used on line 3 without a declaration.",
                            "suspected_lines": [3],
                            "explanation": "Declare ans before using it.",
                            "suggested_fix": "Add `int ans = 0;` before the output statement.",
                        }],
                        "insufficient_evidence": False,
                        "needs_review": False,
                    }),
                    "test-model",
                )

            report = run_owen_rag_analysis(
                code=code,
                original_verdict="Compilation Error",
                compiler_diagnostics=diagnostic,
                llm_caller=fake_llm,
                db_path=db,
            )

        duplicates = [
            label for label in report["labels"]
            if label["label_id"] == "COMPILE_LINK_OR_TYPE_ERROR"
        ]
        self.assertEqual(len(duplicates), 1)
        merged = duplicates[0]
        self.assertEqual(merged["certainty_level"], "confirmed_by_compiler")
        self.assertEqual(merged["evidence_source"], "compiler_diagnostic")
        self.assertIn("was not declared in this scope", merged["evidence"])
        self.assertEqual(merged["explanation"], "Declare ans before using it.")
        self.assertEqual(merged["suggested_fix"], "Add `int ans = 0;` before the output statement.")
        self.assertIsInstance(merged["rag_references"], list)

    def test_real_cpp_compilation_errors_are_not_unknown(self) -> None:
        compiler = shutil.which("g++")
        if not compiler:
            self.skipTest("g++ is not installed")

        examples = (
            (
                "missing_semicolon",
                "#include <iostream>\nint main() {\n  std::cout << 1\n  return 0;\n}\n",
                "SYNTAX_ERROR",
            ),
            ("missing_brace", "int main() {\n  return 0;\n", "SYNTAX_ERROR"),
            ("invalid_declaration", "int main() {\n  int = 1;\n  return 0;\n}\n", "SYNTAX_ERROR"),
            ("undeclared_identifier", "int main() {\n  return missing_value;\n}\n", "COMPILE_LINK_OR_TYPE_ERROR"),
        )
        with tempfile.TemporaryDirectory() as tmp:
            db = Path(tmp) / "test.db"
            ensure_schema(db)
            for name, code, expected_taxonomy_label in examples:
                with self.subTest(name=name):
                    source_path = Path(tmp) / f"{name}.cpp"
                    source_path.write_text(code, encoding="utf-8")
                    result = subprocess.run(
                        [compiler, "-std=c++17", "-fsyntax-only", str(source_path)],
                        capture_output=True,
                        text=True,
                        timeout=15,
                        check=False,
                    )
                    self.assertNotEqual(result.returncode, 0)
                    self.assertTrue(result.stderr.strip(), result.stdout)

                    def fake_llm(prompt: str) -> tuple[str, str]:
                        self.assertIn(result.stderr.strip()[:80], prompt)
                        return (
                            json.dumps({
                                "submission_id": "live_analysis",
                                "classification_status": "unknown",
                                "labels": [{
                                    "label_id": "UNKNOWN_OR_INSUFFICIENT_INFO",
                                    "confidence": 0.3,
                                    "severity": "low",
                                    "evidence": "The original LLM could not classify the issue.",
                                    "suspected_lines": [],
                                    "explanation": "Insufficient evidence.",
                                }],
                                "insufficient_evidence": True,
                                "needs_review": True,
                            }),
                            "test-model",
                        )

                    report = run_owen_rag_analysis(
                        code=code,
                        original_verdict="Compilation Error",
                        compiler_diagnostics=result.stderr,
                        llm_caller=fake_llm,
                        db_path=db,
                    )
                    self.assertEqual(report["analysis_status"], "classified")
                    self.assertEqual(report["primary_label"], "compile_error")
                    self.assertFalse(report["insufficient_evidence"])
                    self.assertFalse(report["needs_review"])
                    self.assertEqual(len(report["labels"]), 1)
                    self.assertEqual(report["labels"][0]["label_id"], expected_taxonomy_label)
                    self.assertEqual(report["labels"][0]["evidence_source"], "compiler_diagnostic")
                    self.assertEqual(len(report["certainty_breakdown"]["confirmed_errors"]), 1)
                    self.assertEqual(report["certainty_breakdown"]["insufficient_evidence"], [])
                    self.assertEqual(report["error_annotations"], [])

    def test_real_cpp_wrong_runtime_and_timeout_cases_have_stable_labels(self) -> None:
        compiler = shutil.which("g++")
        if not compiler:
            self.skipTest("g++ is not installed")

        cases = (
            ("wrong_answer", "#include <iostream>\nint main() { std::cout << 2; }\n", "3\n", "2"),
            ("runtime_error", "int main() { return 1; }\n", "", ""),
            ("time_limit_exceeded", "int main() { while (1) {} }\n", "", ""),
        )
        with tempfile.TemporaryDirectory() as tmp:
            for name, code, expected, _ in cases:
                with self.subTest(case=name):
                    source_path = Path(tmp) / f"{name}.cpp"
                    binary_path = Path(tmp) / f"{name}.exe"
                    source_path.write_text(code, encoding="utf-8")
                    built = subprocess.run(
                        [compiler, "-std=c++17", str(source_path), "-o", str(binary_path)],
                        capture_output=True,
                        text=True,
                        timeout=20,
                        check=False,
                    )
                    self.assertEqual(built.returncode, 0, built.stderr)
                    if name == "time_limit_exceeded":
                        with self.assertRaises(subprocess.TimeoutExpired):
                            subprocess.run(
                                [str(binary_path)],
                                capture_output=True,
                                text=True,
                                timeout=0.2,
                                check=False,
                            )
                        verdict = "Time Limit Exceeded"
                        actual = ""
                    else:
                        executed = subprocess.run(
                            [str(binary_path)],
                            capture_output=True,
                            text=True,
                            timeout=5,
                            check=False,
                        )
                        if name == "wrong_answer":
                            self.assertEqual(executed.returncode, 0)
                            actual = executed.stdout
                            self.assertNotEqual(actual, expected)
                            verdict = "Wrong Answer"
                        else:
                            self.assertNotEqual(executed.returncode, 0)
                            actual = executed.stdout
                            verdict = "Runtime Error"

                    self.assertEqual(
                        normalize_primary_label(verdict, original_verdict=verdict),
                        name,
                    )
                    if name == "wrong_answer":
                        self.assertEqual(
                            normalize_primary_label(
                                "IO_OUTPUT_ERROR",
                                original_verdict=verdict,
                                stdout=actual,
                                expected_stdout=expected,
                                output_diff="actual output differs from expected output",
                            ),
                            "wrong_answer",
                        )

    def test_evaluation_metrics_calculation(self) -> None:
        ann = evaluate_owen_annotations([
            {"gold_labels": ["SYNTAX_ERROR"], "predicted_labels": ["SYNTAX_ERROR"]},
            {"gold_labels": ["UNKNOWN_OR_INSUFFICIENT_INFO"], "predicted_labels": ["UNKNOWN_OR_INSUFFICIENT_INFO"]},
        ])
        self.assertEqual(ann["macro_f1"], 1.0)
        self.assertEqual(ann["unknown_detection_accuracy"], 1.0)

        rag = evaluate_rag_quality([
            {
                "target_label": "SYNTAX_ERROR",
                "expected_doc_ids": ["d1"],
                "retrieved_chunks": [{"label_id": "SYNTAX_ERROR", "document_id": "d1", "score": 0.9}],
                "evidence": "missing semicolon at line 2",
                "explanation": "A semicolon is missing at the end of statement.",
            }
        ])
        self.assertEqual(rag["retrieval_precision"], 1.0)
        self.assertEqual(rag["answer_groundedness"], 1.0)

    def test_accepted_potential_issues_and_optimization(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            db = Path(tmp) / "test.db"
            ensure_schema(db)

            def fake_potential(_prompt: str) -> tuple[str, str]:
                return (
                    json.dumps({
                        "has_potential_issues": True,
                        "overall_assessment": "Code chạy đúng mẫu nhưng có rủi ro tràn số int khi N lớn.",
                        "potential_issues": [{
                            "title": "Integer overflow",
                            "category": "TYPE_MISMATCH_OR_OVERFLOW",
                            "risk_level": "high",
                            "suspected_lines": [3],
                            "trigger_case": "n = 100000",
                            "explanation": "n * (n + 1) vượt 32-bit int.",
                            "mitigation": "Dùng long long.",
                        }],
                    }),
                    "qwen3.5:4b",
                )

            pot = analyze_accepted_potential_issues(
                code="int main(){ int n; cin >> n; cout << n*(n+1)/2; }",
                problem_id="p00001",
                llm_caller=fake_potential,
                db_path=db,
            )
            self.assertEqual(pot["analysis_mode"], "potential_issues")
            self.assertTrue(pot["has_potential_issues"])
            self.assertEqual(len(pot["potential_issues"]), 1)
            self.assertIn("TYPE_MISMATCH_OR_OVERFLOW", pot["rag_references"])

            def fake_opt(_prompt: str) -> tuple[str, str]:
                return (
                    json.dumps({
                        "already_optimal": False,
                        "current_assessment": "Dùng 2 vòng lặp lồng nhau không cần thiết.",
                        "current_time_complexity": "O(N^2)",
                        "current_space_complexity": "O(N)",
                        "optimization_opportunities": ["Thay 2 vòng lặp bằng công thức hoặc hash set."],
                        "proposed_solution": "Dùng vòng lặp đơn O(N).",
                        "optimized_time_complexity": "O(N)",
                        "optimized_space_complexity": "O(1)",
                        "optimized_code": "long long ans = 1LL * n * (n + 1) / 2;",
                    }),
                    "qwen3.5:4b",
                )

            opt = analyze_accepted_optimization(
                code="int main(){ int n; cin >> n; long long s=0; for(int i=1;i<=n;i++) s+=i; }",
                problem_id="p00001",
                llm_caller=fake_opt,
                db_path=db,
            )
            self.assertEqual(opt["analysis_mode"], "optimize")
            self.assertFalse(opt["already_optimal"])
            self.assertEqual(opt["current_time_complexity"], "O(N^2)")
            self.assertEqual(opt["optimized_time_complexity"], "O(N)")
            self.assertIn("1LL", opt["optimized_code"])


if __name__ == "__main__":
    unittest.main()
