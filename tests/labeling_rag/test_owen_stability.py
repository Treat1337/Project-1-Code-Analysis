from __future__ import annotations

import json
import tempfile
import unittest
import urllib.error
from pathlib import Path
from unittest.mock import MagicMock, patch

from app.services import owen_annotator, owen_rag_pipeline


class OwenStabilityTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.db_path = Path(self.tmp.name) / "test_owen.db"

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_extract_json_repairs_common_ollama_output_errors(self) -> None:
        malformed_examples = [
            (
                '{"explanation":"Use "x" condition and preserve\nthis line"}',
                'Use "x" condition and preserve\nthis line',
            ),
            (
                '{"first":"value"\n"second":"value",}',
                None,
            ),
            (
                'Additional text\n```json\n{"ok":true,}\n```\nDone',
                None,
            ),
        ]

        for raw, expected_explanation in malformed_examples:
            with self.subTest(raw=raw):
                parsed = owen_annotator._extract_json_object(raw)
                if expected_explanation is not None:
                    self.assertEqual(parsed["explanation"], expected_explanation)
                elif '"ok":true' in raw:
                    self.assertIs(parsed["ok"], True)
                else:
                    self.assertEqual(parsed, {"first": "value", "second": "value"})

    def test_json_call_retries_once_and_uses_safe_error_after_truncation(self) -> None:
        calls: list[str] = []
        responses = iter([
            ('{"truncated":', "qwen3.5:4b"),
            ('{"recovered":true}', "qwen3.5:4b"),
        ])

        def recovering_llm(prompt: str) -> tuple[str, str]:
            calls.append(prompt)
            return next(responses)

        parsed, _, _ = owen_annotator.call_owen_for_json(
            "analysis prompt",
            caller=recovering_llm,
        )
        self.assertEqual(parsed, {"recovered": True})
        self.assertEqual(len(calls), 2)
        self.assertIn("JSON SYNTAX CORRECTION REQUIRED", calls[1])

        calls.clear()

        def truncated_llm(prompt: str) -> tuple[str, str]:
            calls.append(prompt)
            return '{"still_truncated":', "qwen3.5:4b"

        with self.assertRaisesRegex(
            owen_annotator.OwenAPIError,
            "invalid JSON after one repair attempt",
        ):
            owen_annotator.call_owen_for_json("analysis prompt", caller=truncated_llm)
        self.assertEqual(len(calls), 2)

    def test_ollama_generation_requests_json_and_large_response_budget(self) -> None:
        response = MagicMock()
        response.__enter__.return_value.status = 200
        response.__enter__.return_value.read.return_value = json.dumps(
            {"response": '{"ok":true}'}
        ).encode("utf-8")

        with (
            patch.object(owen_annotator, "QWEN_ENABLED", True),
            patch("urllib.request.urlopen", return_value=response) as urlopen,
        ):
            owen_annotator.call_owen_llm("test prompt")

        request = urlopen.call_args.args[0]
        payload = json.loads(request.data)
        self.assertEqual(payload["format"], "json")
        self.assertLessEqual(payload["options"]["temperature"], 0.2)
        self.assertGreaterEqual(payload["options"]["num_predict"], 1024)
        self.assertLessEqual(payload["options"]["num_predict"], 4096)

    def test_malformed_json_fallback_returns_error_without_labels(self) -> None:
        with (
            patch.object(
                owen_annotator,
                "call_owen_llm",
                return_value=('{"truncated":', "qwen3.5:4b"),
            ),
            patch.object(owen_rag_pipeline, "check_owen_quota", return_value={"available": False}),
        ):
            report = owen_rag_pipeline.run_owen_rag_analysis(
                code="int main() { return 0; }\n",
                submission_id="105",
                original_verdict="Wrong Answer",
                db_path=self.db_path,
            )

        self.assertEqual(report["analysis_status"], "error")
        self.assertEqual(report["labels"], [])
        self.assertIn("invalid JSON after one repair attempt", report["error"])
        self.assertNotIn("truncated", report["error"])

    def test_rag_empty_and_rag_unavailable_still_return_owen_analysis(self) -> None:
        def fake_llm(_prompt: str) -> tuple[str, str]:
            return (
                json.dumps(
                    {
                        "submission_id": "101",
                        "problem_id": "p00001",
                        "classification_status": "classified",
                        "labels": [
                            {
                                "label_id": "LOGIC_MISSING_EDGE_CASE",
                                "confidence": 0.9,
                                "severity": "high",
                                "evidence": "if (a < b) return 0;",
                                "suspected_lines": [2],
                                "explanation": "Off-by-one condition",
                                "suggested_fix": "Use <=",
                            }
                        ],
                        "primary_label": "wrong_answer",
                        "primary_label_evidence": "Wrong condition on line 2",
                        "insufficient_evidence": False,
                        "needs_review": False,
                    }
                ),
                "qwen3.5:4b",
            )

        with patch.object(owen_rag_pipeline, "retrieve_for_labels", return_value={}):
            report_empty = owen_rag_pipeline.run_owen_rag_analysis(
                code="int main() {\n  if (a < b) return 0;\n}\n",
                submission_id="101",
                original_verdict="Wrong Answer",
                llm_caller=fake_llm,
                db_path=self.db_path,
            )
        self.assertEqual(report_empty["analysis_status"], "classified")
        self.assertEqual(report_empty["rag_status"], "empty")
        self.assertEqual(report_empty["ollama_status"], "ok")
        self.assertEqual(len(report_empty["labels"]), 1)

        with patch.object(
            owen_rag_pipeline,
            "retrieve_for_labels",
            side_effect=RuntimeError("database is locked"),
        ):
            report_rag_down = owen_rag_pipeline.run_owen_rag_analysis(
                code="int main() {\n  if (a < b) return 0;\n}\n",
                submission_id="102",
                original_verdict="Wrong Answer",
                llm_caller=fake_llm,
                db_path=self.db_path,
            )
        self.assertEqual(report_rag_down["analysis_status"], "classified")
        self.assertEqual(report_rag_down["rag_status"], "unavailable")
        self.assertIn("unavailable", report_rag_down["rag_warning"].lower())
        self.assertEqual(len(report_rag_down["labels"]), 1)

    def test_ollama_down_empty_and_malformed_json_handling(self) -> None:
        # 1. Ollama down
        def failing_llm(_prompt: str) -> tuple[str, str]:
            raise owen_annotator.OwenAPIError("Connection refused")

        report_down = owen_rag_pipeline.run_owen_rag_analysis(
            code="int main() { return 0; }\n",
            submission_id="103",
            original_verdict="Wrong Answer",
            llm_caller=failing_llm,
            db_path=self.db_path,
        )
        self.assertEqual(report_down["analysis_status"], "error")
        self.assertEqual(report_down["ollama_status"], "unavailable")

        # 2. Malformed but recoverable LLM JSON (short evidence, string lines, unknown severity)
        def quirky_llm(_prompt: str) -> tuple[str, str]:
            return (
                json.dumps(
                    {
                        "submission_id": "104",
                        "classification_status": "classified",
                        "labels": [
                            {
                                "label_id": "LOGIC_MISSING_EDGE_CASE",
                                "confidence": 1.4,
                                "severity": "URGENT",
                                "evidence": "x",
                                "suspected_lines": ["1", "bad"],
                                "explanation": "ok",
                            }
                        ],
                        "primary_label": "wrong_answer",
                        "primary_label_evidence": "Line 1 logic",
                        "insufficient_evidence": False,
                        "needs_review": False,
                    }
                ),
                "qwen3.5:4b",
            )

        report_quirky = owen_rag_pipeline.run_owen_rag_analysis(
            code="int main() { return 0; }\n",
            submission_id="104",
            original_verdict="Wrong Answer",
            llm_caller=quirky_llm,
            db_path=self.db_path,
        )
        self.assertEqual(report_quirky["analysis_status"], "classified")
        self.assertEqual(report_quirky["labels"][0]["suspected_lines"], [1])

        # 3. HTTP 404 from Ollama fails fast (1 attempt, not 2+)
        err_404 = urllib.error.HTTPError(
            url="http://127.0.0.1:11434/api/generate",
            code=404,
            msg="Not Found",
            hdrs=None,  # type: ignore[arg-type]
            fp=None,
        )
        with patch("urllib.request.urlopen", side_effect=err_404) as mock_open:
            with self.assertRaises(owen_annotator.OwenAPIError):
                owen_annotator.call_owen_llm("test prompt", max_retries=2)
            self.assertEqual(mock_open.call_count, 1)


if __name__ == "__main__":
    unittest.main()
