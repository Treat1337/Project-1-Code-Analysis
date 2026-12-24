from __future__ import annotations

import unittest
from unittest.mock import patch

from app.api import ai as ai_api
from app.schemas.schemas import ClassifyRequest
from app.services.owen_annotator import normalize_primary_label, validate_owen_output


class TwoStageLabelingTests(unittest.TestCase):
    def test_primary_label_normalization_maps_taxonomy_groups_and_requires_acceptance(self) -> None:
        cases = {
            "  WRONG_ANSWER ": ("Wrong Answer", "wrong_answer"),
            "LOGIC_WRONG_CONDITION_OR_BRANCH": ("Wrong Answer", "wrong_answer"),
            "IO_INPUT_ERROR": ("Wrong Answer", "wrong_answer"),
            "TYPE_MISMATCH_OR_OVERFLOW": ("Wrong Answer", "wrong_answer"),
            "DESIGN_STRUCTURE_ISSUE": ("Wrong Answer", "wrong_answer"),
            "SYNTAX_MISSING_SEMICOLON": ("Compilation Error", "compile_error"),
            "COMPILE_LINK_OR_TYPE_ERROR": ("Compilation Error", "compile_error"),
            "RUNTIME_ARITHMETIC_OR_EXCEPTION": ("Runtime Error", "runtime_error"),
            "MEMORY_INVALID_ACCESS_OR_BOUNDS": ("Runtime Error", "runtime_error"),
            "MEMORY_LIMIT_EXCEEDED": ("Memory Limit Exceeded", "memory_limit_exceeded"),
            "PERF_INEFFICIENT_LOGIC": ("Time Limit Exceeded", "time_limit_exceeded"),
            "OUTPUT_LIMIT_EXCEEDED": ("Output Limit Exceeded", "output_limit_exceeded"),
            "QUALITY_NO_ERROR": ("Accepted", "accepted"),
        }
        for label, (verdict, expected) in cases.items():
            with self.subTest(label=label):
                self.assertEqual(
                    normalize_primary_label(label, original_verdict=verdict),
                    expected,
                )
        self.assertEqual(normalize_primary_label("QUALITY_NO_ERROR", original_verdict="Wrong Answer"), "")
        self.assertEqual(normalize_primary_label("UNKNOWN_OR_INSUFFICIENT_INFO"), "")
        self.assertEqual(
            normalize_primary_label(
                "IO_OUTPUT_ERROR",
                original_verdict="Wrong Answer",
                stdout="YES NO",
                expected_stdout="YES\nNO\n",
            ),
            "presentation_error",
        )

    def test_model_stage_returns_each_individual_prediction(self) -> None:
        called: list[str] = []

        def fake_predict(request: ClassifyRequest, model_name: str) -> dict[str, object]:
            called.append(model_name)
            return {
                "available": True,
                "label": "wrong_answer",
                "confidence": 0.8,
                "supported_labels": ["accepted", "wrong_answer"],
                "model_version": f"{model_name}-test",
            }

        with patch.object(ai_api, "_predict_single_model", fake_predict):
            result = ai_api.predict_models(ClassifyRequest(
                code="int main() { return 0; }",
                stage="models",
            ))

        self.assertEqual(called, ["astnn", "codebert", "codeclassifier"])
        self.assertEqual(set(result["model_predictions"]), set(called))
        self.assertEqual(result["model_predictions"]["astnn"]["label"], "wrong_answer")
        self.assertEqual(result["model_version"]["codebert"], "codebert-test")

    def test_model_stage_can_isolate_one_model(self) -> None:
        called: list[str] = []

        def fake_predict(request: ClassifyRequest, model_name: str) -> dict[str, object]:
            called.append(model_name)
            return {"available": False, "reason": "timeout"}

        with patch.object(ai_api, "_predict_single_model", fake_predict):
            result = ai_api.predict_models(ClassifyRequest(
                code="int main() { return 0; }",
                stage="models",
                model_name="astnn",
            ))

        self.assertEqual(called, ["astnn"])
        self.assertEqual(set(result["model_predictions"]), {"astnn"})
        self.assertFalse(result["astnn"]["available"])

    def test_owen_primary_label_is_validated_separately_from_taxonomy(self) -> None:
        with patch(
            "app.services.owen_annotator.get_valid_label_ids",
            return_value={"QUALITY_NO_ERROR"},
        ):
            valid, warnings = validate_owen_output(
                {
                    "submission_id": "submission-1",
                    "classification_status": "classified",
                    "labels": [
                        {
                            "label_id": "QUALITY_NO_ERROR",
                            "confidence": 0.9,
                            "evidence": "The code compiles and returns.",
                            "explanation": "No taxonomy issue was found.",
                        },
                    ],
                    "primary_label": "runtime_error",
                    "primary_label_evidence": "The run report confirms a runtime exception.",
                },
                submission_id="submission-1",
                problem_id="",
                source_code="int main() { return 0; }",
            )

        self.assertEqual(valid.primary_label, "runtime_error")
        self.assertTrue(valid.primary_label_evidence)
        self.assertFalse(warnings)

    def test_owen_rejects_noncanonical_primary_label(self) -> None:
        with patch(
            "app.services.owen_annotator.get_valid_label_ids",
            return_value={"QUALITY_NO_ERROR"},
        ):
            validated, warnings = validate_owen_output(
                {
                    "submission_id": "submission-2",
                    "classification_status": "classified",
                    "labels": [
                        {
                            "label_id": "QUALITY_NO_ERROR",
                            "confidence": 0.9,
                            "evidence": "The code compiles and returns.",
                            "explanation": "No taxonomy issue was found.",
                        },
                    ],
                    "primary_label": "accepted_with_warnings",
                    "primary_label_evidence": "Unsupported label.",
                },
                submission_id="submission-2",
                problem_id="",
                source_code="int main() { return 0; }",
            )

        self.assertEqual(validated.primary_label, "unknown")
        self.assertTrue(any("unknown primary_label" in warning for warning in warnings))

    def test_detailed_syntax_labels_normalize_to_approved_syntax_error(self) -> None:
        detailed_syntax_ids = (
            "SYNTAX_MISSING_SEMICOLON",
            "SYNTAX_MISSING_BRACE",
            "SYNTAX_MISSING_PARENTHESES",
            "SYNTAX_INVALID_SYNTAX",
            "SYNTAX_INVALID_DECLARATION",
        )
        with patch(
            "app.services.owen_annotator.get_valid_label_ids",
            return_value={"SYNTAX_ERROR"},
        ):
            for detailed_id in detailed_syntax_ids:
                with self.subTest(label_id=detailed_id):
                    validated, warnings = validate_owen_output(
                        {
                            "submission_id": "syntax-submission",
                            "classification_status": "classified",
                            "labels": [{
                                "label_id": detailed_id,
                                "confidence": 0.9,
                                "evidence": "Compiler reported a syntax error.",
                                "suspected_lines": [1],
                                "explanation": "Fix the indicated syntax.",
                            }],
                        },
                        submission_id="syntax-submission",
                        problem_id="",
                        source_code="int main() { return 0; }",
                    )
                    self.assertEqual(validated.labels[0].label_id, "SYNTAX_ERROR")
                    self.assertFalse(warnings)
