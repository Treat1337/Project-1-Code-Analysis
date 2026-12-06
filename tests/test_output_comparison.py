from __future__ import annotations

import unittest
from unittest.mock import patch

from app.api.judge import _compare_output, _execute_batch_local, _execute_cpp_via_docker
from runner.runner import _compare_output as _runner_compare_output


class OutputComparisonTests(unittest.TestCase):
    def test_same_tokens_on_different_lines_are_presentation_error(self) -> None:
        expected = "YES\nNO\nNO\n"
        actual = "YES NO NO\n"

        self.assertEqual(_compare_output(actual, expected), "Presentation Error")
        self.assertEqual(_runner_compare_output(actual, expected), "PRESENTATION_ERROR")

    def test_different_tokens_are_wrong_answer(self) -> None:
        actual = "YES\nMAYBE\nNO\n"
        expected = "YES\nNO\nNO\n"

        self.assertEqual(_compare_output(actual, expected), "Wrong Answer")
        self.assertEqual(_runner_compare_output(actual, expected), "WRONG_ANSWER")

    def test_line_layout_match_allows_crlf_and_trailing_whitespace(self) -> None:
        actual = " YES  \r\n NO\r\n"
        expected = "YES\nNO\n"

        self.assertEqual(_compare_output(actual, expected), "Accepted")
        self.assertEqual(_runner_compare_output(actual, expected), "ACCEPTED")

    def test_local_batch_reports_presentation_error(self) -> None:
        code = "print('YES NO NO')"
        test_cases = [{"name": "format", "stdin": "", "expected_stdout": "YES\nNO\nNO\n"}]

        with patch("app.api.judge._is_unmodified_boilerplate", return_value=(False, "")):
            result = _execute_batch_local("python", code, test_cases)

        self.assertEqual(result["verdict"], "Presentation Error")
        self.assertEqual(result["passed_count"], 0)
        self.assertEqual(result["tests"][0]["status"], "Presentation Error")

    def test_docker_batch_preserves_presentation_error_verdict(self) -> None:
        test_cases = [{"name": "format", "stdin": "", "expected_stdout": "YES\nNO\nNO\n"}]
        docker_response = {
            "verdict": "PRESENTATION_ERROR",
            "tests": [{
                "status": "PRESENTATION_ERROR",
                "stdout": "YES NO NO\n",
                "expected_stdout": "YES\nNO\nNO\n",
            }],
            "duration_ms": 10,
        }

        with patch("app.api.judge.analyze_cpp", return_value=docker_response):
            result = _execute_cpp_via_docker("unused", test_cases)

        self.assertEqual(result["verdict"], "Presentation Error")
        self.assertEqual(result["tests"][0]["status"], "Presentation Error")
        self.assertEqual(result["passed_count"], 0)
