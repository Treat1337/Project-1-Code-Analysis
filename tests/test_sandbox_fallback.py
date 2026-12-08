from __future__ import annotations

import unittest
from unittest.mock import MagicMock, patch

from fastapi import HTTPException

from app.api import judge
from app.schemas.schemas import ApiRunRequest
from app.services.testcase_loader import TestCaseResolution


class SandboxFallbackPolicyTests(unittest.TestCase):
    def test_single_run_blocks_local_fallback_when_disabled(self) -> None:
        req = ApiRunRequest(
            problem_id="p00001",
            language="cpp",
            code="#include <iostream>\nint main() { std::cout << 1; return 0; }\n",
            custom_input="1",
            expected_output="1",
            run_all=False,
        )
        with (
            patch.object(judge, "ALLOW_LOCAL_EXECUTION_FALLBACK", False),
            patch.object(judge, "_execute_cpp_via_docker", return_value=None),
            patch.object(judge, "_execute_code_single") as mock_local,
        ):
            with self.assertRaises(HTTPException) as ctx:
                judge.api_run(req)
            self.assertEqual(ctx.exception.status_code, 503)
            self.assertIn("fallback is disabled", ctx.exception.detail)
            mock_local.assert_not_called()

    def test_run_all_blocks_local_fallback_when_disabled(self) -> None:
        req = ApiRunRequest(
            problem_id="p00001",
            language="cpp",
            code="#include <iostream>\nint main() { std::cout << 1; return 0; }\n",
            run_all=True,
        )
        fake_resolution = TestCaseResolution(
            cases=[{"name": "Case 1", "stdin": "1", "expected_stdout": "1"}],
            source="unit_test",
        )
        with (
            patch.object(judge, "ALLOW_LOCAL_EXECUTION_FALLBACK", False),
            patch.object(judge, "resolve_test_cases", return_value=fake_resolution),
            patch.object(judge, "_execute_cpp_via_docker", return_value=None),
            patch.object(judge, "_execute_batch_local") as mock_batch_local,
        ):
            with self.assertRaises(HTTPException) as ctx:
                judge.api_run(req)
            self.assertEqual(ctx.exception.status_code, 503)
            self.assertIn("fallback is disabled", ctx.exception.detail)
            mock_batch_local.assert_not_called()

    def test_single_run_allows_local_fallback_when_enabled(self) -> None:
        req = ApiRunRequest(
            problem_id="p00001",
            language="cpp",
            code="#include <iostream>\nint main() { std::cout << 1; return 0; }\n",
            custom_input="1",
            expected_output="1",
            run_all=False,
        )
        expected = {"verdict": "Accepted", "actual_output": "1", "expected_output": "1", "stderr": "", "duration_ms": 1}
        with (
            patch.object(judge, "ALLOW_LOCAL_EXECUTION_FALLBACK", True),
            patch.object(judge, "_execute_cpp_via_docker", return_value=None),
            patch.object(judge, "_execute_code_single", return_value=expected) as mock_local,
        ):
            res = judge.api_run(req)
            self.assertEqual(res["verdict"], "Accepted")
            mock_local.assert_called_once()


if __name__ == "__main__":
    unittest.main()
