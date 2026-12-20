from __future__ import annotations

import shutil
import subprocess
import sys
import unittest
from unittest.mock import patch

from app.api.judge import _execute_code_single, _run_process_with_limits
from app.services.judge_verdict import (
    check_output,
    resolve_termination_verdict,
)


class OutputCheckerTests(unittest.TestCase):
    def test_exact_match_and_mismatch(self) -> None:
        self.assertEqual(check_output("42\n", "42\n", mode="exact").verdict, "accepted")
        self.assertEqual(check_output("43\n", "42\n", mode="exact").verdict, "wrong_answer")

    def test_exact_mode_trailing_space_is_pe_only_when_tokens_match(self) -> None:
        res = check_output("1  2\n", "1 2\n", mode="exact", allow_presentation_error=True)
        self.assertEqual(res.verdict, "presentation_error")
        res_no_pe = check_output("1  2\n", "1 2\n", mode="exact", allow_presentation_error=False)
        self.assertEqual(res_no_pe.verdict, "wrong_answer")

    def test_token_mode_layout_difference(self) -> None:
        res = check_output("1 2\n", "1\n2\n", mode="token", allow_presentation_error=True)
        self.assertEqual(res.verdict, "presentation_error")
        res_disallowed = check_output("1 2\n", "1\n2\n", mode="token", allow_presentation_error=False)
        self.assertEqual(res_disallowed.verdict, "wrong_answer")

    def test_whitespace_normalized_mode(self) -> None:
        res = check_output("1 2   \r\n\r\n", "1 2\n", mode="whitespace_normalized")
        self.assertEqual(res.verdict, "accepted")

    def test_float_tolerance_mode(self) -> None:
        ok = check_output("3.1415926", "3.1415927", mode="float", float_tol=1e-6)
        self.assertEqual(ok.verdict, "accepted")
        bad = check_output("3.14", "3.15", mode="float", float_tol=1e-6)
        self.assertEqual(bad.verdict, "wrong_answer")

    def test_unordered_tokens_mode(self) -> None:
        self.assertEqual(check_output("3 1 2", "1 2 3", mode="unordered_tokens").verdict, "accepted")
        self.assertEqual(check_output("3 1 4", "1 2 3", mode="unordered_tokens").verdict, "wrong_answer")

    def test_case_sensitivity_not_ignored_by_default(self) -> None:
        self.assertEqual(check_output("Yes", "yes", mode="token", case_sensitive=True).verdict, "wrong_answer")
        self.assertEqual(check_output("Yes", "yes", mode="token", case_sensitive=False).verdict, "accepted")

    def test_special_checker_mode(self) -> None:
        def checker(stdin: str, actual: str, expected: str) -> str:
            return "accepted" if actual.strip() in {"YES", "yes"} else "wrong_answer"

        self.assertEqual(
            check_output("YES\n", "yes\n", mode="special_checker", special_checker=checker).verdict,
            "accepted",
        )
        self.assertEqual(
            check_output("NO\n", "yes\n", mode="special_checker", special_checker=checker).verdict,
            "wrong_answer",
        )
        self.assertEqual(
            check_output("YES\n", "yes\n", mode="special_checker", special_checker=None).verdict,
            "wrong_answer",
        )


class PriorityResolverTests(unittest.TestCase):
    def test_compiler_system_error_beats_compile_error(self) -> None:
        v, reason, src = resolve_termination_verdict(compiler_system_error=True, compiler_failed=True)
        self.assertEqual((v, src), ("internal_error", "internal_error"))
        self.assertEqual(reason, "compiler_environment_error")

    def test_compile_error(self) -> None:
        v, reason, src = resolve_termination_verdict(compiler_failed=True)
        self.assertEqual((v, src), ("compile_error", "compiler"))
        self.assertEqual(reason, "compiler_error")

    def test_resource_limits_override_nonzero_exit_code(self) -> None:
        v, _, src = resolve_termination_verdict(timed_out=True, returncode=-9)
        self.assertEqual((v, src), ("time_limit_exceeded", "runtime_monitor"))

        v, _, src = resolve_termination_verdict(memory_exceeded=True, returncode=137)
        self.assertEqual((v, src), ("memory_limit_exceeded", "memory_monitor"))

        v, _, src = resolve_termination_verdict(output_exceeded=True, returncode=-9)
        self.assertEqual((v, src), ("output_limit_exceeded", "output_monitor"))

    def test_runtime_error_on_crash(self) -> None:
        v, reason, src = resolve_termination_verdict(returncode=1, stderr="ZeroDivisionError")
        self.assertEqual((v, src), ("runtime_error", "runtime_monitor"))
        self.assertEqual(reason, "exit_nonzero")

    def test_runner_internal_error_not_runtime_error(self) -> None:
        v, reason, src = resolve_termination_verdict(runner_internal_error=True, returncode=1)
        self.assertEqual((v, src), ("internal_error", "internal_error"))
        self.assertEqual(reason, "runner_internal_error")


class LiveMonitorsAndCompilerTests(unittest.TestCase):
    def test_missing_compiler_returns_internal_error(self) -> None:
        with patch("app.api.judge.shutil.which", return_value=None):
            res = _execute_code_single("cpp", "int main(){ int x = 42; return x - 42; }", "", "")
        self.assertEqual(res["verdict"], "Internal Error")
        self.assertEqual(res["judge_status"], "internal_error")
        self.assertEqual(res["runner_status"], "error")

    def test_compiler_timeout_returns_internal_error(self) -> None:
        with patch("app.api.judge.shutil.which", return_value="g++"), patch(
            "app.api.judge.subprocess.run",
            side_effect=subprocess.TimeoutExpired(cmd="g++", timeout=15),
        ):
            res = _execute_code_single("cpp", "int main(){ int x = 1; return x-1; }", "", "")
        self.assertEqual(res["verdict"], "Internal Error")
        self.assertEqual(res["termination_reason"], "compiler_timeout")

    def test_output_limit_exceeded_live_kill(self) -> None:
        res = _run_process_with_limits(
            [sys.executable, "-c", "import sys\nfor _ in range(10000):\n sys.stdout.write('A'*100)\n sys.stdout.flush()"],
            "",
            time_limit_ms=3000,
            memory_limit_kb=131072,
            max_output_bytes=8192,
        )
        self.assertEqual(res["canonical_status"], "output_limit_exceeded")
        self.assertEqual(res["verdict_source"], "output_monitor")
        self.assertGreater(res["output_size_bytes"], 8192)

    def test_time_limit_exceeded_live_kill(self) -> None:
        res = _run_process_with_limits(
            [sys.executable, "-c", "import time\ntime.sleep(5)"],
            "",
            time_limit_ms=250,
            memory_limit_kb=131072,
        )
        self.assertEqual(res["canonical_status"], "time_limit_exceeded")
        self.assertEqual(res["termination_reason"], "timeout")

    def test_runtime_error_crash(self) -> None:
        res = _run_process_with_limits(
            [sys.executable, "-c", "raise RuntimeError('boom')"],
            "",
            time_limit_ms=2000,
            memory_limit_kb=131072,
        )
        self.assertEqual(res["canonical_status"], "runtime_error")
        self.assertEqual(res["termination_reason"], "exit_nonzero")
        self.assertNotEqual(res["returncode"], 0)

    def test_accepted_single_run_preserves_exit_code_zero(self) -> None:
        res = _execute_code_single(
            "python",
            "x = input().strip()\nprint(x)",
            "hello\n",
            "hello\n",
            time_limit_ms=2000,
            memory_limit_kb=131072,
        )
        self.assertEqual(res["verdict"], "Accepted")
        self.assertEqual(res["exit_code"], 0)
        self.assertEqual(res["verdict_source"], "judge")
        self.assertEqual(res["judge_status"], "completed")

    @unittest.skipUnless(shutil.which("g++"), "g++ not installed")
    def test_cpp_compile_error_uses_real_compiler(self) -> None:
        res = _execute_code_single(
            "cpp",
            "#include <iostream>\nint main() { std::cout << missing_var << std::endl; return 0; }",
            "",
            "",
            time_limit_ms=2000,
            memory_limit_kb=131072,
        )
        self.assertEqual(res["verdict"], "Compilation Error")
        self.assertEqual(res["verdict_source"], "compiler")
        self.assertEqual(res["runner_status"], "skipped")
        self.assertGreater(len(res["stderr"]), 0)


if __name__ == "__main__":
    unittest.main()
