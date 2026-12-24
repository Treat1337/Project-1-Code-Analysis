"""
tests/test_testcase_loader.py — Unit and integration tests for priority-based
test case loading, UI display capping, and Submit/Run execution behavior.
"""
from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from fastapi import HTTPException

from app.api.judge import api_run
from app.api.problems import api_problem_detail, api_problem_list
from app.schemas.schemas import ApiRunRequest
from app.services.testcase_loader import (
    get_display_test_cases,
    resolve_test_cases,
)


def _write_pair(folder: Path, stem: str, stdin: str, stdout: str) -> None:
    (folder / f"{stem}.in").write_text(stdin, encoding="utf-8")
    (folder / f"{stem}.out").write_text(stdout, encoding="utf-8")


def _write_legacy_pair(folder: Path, stdin: str, stdout: str) -> None:
    (folder / "input.txt").write_text(stdin, encoding="utf-8")
    (folder / "output.txt").write_text(stdout, encoding="utf-8")


class TestCaseLoaderUnitTests(unittest.TestCase):
    def test_priority_new_source_over_legacy_and_no_merging(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            tc_dir = root / "TestCase"
            io_dir = root / "derived_io"
            (tc_dir / "p00001").mkdir(parents=True)
            (io_dir / "p00001").mkdir(parents=True)

            _write_pair(tc_dir / "p00001", "test_001", "1\n", "1\n")
            _write_pair(tc_dir / "p00001", "test_002", "2\n", "2\n")
            _write_legacy_pair(io_dir / "p00001", "999\n", "999\n")

            res = resolve_test_cases("p00001", testcase_dir=tc_dir, io_data_dir=io_dir)
            self.assertEqual(res.source, "testcase")
            self.assertEqual(len(res.cases), 2)
            self.assertEqual([c["stdin"] for c in res.cases], ["1\n", "2\n"])

    def test_fallback_when_new_dir_missing(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            tc_dir = root / "TestCase"
            io_dir = root / "derived_io"
            tc_dir.mkdir(parents=True)
            (io_dir / "p00001").mkdir(parents=True)
            _write_legacy_pair(io_dir / "p00001", "old_in\n", "old_out\n")

            res = resolve_test_cases("p00001", testcase_dir=tc_dir, io_data_dir=io_dir)
            self.assertEqual(res.source, "codenet_derived")
            self.assertEqual(len(res.cases), 1)
            self.assertEqual(res.cases[0]["stdin"], "old_in\n")

    def test_fallback_when_new_dir_exists_but_no_valid_pairs(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            tc_dir = root / "TestCase"
            io_dir = root / "derived_io"
            new_p = tc_dir / "p00001"
            new_p.mkdir(parents=True)
            (new_p / "manifest.json").write_text("{}", encoding="utf-8")
            (new_p / "test_001.in").write_text("1\n", encoding="utf-8")
            (new_p / "test_002.out").write_text("2\n", encoding="utf-8")

            (io_dir / "p00001").mkdir(parents=True)
            _write_legacy_pair(io_dir / "p00001", "legacy\n", "legacy_out\n")

            res = resolve_test_cases("p00001", testcase_dir=tc_dir, io_data_dir=io_dir)
            self.assertEqual(res.source, "codenet_derived")
            self.assertEqual(len(res.cases), 1)
            self.assertEqual(res.cases[0]["stdin"], "legacy\n")

    def test_skips_unpaired_files_and_sorts_non_contiguous_numerically(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            tc_dir = root / "TestCase"
            io_dir = root / "derived_io"
            new_p = tc_dir / "p00001"
            new_p.mkdir(parents=True)

            _write_pair(new_p, "test_10", "10\n", "10\n")
            _write_pair(new_p, "test_2", "2\n", "2\n")
            _write_pair(new_p, "test_005", "5\n", "5\n")
            (new_p / "test_001.in").write_text("1\n", encoding="utf-8")   # missing .out
            (new_p / "test_003.out").write_text("3\n", encoding="utf-8")  # missing .in

            res = resolve_test_cases("p00001", testcase_dir=tc_dir, io_data_dir=io_dir)
            self.assertEqual(res.source, "testcase")
            self.assertEqual(len(res.cases), 3)
            self.assertEqual([c["stdin"] for c in res.cases], ["2\n", "5\n", "10\n"])
            self.assertEqual([c["name"] for c in res.cases], ["Case 1", "Case 2", "Case 3"])

    def test_display_capping_for_various_counts(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            tc_dir = root / "TestCase"
            io_dir = root / "derived_io"

            for pid, count in [("p00001", 10), ("p00002", 5), ("p00003", 2), ("p00004", 1)]:
                pdir = tc_dir / pid
                pdir.mkdir(parents=True)
                for i in range(1, count + 1):
                    _write_pair(pdir, f"test_{i:03d}", f"{i}\n", f"{i}\n")

                res = resolve_test_cases(pid, testcase_dir=tc_dir, io_data_dir=io_dir)
                display = get_display_test_cases(res)
                self.assertEqual(len(res.cases), count)
                self.assertEqual(len(display), min(count, 3))
                self.assertEqual([c["stdin"] for c in display], [f"{i}\n" for i in range(1, min(count, 3) + 1)])

    def test_real_dataset_p00001_smoke(self) -> None:
        res = resolve_test_cases("p00001")
        if res.source is not None:
            self.assertEqual(res.source, "testcase")
            self.assertGreaterEqual(len(res.cases), 1)
            display = get_display_test_cases(res)
            self.assertLessEqual(len(display), 3)


class TestCaseApiAndExecutionIntegrationTests(unittest.TestCase):
    def test_problem_detail_api_caps_at_3_and_handles_missing_cases(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            desc_dir = root / "problem_descriptions"
            tc_dir = root / "TestCase"
            io_dir = root / "derived_io"
            desc_dir.mkdir(parents=True)
            (tc_dir / "p00001").mkdir(parents=True)
            (tc_dir / "p00002").mkdir(parents=True)

            (desc_dir / "p00001.html").write_text("<h1>Prob 1</h1>", encoding="utf-8")
            (desc_dir / "p00002.html").write_text("<h1>Prob 2</h1>", encoding="utf-8")
            (desc_dir / "p00003.html").write_text("<h1>Prob 3</h1>", encoding="utf-8")

            for i in range(1, 8):
                _write_pair(tc_dir / "p00001", f"test_{i:03d}", f"{i}\n", f"{i * 2}\n")
            for i in range(1, 3):
                _write_pair(tc_dir / "p00002", f"test_{i:03d}", f"{i}\n", f"{i * 2}\n")

            with (
                patch("app.api.problems.PROBLEM_DESCRIPTIONS", desc_dir),
                patch("app.api.problems.TEST_CASE_DIR", tc_dir),
                patch("app.api.problems.TEST_IO_DATA", io_dir),
            ):
                api_problem_list.cache_clear()
                listed = api_problem_list()
                self.assertEqual({p["problem_id"] for p in listed["problems"]}, {"p00001", "p00002"})

                detail1 = api_problem_detail("p00001")
                self.assertEqual(detail1["test_case_source"], "testcase")
                self.assertEqual(detail1["total_test_cases"], 7)
                self.assertEqual(len(detail1["test_cases"]), 3)

                detail2 = api_problem_detail("p00002")
                self.assertEqual(detail2["total_test_cases"], 2)
                self.assertEqual(len(detail2["test_cases"]), 2)

                detail3 = api_problem_detail("p00003")
                self.assertIsNone(detail3["test_case_source"])
                self.assertEqual(detail3["total_test_cases"], 0)
                self.assertEqual(detail3["test_cases"], [])
                self.assertIn("test_case_error", detail3)

    def test_submit_runs_all_cases_and_run_stays_single(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            tc_dir = root / "TestCase"
            io_dir = root / "derived_io"
            (tc_dir / "p00001").mkdir(parents=True)
            for i in range(1, 11):
                _write_pair(tc_dir / "p00001", f"test_{i:03d}", f"{i}\n", f"{i * 2}\n")

            # Code passes cases 1..7, fails on case 8 (hidden from UI)
            partial_py = (
                "import sys\n"
                "x = int(sys.stdin.read().strip())\n"
                "print(x * 2 if x != 8 else -1)\n"
            )
            full_py = (
                "import sys\n"
                "x = int(sys.stdin.read().strip())\n"
                "print(x * 2)\n"
            )

            with (
                patch("app.config.TEST_CASE_DIR", tc_dir),
                patch("app.config.TEST_IO_DATA", io_dir),
            ):
                # Submit with partial_py -> must catch failure on case 8
                res_fail = api_run(ApiRunRequest(
                    problem_id="p00001",
                    language="python",
                    code=partial_py,
                    run_all=True,
                ))
                self.assertEqual(res_fail["verdict"], "Wrong Answer")
                self.assertEqual(res_fail["total_count"], 10)
                self.assertEqual(res_fail["passed_count"], 9)
                self.assertEqual(res_fail["test_case_source"], "testcase")

                # Submit with full_py -> Accepted across all 10
                res_ok = api_run(ApiRunRequest(
                    problem_id="p00001",
                    language="python",
                    code=full_py,
                    run_all=True,
                ))
                self.assertEqual(res_ok["verdict"], "Accepted")
                self.assertEqual(res_ok["total_count"], 10)
                self.assertEqual(res_ok["passed_count"], 10)

                # Run button (run_all=False) -> single execution only, no tests list
                res_single = api_run(ApiRunRequest(
                    problem_id="p00001",
                    language="python",
                    code=partial_py,
                    custom_input="3\n",
                    expected_output="6\n",
                    run_all=False,
                ))
                self.assertEqual(res_single["verdict"], "Accepted")
                self.assertNotIn("tests", res_single)

                # Missing problem ID in both sources -> HTTP 404
                with self.assertRaises(HTTPException) as ctx:
                    api_run(ApiRunRequest(
                        problem_id="p99999",
                        language="python",
                        code=full_py,
                        run_all=True,
                    ))
                self.assertEqual(ctx.exception.status_code, 404)


if __name__ == "__main__":
    unittest.main()
