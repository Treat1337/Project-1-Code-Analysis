"""
app/services/testcase_loader.py — Shared test case resolution and loading service.

Priority order:
  1. Dataset/TestCase/{problem_id}/  (test_001.in / test_001.out, ...)
  2. Dataset/Project_CodeNet/derived/input_output/data/{problem_id}/ (fallback)

Only pairs with both input and output files are considered valid.
If Dataset/TestCase/{problem_id} exists without any valid .in/.out pair,
resolution falls back to the legacy CodeNet derived source.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

from app import config as app_config

_PROBLEM_ID_RE = re.compile(r"p\d{5}")
_TRAILING_NUMBER_RE = re.compile(r"(\d+)$")

MAX_DISPLAY_TEST_CASES = 3


@dataclass(frozen=True)
class TestCaseResolution:
    """Resolved test cases and the source they were loaded from."""

    source: str | None  # "testcase" | "codenet_derived" | None
    cases: list[dict[str, str]]


def valid_problem_id(problem_id: str) -> bool:
    return bool(_PROBLEM_ID_RE.fullmatch(problem_id))


def _numeric_sort_key(path: Path) -> tuple[int, int, str]:
    match = _TRAILING_NUMBER_RE.search(path.stem)
    if match:
        return (0, int(match.group(1)), path.stem)
    return (1, 0, path.stem)


def load_from_testcase_dir(
    problem_id: str,
    testcase_dir: Path | None = None,
) -> list[dict[str, str]]:
    """
    Load valid (.in, .out) test case pairs from Dataset/TestCase/{problem_id}/.
    Automatically detects the actual number of valid pairs and sorts numerically.
    """
    if not valid_problem_id(problem_id):
        return []

    base_dir = testcase_dir if testcase_dir is not None else app_config.TEST_CASE_DIR
    folder = base_dir / problem_id
    if not folder.is_dir():
        return []

    pairs: list[tuple[Path, Path]] = []
    for in_file in folder.glob("*.in"):
        if not in_file.is_file():
            continue
        out_file = in_file.with_suffix(".out")
        if out_file.is_file():
            pairs.append((in_file, out_file))

    if not pairs:
        return []

    pairs.sort(key=lambda pair: _numeric_sort_key(pair[0]))

    cases: list[dict[str, str]] = []
    for idx, (in_file, out_file) in enumerate(pairs, start=1):
        cases.append({
            "name": f"Case {idx}",
            "stdin": in_file.read_text(encoding="utf-8", errors="replace"),
            "expected_stdout": out_file.read_text(encoding="utf-8", errors="replace"),
        })
    return cases


def load_from_codenet_derived(
    problem_id: str,
    io_data_dir: Path | None = None,
) -> list[dict[str, str]]:
    """
    Load input/output test case pairs from legacy CodeNet derived directory:
      derived/input_output/data/{problem_id}/
    Preserves the existing search, mapping, and reading logic.
    """
    if not valid_problem_id(problem_id):
        return []

    base_dir = io_data_dir if io_data_dir is not None else app_config.TEST_IO_DATA
    folder = base_dir / problem_id
    if not folder.is_dir():
        return []

    cases: list[dict[str, str]] = []

    # 1. Base input.txt & output.txt
    in_base = folder / "input.txt"
    out_base = folder / "output.txt"
    if in_base.is_file() and out_base.is_file():
        cases.append({
            "name": "Case 1",
            "stdin": in_base.read_text(encoding="utf-8", errors="replace"),
            "expected_stdout": out_base.read_text(encoding="utf-8", errors="replace"),
        })

    # 2. Numbered pairs (input_1.txt, input_2.txt, ...)
    numbered_inputs = sorted(folder.glob("input*.txt"))
    for in_file in numbered_inputs:
        if in_file.name == "input.txt":
            continue
        suffix = in_file.stem.removeprefix("input").lstrip("_")
        out_file = folder / f"output_{suffix}.txt"
        if not out_file.is_file():
            out_file = folder / f"output{suffix}.txt"
        if out_file.is_file():
            cases.append({
                "name": f"Case {len(cases) + 1}",
                "stdin": in_file.read_text(encoding="utf-8", errors="replace"),
                "expected_stdout": out_file.read_text(encoding="utf-8", errors="replace"),
            })

    # 3. Fallback for .in / .out pairs
    if not cases:
        for in_file in sorted(folder.glob("*.in")):
            out_file = in_file.with_suffix(".out")
            if out_file.is_file():
                cases.append({
                    "name": f"Case {len(cases) + 1}",
                    "stdin": in_file.read_text(encoding="utf-8", errors="replace"),
                    "expected_stdout": out_file.read_text(encoding="utf-8", errors="replace"),
                })

    return cases


def resolve_test_cases(
    problem_id: str,
    *,
    testcase_dir: Path | None = None,
    io_data_dir: Path | None = None,
) -> TestCaseResolution:
    """
    Resolve test cases for a problem using the priority order:
      1. Dataset/TestCase/{problem_id}
      2. Dataset/Project_CodeNet/derived/input_output/data/{problem_id}
    """
    if not valid_problem_id(problem_id):
        return TestCaseResolution(source=None, cases=[])

    primary_cases = load_from_testcase_dir(problem_id, testcase_dir=testcase_dir)
    if primary_cases:
        return TestCaseResolution(source="testcase", cases=primary_cases)

    fallback_cases = load_from_codenet_derived(problem_id, io_data_dir=io_data_dir)
    if fallback_cases:
        return TestCaseResolution(source="codenet_derived", cases=fallback_cases)

    return TestCaseResolution(source=None, cases=[])


def get_display_test_cases(
    resolution: TestCaseResolution,
    max_display: int = MAX_DISPLAY_TEST_CASES,
) -> list[dict[str, str]]:
    """
    Return test cases for frontend display.
    When the source is Dataset/TestCase, cap at max_display (3) without creating fake cases.
    """
    if resolution.source == "testcase":
        return resolution.cases[:max_display]
    return resolution.cases
