from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path
from typing import Any

from testcase_generator.config import TESTCASE_DIR


def atomic_write_json(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(value, handle, ensure_ascii=False, indent=2)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temp_name, path)
    except Exception:
        try:
            os.unlink(temp_name)
        except FileNotFoundError:
            pass
        raise


def write_problem_files(
    problem_id: str,
    manifest: dict[str, Any],
    testcases: list[dict[str, str]],
    *,
    testcase_dir: Path = TESTCASE_DIR,
) -> Path:
    problem_dir = testcase_dir / problem_id
    problem_dir.mkdir(parents=True, exist_ok=True)
    for old_input in problem_dir.glob("test_*.in"):
        old_input.unlink()
    for old_output in problem_dir.glob("test_*.out"):
        old_output.unlink()

    for index, testcase in enumerate(testcases, start=1):
        stem = str(testcase.get("id") or f"test_{index:03d}")
        (problem_dir / f"{stem}.in").write_text(testcase["stdin"], encoding="utf-8")
        (problem_dir / f"{stem}.out").write_text(testcase["stdout"], encoding="utf-8")
    atomic_write_json(problem_dir / "manifest.json", manifest)
    return problem_dir
