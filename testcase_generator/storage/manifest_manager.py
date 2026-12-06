from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from testcase_generator.config import GENERATOR_VERSION, TESTCASE_DIR


def load_manifest(problem_id: str, *, testcase_dir: Path = TESTCASE_DIR) -> dict[str, Any] | None:
    path = testcase_dir / problem_id / "manifest.json"
    if not path.is_file():
        return None
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
        return value if isinstance(value, dict) else None
    except (json.JSONDecodeError, OSError):
        return None


def base_manifest(
    problem_id: str,
    *,
    status: str,
    random_seed: int,
    reason: str = "",
    reference_submission: str = "",
) -> dict[str, Any]:
    manifest: dict[str, Any] = {
        "problem_id": problem_id,
        "status": status,
        "total_testcases": 0,
        "verified_testcases": 0,
        "failed_testcases": 0,
        "generator_version": GENERATOR_VERSION,
        "reference_submission": reference_submission,
        "random_seed": random_seed,
        "testcases": [],
    }
    if reason:
        manifest["reason"] = reason
    return manifest
