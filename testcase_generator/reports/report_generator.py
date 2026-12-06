from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from testcase_generator.storage.testcase_writer import atomic_write_json


def empty_report() -> dict[str, Any]:
    return {
        "total_problems": 0,
        "completed_problems": 0,
        "partial_problems": 0,
        "failed_problems": 0,
        "no_valid_reference": 0,
        "insufficient_specification": 0,
        "total_testcases_generated": 0,
        "total_testcases_verified": 0,
        "total_testcases_rejected": 0,
        "problems": {},
        "pilot_evaluation": {
            "wrong_submissions_tested": 0,
            "wrong_submissions_detected": 0,
            "wrong_submissions_not_detected": 0,
            "invalid_testcases": 0,
        },
    }


def apply_manifest(report: dict[str, Any], manifest: dict[str, Any]) -> None:
    problem_id = manifest["problem_id"]
    status = manifest["status"]
    report["problems"][problem_id] = {
        "status": status,
        "generated": manifest.get("total_testcases", 0),
        "verified": manifest.get("verified_testcases", 0),
        "failed": manifest.get("failed_testcases", 0),
        "reason": manifest.get("reason", ""),
    }
    rebuild_summary(report)


def rebuild_summary(report: dict[str, Any]) -> None:
    problems = report.setdefault("problems", {})
    report["total_problems"] = len(problems)
    report["completed_problems"] = sum(1 for item in problems.values() if item["status"] == "COMPLETED")
    report["partial_problems"] = sum(1 for item in problems.values() if item["status"] == "PARTIAL")
    report["failed_problems"] = sum(
        1 for item in problems.values()
        if item["status"] not in {"COMPLETED", "PARTIAL"}
    )
    report["no_valid_reference"] = sum(
        1 for item in problems.values()
        if item["status"] == "NO_VALID_REFERENCE"
    )
    report["insufficient_specification"] = sum(
        1 for item in problems.values()
        if item["status"] == "INSUFFICIENT_SPECIFICATION"
    )
    report["total_testcases_generated"] = sum(int(item.get("generated", 0)) for item in problems.values())
    report["total_testcases_verified"] = sum(int(item.get("verified", 0)) for item in problems.values())
    report["total_testcases_rejected"] = sum(int(item.get("failed", 0)) for item in problems.values())


def write_report(report: dict[str, Any], path) -> None:
    atomic_write_json(path, report)


def update_failed_problems(path: Path, manifest: dict[str, Any]) -> None:
    if path.is_file():
        existing = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(existing, dict) or not isinstance(existing.get("problems"), dict):
            raise ValueError(f"Invalid failed-problems file: {path}")
        problems = existing["problems"]
    else:
        problems = {}

    problem_id = manifest["problem_id"]
    if manifest["status"] == "COMPLETED":
        problems.pop(problem_id, None)
    else:
        problems[problem_id] = {
            "status": manifest["status"],
            "reason": manifest.get("reason", ""),
        }

    atomic_write_json(path, {"problems": dict(sorted(problems.items()))})
