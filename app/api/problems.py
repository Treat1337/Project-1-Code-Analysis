"""
app/api/problems.py — API endpoints for problem listing and details.

Extracted from server.py. Preserves:
  GET /api/problems
  GET /api/problem/{problem_id}

No business logic here — delegates to app.services.dataset_loader.
"""
from __future__ import annotations

import html as html_stdlib
import re
from functools import lru_cache
from typing import Any

from fastapi import APIRouter, HTTPException

from app.config import (
    CODE_NET_METADATA,
    CODE_NET_SOURCE,
    PROBLEM_DESCRIPTIONS,
    TEST_CASE_DIR,
    TEST_IO_DATA,
)
from app.services.dataset_loader import (
    load_accepted_solution,
    sanitize_problem_html,
    extract_title,
    valid_problem_id,
)
from app.services.problem_constraints import resolve_problem_limits
from app.services.testcase_loader import (
    get_display_test_cases,
    resolve_test_cases,
)

router = APIRouter()


@router.get("/api/problems")
@lru_cache(maxsize=1)
def api_problem_list() -> dict[str, object]:
    """List all problems that have both a description and test I/O data."""
    if not PROBLEM_DESCRIPTIONS.is_dir() or not (TEST_IO_DATA.is_dir() or TEST_CASE_DIR.is_dir()):
        return {"problems": []}

    available_io_ids: set[str] = set()
    for source_dir in (TEST_CASE_DIR, TEST_IO_DATA):
        if source_dir.is_dir():
            try:
                available_io_ids.update(p.name for p in source_dir.iterdir() if p.is_dir())
            except OSError:
                pass

    problem_ids: list[dict[str, str]] = []
    for description_path in sorted(PROBLEM_DESCRIPTIONS.glob("p*.html")):
        problem_id = description_path.stem
        if not valid_problem_id(problem_id):
            continue
        if problem_id not in available_io_ids:
            continue
        try:
            with open(description_path, "r", encoding="utf-8", errors="replace") as f:
                head = f.read(2048)
            title = extract_title(head, problem_id)
        except OSError:
            title = problem_id

        problem_ids.append({
            "problem_id": problem_id,
            "title": title,
        })
    return {"problems": problem_ids}


@router.get("/api/problems/{problem_id}/limits")
def api_problem_limits(problem_id: str) -> dict[str, Any]:
    """Return time_limit (ms) and memory_limit (KB) for a problem ID with safe fallback."""
    if not valid_problem_id(problem_id):
        raise HTTPException(status_code=400, detail="Invalid problem ID format (expected pXXXXX)")
    return resolve_problem_limits(problem_id, metadata_dir=CODE_NET_METADATA)


@router.get("/api/problem/{problem_id}")
def api_problem_detail(problem_id: str) -> dict[str, Any]:
    """Return problem description HTML, test cases, and an accepted solution."""
    if not valid_problem_id(problem_id):
        raise HTTPException(status_code=400, detail="Invalid problem ID format (expected pXXXXX)")

    desc_path = PROBLEM_DESCRIPTIONS / f"{problem_id}.html"
    if not desc_path.is_file():
        raise HTTPException(status_code=404, detail=f"Problem description for {problem_id} not found")

    try:
        source_html = desc_path.read_text(encoding="utf-8", errors="replace")
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Failed to read problem description: {exc}")

    title = extract_title(source_html, problem_id)
    sanitized_html = sanitize_problem_html(source_html)
    plain = re.sub(r"<[^>]+>", " ", sanitized_html)
    plain = html_stdlib.unescape(re.sub(r"\s+", " ", plain)).strip()
    resolution = resolve_test_cases(
        problem_id,
        testcase_dir=TEST_CASE_DIR,
        io_data_dir=TEST_IO_DATA,
    )
    display_cases = get_display_test_cases(resolution)
    accepted_solution = load_accepted_solution(problem_id)
    limits = resolve_problem_limits(problem_id, metadata_dir=CODE_NET_METADATA)

    response: dict[str, Any] = {
        "problem_id": problem_id,
        "title": title,
        "html": sanitized_html,
        "plain_text": plain,
        "test_cases": display_cases,
        "test_case_source": resolution.source,
        "total_test_cases": len(resolution.cases),
        "accepted_solution": accepted_solution,
        "time_limit_ms": limits["time_limit_ms"],
        "memory_limit_kb": limits["memory_limit_kb"],
        "time_limit_unit": limits["time_limit_unit"],
        "memory_limit_unit": limits["memory_limit_unit"],
        "time_limit_display": limits["time_limit_display"],
        "memory_limit_display": limits["memory_limit_display"],
        "limits_source": limits["source"],
    }
    if not resolution.cases:
        response["test_case_error"] = (
            f"No valid test cases found for problem {problem_id}."
        )
    return response
