"""Real metadata resolution and execution enforcement tests for time_limit & memory_limit."""
from __future__ import annotations

import sys
from pathlib import Path

from app.api.judge import _run_process_with_limits
from app.services.problem_constraints import (
    DEFAULT_MEMORY_LIMIT_KB,
    DEFAULT_TIME_LIMIT_MS,
    clear_problem_metadata_cache,
    resolve_problem_limits,
)


def test_metadata_resolution_cases(tmp_path: Path) -> None:
    clear_problem_metadata_cache()
    csv_path = tmp_path / "problem_list.csv"
    csv_path.write_text(
        "id,name,dataset,time_limit,memory_limit,rating,tags,complexity\n"
        "p00001,Full,AIZU,1000,131072,,,\n"
        "p00002,NoTime,AIZU,,262144,,,\n"
        "p00003,NoMem,AIZU,3000,,,,\n"
        "p00004,Bad,AIZU,-10,oops,,,\n",
        encoding="utf-8",
    )

    p1 = resolve_problem_limits("p00001", metadata_dir=tmp_path)
    assert p1["time_limit_ms"] == 1000
    assert p1["memory_limit_kb"] == 131072
    assert p1["source"] == "metadata"
    assert p1["time_limit_display"] == "1s"
    assert p1["memory_limit_display"] == "128MB"

    p2 = resolve_problem_limits("p00002", metadata_dir=tmp_path)
    assert p2["time_limit_ms"] == DEFAULT_TIME_LIMIT_MS
    assert p2["memory_limit_kb"] == 262144
    assert p2["source"] == "partial_fallback"

    p3 = resolve_problem_limits("p00003", metadata_dir=tmp_path)
    assert p3["time_limit_ms"] == 3000
    assert p3["memory_limit_kb"] == DEFAULT_MEMORY_LIMIT_KB
    assert p3["source"] == "partial_fallback"

    p4 = resolve_problem_limits("p00004", metadata_dir=tmp_path)
    assert p4["time_limit_ms"] == DEFAULT_TIME_LIMIT_MS
    assert p4["memory_limit_kb"] == DEFAULT_MEMORY_LIMIT_KB
    assert p4["source"] == "fallback"

    pm = resolve_problem_limits("p99999", metadata_dir=tmp_path)
    assert pm["source"] == "fallback"


def test_real_execution_within_limits() -> None:
    res = _run_process_with_limits(
        [sys.executable, "-c", "print('ok')"],
        "",
        time_limit_ms=2000,
        memory_limit_kb=131072,
    )
    assert res["status"] == "OK"
    assert res["stdout"].strip() == "ok"


def test_real_execution_time_limit_exceeded() -> None:
    res = _run_process_with_limits(
        [sys.executable, "-c", "import time; time.sleep(5)"],
        "",
        time_limit_ms=300,
        memory_limit_kb=131072,
    )
    assert res["status"] == "Time Limit Exceeded"
    assert res["duration_ms"] < 3000


def test_real_execution_memory_limit_exceeded() -> None:
    # Allocates ~120MB bytearray while limit is 48MB (49152 KB)
    res = _run_process_with_limits(
        [sys.executable, "-c", "import time; a = bytearray(120 * 1024 * 1024); time.sleep(1)"],
        "",
        time_limit_ms=3000,
        memory_limit_kb=49152,
    )
    assert res["status"] == "Memory Limit Exceeded"


def test_real_execution_instant_burst_memory_limit_exceeded() -> None:
    # Instant burst allocation with NO sleep — caught by OS kernel Job Object limit on Windows
    res = _run_process_with_limits(
        [sys.executable, "-c", "a = bytearray(120 * 1024 * 1024)"],
        "",
        time_limit_ms=3000,
        memory_limit_kb=49152,
    )
    assert res["status"] == "Memory Limit Exceeded"
