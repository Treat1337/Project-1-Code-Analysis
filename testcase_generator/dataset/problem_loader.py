from __future__ import annotations

import csv
import re
from pathlib import Path
from typing import Iterator

from testcase_generator.config import (
    DESCRIPTIONS_DIR,
    METADATA_DIR,
    SOURCE_DIR,
)

PROBLEM_ID_RE = re.compile(r"^p\d{5}$")


def load_problem_list(metadata_dir: Path = METADATA_DIR) -> dict[str, dict[str, object]]:
    result: dict[str, dict[str, object]] = {}
    path = metadata_dir / "problem_list.csv"
    if not path.is_file():
        return result
    with path.open("r", encoding="utf-8-sig", errors="replace", newline="") as handle:
        for row in csv.DictReader(handle):
            pid = (row.get("id") or "").strip()
            if pid == "p00000" or not PROBLEM_ID_RE.match(pid):
                continue
            time_limit = (row.get("time_limit") or "").strip()
            memory_limit = (row.get("memory_limit") or "").strip()
            result[pid] = {
                "name": (row.get("name") or "").strip(),
                "dataset": (row.get("dataset") or "").strip(),
                "time_limit_ms": int(time_limit) if time_limit.isdigit() else None,
                "memory_limit_kb": int(memory_limit) if memory_limit.isdigit() else None,
                "tags": (row.get("tags") or "").strip(),
            }
    return result


def iter_problem_ids(
    *,
    start: str = "p00001",
    metadata_dir: Path = METADATA_DIR,
    source_dir: Path = SOURCE_DIR,
    descriptions_dir: Path = DESCRIPTIONS_DIR,
) -> Iterator[str]:
    for pid in sorted(load_problem_list(metadata_dir)):
        if pid < start:
            continue
        if not (source_dir / pid / "C++").is_dir():
            continue
        if not (descriptions_dir / f"{pid}.html").is_file():
            continue
        yield pid
