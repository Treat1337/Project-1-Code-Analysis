from __future__ import annotations

import csv
from pathlib import Path

from testcase_generator.config import METADATA_DIR, SOURCE_DIR


def accepted_references(problem_id: str, *, metadata_dir: Path = METADATA_DIR, source_dir: Path = SOURCE_DIR) -> list[dict[str, str]]:
    metadata_path = metadata_dir / f"{problem_id}.csv"
    if not metadata_path.is_file():
        return []

    accepted: list[dict[str, str]] = []
    with metadata_path.open("r", encoding="utf-8-sig", errors="replace", newline="") as handle:
        for row in csv.DictReader(handle):
            if (row.get("status") or "").strip().lower() != "accepted":
                continue
            submission_id = (row.get("submission_id") or "").strip()
            source = source_dir / problem_id / "C++" / f"{submission_id}.cpp"
            if submission_id and source.is_file():
                accepted.append(
                    {
                        "submission_id": submission_id,
                        "source_path": str(source),
                        "code": source.read_text(encoding="utf-8", errors="replace"),
                    }
                )
    return accepted
