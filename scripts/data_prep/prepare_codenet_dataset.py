from __future__ import annotations

import argparse
import csv
import json
import logging
import random
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
for stream in (sys.stdout, sys.stderr):
    if hasattr(stream, "reconfigure"):
        stream.reconfigure(encoding="utf-8", errors="replace")

from app.services.code_preprocessing import clean_cpp_code, is_corrupted_code
from scripts.data_prep.codenet_dataset import (
    STATUS_LABELS,
    _load_problem_context,
    compute_code_hashes,
    load_label_configs,
)

LOGGER = logging.getLogger("prepare_codenet_dataset")

MASTER_FIELDNAMES = [
    "submission_id",
    "problem_id",
    "user_id",
    "raw_status",
    "label",
    "label_a",
    "label_b",
    "original_language",
    "cpu_time",
    "memory",
    "code_size",
    "accuracy",
    "compiler_message",
    "raw_hash",
    "normalized_hash",
    "code",
]


def _setup_logging(verbose: bool = False) -> None:
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(asctime)s | %(levelname)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )


def _reservoir_add(
    bucket: list[dict[str, Any]],
    seen_count: int,
    max_items: int,
    item: dict[str, Any],
    rng: random.Random,
) -> None:
    if max_items == 0 or len(bucket) < max_items:
        bucket.append(item)
    else:
        replacement = rng.randrange(seen_count)
        if replacement < max_items:
            bucket[replacement] = item


def export_dataset(
    metadata_dir: Path,
    data_dir: Path,
    destination: Path,
    max_per_label: int = 500,
    fraction: float = 1.0,
    seed: int = 42,
) -> dict[str, int]:
    """Legacy-compatible export function preserving original API signature."""
    if max_per_label < 0:
        raise ValueError("max_per_label must be non-negative")
    if not 0 < fraction <= 1:
        raise ValueError("fraction must be greater than 0 and at most 1")
    rng = random.Random(seed)
    samples: dict[str, list[tuple[str, str, str, Path]]] = defaultdict(list)
    seen: dict[str, int] = defaultdict(int)

    metadata_files = sorted(metadata_dir.glob("p[0-9][0-9][0-9][0-9][0-9].csv"))
    if not metadata_files:
        raise FileNotFoundError(f"No Project CodeNet metadata CSV files found in {metadata_dir}")

    for metadata_path in metadata_files:
        with metadata_path.open(encoding="utf-8-sig", newline="") as source:
            for row in csv.DictReader(source):
                if row.get("language", "").strip() != "C++":
                    continue
                raw_status = row.get("status", "").strip()
                label = STATUS_LABELS.get(raw_status)
                if label is None:
                    continue
                problem_id = row.get("problem_id", "").strip()
                submission_id = row.get("submission_id", "").strip()
                extension = row.get("filename_ext", "cpp").strip() or "cpp"
                code_path = data_dir / problem_id / "C++" / f"{submission_id}.{extension}"
                seen[label] += 1
                if rng.random() >= fraction:
                    continue
                sample = (problem_id, label, raw_status, code_path)
                bucket = samples[label]
                if max_per_label == 0 or len(bucket) < max_per_label:
                    bucket.append(sample)
                else:
                    replacement = rng.randrange(seen[label])
                    if replacement < max_per_label:
                        bucket[replacement] = sample

    samples = {
        label: [s for s in bucket if s[3].is_file()]
        for label, bucket in samples.items()
    }
    counts: dict[str, int] = {}
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("w", encoding="utf-8", newline="") as output:
        writer = csv.DictWriter(
            output,
            fieldnames=[
                "code",
                "label",
                "raw_status",
                "compiler_message",
                "problem_id",
                "problem_description",
                "sample_input",
                "sample_output",
            ],
        )
        writer.writeheader()
        for label in sorted(samples):
            for problem_id, sample_label, raw_status, code_path in samples[label]:
                description, sample_input, sample_output = _load_problem_context(
                    metadata_dir.parent, problem_id
                )
                writer.writerow(
                    {
                        "code": code_path.read_text(encoding="utf-8", errors="replace"),
                        "label": sample_label,
                        "raw_status": raw_status,
                        "compiler_message": "",
                        "problem_id": problem_id,
                        "problem_description": description,
                        "sample_input": sample_input,
                        "sample_output": sample_output,
                    }
                )
            counts[label] = len(samples[label])
    return counts


def prepare_dataset(
    metadata_dir: Path,
    data_dir: Path,
    output_dir: Path,
    *,
    max_total: int = 20000,
    max_per_problem: int = 50,
    folder_fraction: float = 1.0,
    seed: int = 42,
    include_context: bool = False,
    export_config_csvs: bool = True,
) -> dict[str, Any]:
    """
    Build a curated, deduplicated, metadata-preserving C++ master dataset from Project_CodeNet,
    preserving raw_status alongside Config A (binary) and Config B (3-class) mappings.
    """
    if max_total < 0 or max_per_problem < 0:
        raise ValueError("max_total and max_per_problem must be non-negative")
    if not 0.0 < folder_fraction <= 1.0:
        raise ValueError("folder_fraction must be in (0, 1]")

    rng = random.Random(seed)
    label_cfg = load_label_configs()
    map_a: dict[str, str] = label_cfg["configs"]["config_a"]["mapping"]
    map_b: dict[str, str] = label_cfg["configs"]["config_b"]["mapping"]

    metadata_files = sorted(metadata_dir.glob("p[0-9][0-9][0-9][0-9][0-9].csv"))
    if not metadata_files:
        raise FileNotFoundError(f"No Project CodeNet metadata CSV files found in {metadata_dir}")

    if folder_fraction < 1.0:
        k = max(1, round(len(metadata_files) * folder_fraction))
        selected_indices = sorted(rng.sample(range(len(metadata_files)), k))
        metadata_files = [metadata_files[i] for i in selected_indices]

    LOGGER.info(
        "Scanning %d metadata files (max_total=%d, max_per_problem=%d, seed=%d)...",
        len(metadata_files),
        max_total,
        max_per_problem,
        seed,
    )

    stats: dict[str, Any] = {
        "total_metadata_rows": 0,
        "non_cpp_rows": 0,
        "invalid_metadata_rows": 0,
        "raw_status_counts": Counter(),
        "candidates_sampled": 0,
        "dropped_missing_file": 0,
        "dropped_empty_or_corrupt_code": 0,
        "dropped_duplicate_submission_id": 0,
        "dropped_exact_raw_duplicate": 0,
        "dropped_within_problem_normalized_duplicate": 0,
        "dropped_conflicting_label_duplicate": 0,
        "kept_master_rows": 0,
    }

    # Reservoir sample metadata candidates per problem first to keep memory bounded
    # while preserving natural verdict distribution within each problem.
    candidates: list[dict[str, str]] = []
    seen_candidates = 0

    for idx, meta_path in enumerate(metadata_files, start=1):
        prob_bucket: list[dict[str, str]] = []
        prob_seen = 0
        with meta_path.open("r", encoding="utf-8-sig", errors="replace", newline="") as f:
            for row in csv.DictReader(f):
                stats["total_metadata_rows"] += 1
                if (row.get("language") or "").strip() != "C++":
                    stats["non_cpp_rows"] += 1
                    continue
                raw_status = (row.get("status") or "").strip()
                pid = (row.get("problem_id") or "").strip()
                sid = (row.get("submission_id") or "").strip()
                if not raw_status or not pid or not sid:
                    stats["invalid_metadata_rows"] += 1
                    continue
                stats["raw_status_counts"][raw_status] += 1
                prob_seen += 1
                _reservoir_add(
                    prob_bucket,
                    prob_seen,
                    max_per_problem,
                    {
                        "submission_id": sid,
                        "problem_id": pid,
                        "user_id": (row.get("user_id") or "").strip(),
                        "raw_status": raw_status,
                        "original_language": (row.get("original_language") or "").strip(),
                        "filename_ext": (row.get("filename_ext") or "cpp").strip() or "cpp",
                        "cpu_time": (row.get("cpu_time") or "").strip(),
                        "memory": (row.get("memory") or "").strip(),
                        "code_size": (row.get("code_size") or "").strip(),
                        "accuracy": (row.get("accuracy") or "").strip(),
                    },
                    rng,
                )

        for cand in prob_bucket:
            seen_candidates += 1
            _reservoir_add(candidates, seen_candidates, max_total, cand, rng)

        if idx % 500 == 0 or idx == len(metadata_files):
            LOGGER.info(
                "Metadata progress: %d/%d files | %d C++ rows scanned | %d candidates",
                idx,
                len(metadata_files),
                stats["total_metadata_rows"] - stats["non_cpp_rows"],
                len(candidates),
            )

    stats["candidates_sampled"] = len(candidates)

    # Load source files, validate encoding/content, compute hashes
    loaded_records: list[dict[str, Any]] = []
    prob_norm_statuses: dict[tuple[str, str], set[str]] = defaultdict(set)

    for cand in candidates:
        pid = cand["problem_id"]
        sid = cand["submission_id"]
        ext = cand["filename_ext"]
        code_path = data_dir / pid / "C++" / f"{sid}.{ext}"
        if not code_path.is_file():
            stats["dropped_missing_file"] += 1
            continue
        try:
            raw_code = code_path.read_text(encoding="utf-8", errors="replace")
        except OSError:
            stats["dropped_missing_file"] += 1
            continue

        if is_corrupted_code(raw_code):
            stats["dropped_empty_or_corrupt_code"] += 1
            continue
        cleaned = clean_cpp_code(raw_code)
        if not cleaned:
            stats["dropped_empty_or_corrupt_code"] += 1
            continue

        raw_hash, norm_hash = compute_code_hashes(raw_code, cleaned)
        raw_status = cand["raw_status"]
        prob_norm_statuses[(pid, norm_hash)].add(raw_status)

        rec = {
            "submission_id": sid,
            "problem_id": pid,
            "user_id": cand["user_id"],
            "raw_status": raw_status,
            "label": STATUS_LABELS.get(raw_status, raw_status.lower().replace(" ", "_")),
            "label_a": map_a.get(raw_status, ""),
            "label_b": map_b.get(raw_status, ""),
            "original_language": cand["original_language"],
            "cpu_time": cand["cpu_time"],
            "memory": cand["memory"],
            "code_size": cand["code_size"],
            "accuracy": cand["accuracy"],
            "compiler_message": "",
            "raw_hash": raw_hash,
            "normalized_hash": norm_hash,
            "code": cleaned,
        }
        loaded_records.append(rec)

    conflicting_keys = {k for k, v in prob_norm_statuses.items() if len(v) > 1}
    seen_sids: set[str] = set()
    seen_raw: set[str] = set()
    seen_prob_norm: set[tuple[str, str]] = set()
    final_records: list[dict[str, Any]] = []

    for rec in loaded_records:
        sid = rec["submission_id"]
        pid = rec["problem_id"]
        if sid in seen_sids:
            stats["dropped_duplicate_submission_id"] += 1
            continue
        seen_sids.add(sid)

        if (pid, rec["normalized_hash"]) in conflicting_keys:
            stats["dropped_conflicting_label_duplicate"] += 1
            continue

        if rec["raw_hash"] in seen_raw:
            stats["dropped_exact_raw_duplicate"] += 1
            continue
        seen_raw.add(rec["raw_hash"])

        key = (pid, rec["normalized_hash"])
        if key in seen_prob_norm:
            stats["dropped_within_problem_normalized_duplicate"] += 1
            continue
        seen_prob_norm.add(key)

        final_records.append(rec)

    stats["kept_master_rows"] = len(final_records)

    output_dir.mkdir(parents=True, exist_ok=True)
    fieldnames = list(MASTER_FIELDNAMES)
    if include_context:
        fieldnames.extend(["problem_description", "sample_input", "sample_output"])

    contexts: dict[str, tuple[str, str, str]] = {}
    master_path = output_dir / "codenet_cpp_master.csv"
    with master_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for rec in final_records:
            row_out = dict(rec)
            if include_context:
                pid = rec["problem_id"]
                if pid not in contexts:
                    contexts[pid] = _load_problem_context(metadata_dir.parent, pid)
                desc, s_in, s_out = contexts[pid]
                row_out["problem_description"] = desc
                row_out["sample_input"] = s_in
                row_out["sample_output"] = s_out
            writer.writerow(row_out)

    # Export Config A and Config B CSVs if requested
    if export_config_csvs:
        for cfg_key, col_name, filename in (
            ("config_a", "label_a", "codenet_config_a.csv"),
            ("config_b", "label_b", "codenet_config_b.csv"),
        ):
            cfg_path = output_dir / filename
            with cfg_path.open("w", encoding="utf-8", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=fieldnames)
                writer.writeheader()
                for rec in final_records:
                    mapped = rec[col_name]
                    if not mapped:
                        continue
                    row_out = dict(rec)
                    row_out["label"] = mapped
                    if include_context:
                        desc, s_in, s_out = contexts[rec["problem_id"]]
                        row_out["problem_description"] = desc
                        row_out["sample_input"] = s_in
                        row_out["sample_output"] = s_out
                    writer.writerow(row_out)

    # Compute distribution & problem stats for master, config_a, config_b
    master_raw_dist = Counter(r["raw_status"] for r in final_records)
    config_a_dist = Counter(r["label_a"] for r in final_records if r["label_a"])
    config_b_dist = Counter(r["label_b"] for r in final_records if r["label_b"])
    master_pids = {r["problem_id"] for r in final_records}
    a_pids = {r["problem_id"] for r in final_records if r["label_a"]}
    b_pids = {r["problem_id"] for r in final_records if r["label_b"]}

    dropped_total = stats["candidates_sampled"] - stats["kept_master_rows"]
    drop_rate = round(dropped_total / max(1, stats["candidates_sampled"]), 4)

    manifest = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "seed": seed,
        "params": {
            "max_total": max_total,
            "max_per_problem": max_per_problem,
            "folder_fraction": folder_fraction,
            "include_context": include_context,
        },
        "files": {
            "master_csv": str(master_path.relative_to(PROJECT_ROOT)),
            "config_a_csv": str((output_dir / "codenet_config_a.csv").relative_to(PROJECT_ROOT))
            if export_config_csvs
            else None,
            "config_b_csv": str((output_dir / "codenet_config_b.csv").relative_to(PROJECT_ROOT))
            if export_config_csvs
            else None,
        },
        "quality_summary": {
            "total_metadata_rows": stats["total_metadata_rows"],
            "non_cpp_rows": stats["non_cpp_rows"],
            "invalid_metadata_rows": stats["invalid_metadata_rows"],
            "candidates_sampled": stats["candidates_sampled"],
            "kept_master_rows": stats["kept_master_rows"],
            "dropped_from_candidates": dropped_total,
            "candidate_drop_rate": drop_rate,
            "dropped_missing_file": stats["dropped_missing_file"],
            "dropped_empty_or_corrupt_code": stats["dropped_empty_or_corrupt_code"],
            "dropped_duplicate_submission_id": stats["dropped_duplicate_submission_id"],
            "dropped_exact_raw_duplicate": stats["dropped_exact_raw_duplicate"],
            "dropped_within_problem_normalized_duplicate": stats[
                "dropped_within_problem_normalized_duplicate"
            ],
            "dropped_conflicting_label_duplicate": stats["dropped_conflicting_label_duplicate"],
        },
        "distributions": {
            "raw_metadata_cpp": dict(stats["raw_status_counts"].most_common()),
            "master_raw_status": dict(master_raw_dist.most_common()),
            "config_a": dict(sorted(config_a_dist.items())),
            "config_b": dict(sorted(config_b_dist.items())),
        },
        "problem_counts": {
            "master_unique_problems": len(master_pids),
            "config_a_unique_problems": len(a_pids),
            "config_b_unique_problems": len(b_pids),
        },
    }

    manifest_path = output_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    LOGGER.info("Saved master dataset (%d rows) to %s", len(final_records), master_path)
    LOGGER.info("Saved manifest to %s", manifest_path)
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Prepare curated, deduplicated C++ dataset from Project CodeNet with Config A & B labels."
    )
    parser.add_argument(
        "--project-codenet",
        type=Path,
        default=PROJECT_ROOT / "Dataset" / "Project_CodeNet",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=PROJECT_ROOT / "Dataset" / "processed",
    )
    parser.add_argument("--max-total", type=int, default=20000)
    parser.add_argument("--max-per-problem", type=int, default=50)
    parser.add_argument("--folder-fraction", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--include-context", action="store_true")
    parser.add_argument("--no-config-csvs", action="store_true")
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args()

    _setup_logging(args.verbose)
    manifest = prepare_dataset(
        args.project_codenet / "metadata",
        args.project_codenet / "data",
        args.output_dir,
        max_total=args.max_total,
        max_per_problem=args.max_per_problem,
        folder_fraction=args.folder_fraction,
        seed=args.seed,
        include_context=args.include_context,
        export_config_csvs=not args.no_config_csvs,
    )
    print(json.dumps(manifest["quality_summary"], indent=2))
    print(json.dumps(manifest["distributions"], indent=2))


if __name__ == "__main__":
    main()
