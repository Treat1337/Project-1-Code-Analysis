from __future__ import annotations

import csv
import gc
import hashlib
import json
import logging
import math
import os
import random
import re
import shutil
import subprocess
import sys
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit, StratifiedGroupKFold, train_test_split

from app.config import CODE_NET_METADATA, PROBLEM_DESCRIPTIONS
from app.services.code_preprocessing import (
    CPP_TOKEN_PATTERN,
    STATIC_FEATURE_NAMES,
    clean_cpp_code,
    is_corrupted_code,
    safe_extract_static_features,
    strip_cpp_boilerplate,
    summarize_problem_context,
)
from app.services.problem_constraints import load_problem_metadata_map, resolve_problem_context

LOGGER = logging.getLogger(__name__)
PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_LABEL_CONFIG_PATH = PROJECT_ROOT / "configs" / "label_configs.json"

CORE_STATUS_LABELS = {
    "Accepted": "accepted",
    "Compile Error": "compile_error",
    "Wrong Answer": "wrong_answer",
    "Time Limit Exceeded": "time_limit_exceeded",
    "Runtime Error": "runtime_error",
}

RARE_STATUS_LABELS = {
    "Memory Limit Exceeded": "memory_limit_exceeded",
    "WA: Presentation Error": "presentation_error",
    "Output Limit Exceeded": "output_limit_exceeded",
}

STATUS_LABELS = {**CORE_STATUS_LABELS, **RARE_STATUS_LABELS}

VALID_EVAL_MODES = ("unseen_problem", "known_problem")
VALID_BALANCE_STRATEGIES = ("none", "class_weight", "mild_undersample", "mild_hybrid")


def load_label_configs(config_path: Path | None = None) -> dict[str, Any]:
    """Load label mapping configurations from configs/label_configs.json."""
    path = config_path or DEFAULT_LABEL_CONFIG_PATH
    if not path.is_file():
        raise FileNotFoundError(f"Label configuration file not found: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def resolve_label_config_name(
    label_config: str | None,
    config_path: Path | None = None,
) -> str | None:
    """Resolve user-provided label config alias (e.g. 'binary' -> 'config_a')."""
    if label_config is None:
        return None
    normalized = label_config.strip().lower()
    if not normalized or normalized == "legacy":
        return None
    cfg = load_label_configs(config_path)
    for key, spec in cfg.get("configs", {}).items():
        aliases = {a.lower() for a in spec.get("aliases", [])}
        if normalized == key.lower() or normalized in aliases:
            return key
    raise ValueError(
        f"Unknown label_config '{label_config}'. Expected one of: "
        "config_3_label (alias: ai_only), config_5_label_non_tool (alias: ai_only_5class), "
        "config_a (binary), config_b (three_class), legacy."
    )


def map_verdict_label(
    raw_status: str,
    label_config: str | None = None,
    config_path: Path | None = None,
) -> str | None:
    """Map a raw CodeNet status or normalized verdict string to target label for the chosen config."""
    status = (raw_status or "").strip()
    if not status:
        return None
    resolved = resolve_label_config_name(label_config, config_path=config_path)
    if resolved is None:
        return STATUS_LABELS.get(status, status if status in STATUS_LABELS.values() else None)
    cfg = load_label_configs(config_path)
    mapping: dict[str, str] = cfg["configs"][resolved]["mapping"]
    return mapping.get(status)


def apply_label_config(
    examples: list[dict[str, Any]],
    label_config: str | None = None,
    config_path: Path | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """
    Filter and map examples according to label_config without overwriting raw_status.
    Returns (mapped_examples, stats).
    """
    resolved = resolve_label_config_name(label_config, config_path=config_path)
    if resolved is None:
        dist = Counter(str(ex.get("label", "")) for ex in examples)
        return examples, {
            "label_config": "legacy",
            "input_count": len(examples),
            "kept_count": len(examples),
            "dropped_count": 0,
            "dropped_by_raw_status": {},
            "distribution": dict(sorted(dist.items())),
        }

    cfg = load_label_configs(config_path)
    mapping: dict[str, str] = cfg["configs"][resolved]["mapping"]
    mapped: list[dict[str, Any]] = []
    dropped_by_status: Counter[str] = Counter()
    kept_dist: Counter[str] = Counter()

    for ex in examples:
        raw_status = (ex.get("raw_status") or ex.get("label") or "").strip()
        target = mapping.get(raw_status)
        if target is None:
            dropped_by_status[raw_status or "<empty>"] += 1
            continue
        item = dict(ex)
        if not item.get("raw_status"):
            item["raw_status"] = raw_status
        item["label"] = target
        mapped.append(item)
        kept_dist[target] += 1

    stats = {
        "label_config": resolved,
        "config_name": cfg["configs"][resolved]["name"],
        "classes": cfg["configs"][resolved]["classes"],
        "input_count": len(examples),
        "kept_count": len(mapped),
        "dropped_count": len(examples) - len(mapped),
        "dropped_by_raw_status": dict(dropped_by_status.most_common()),
        "distribution": dict(sorted(kept_dist.items())),
    }
    return mapped, stats


def compute_code_hashes(raw_code: str, cleaned_code: str | None = None) -> tuple[str, str]:
    """Compute (raw_sha256, normalized_sha256) for exact and token-normalized duplicate detection."""
    raw_bytes = (raw_code or "").encode("utf-8", errors="replace")
    raw_hash = hashlib.sha256(raw_bytes).hexdigest()
    cleaned = cleaned_code if cleaned_code is not None else clean_cpp_code(raw_code)
    tokens = re.findall(CPP_TOKEN_PATTERN, cleaned)
    norm_text = " ".join(tokens) if tokens else re.sub(r"\s+", " ", cleaned).strip()
    norm_hash = hashlib.sha256(norm_text.encode("utf-8", errors="replace")).hexdigest()
    return raw_hash, norm_hash


def deduplicate_examples(
    examples: list[dict[str, Any]],
    *,
    deduplicate_global: bool = False,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """
    Remove invalid/duplicate submissions while preserving structurally diverse solutions.

    Removes:
      1. Duplicate submission_id records.
      2. Exact raw_hash duplicates.
      3. Within-problem normalized_hash duplicates (keeping first if same raw_status,
         or dropping ambiguous conflicting-label duplicates within the same problem).
      4. Optionally, global normalized_hash duplicates if deduplicate_global=True.
    """
    seen_sub_ids: set[str] = set()
    seen_raw_hashes: set[str] = set()
    seen_global_norm: set[str] = set()

    # First pass: group by (problem_id, norm_hash) to detect label conflicts
    prob_norm_statuses: dict[tuple[str, str], set[str]] = defaultdict(set)
    enriched: list[dict[str, Any]] = []
    for ex in examples:
        raw_code = ex.get("raw_code") or ex.get("code") or ""
        if is_corrupted_code(raw_code):
            continue
        cleaned = clean_cpp_code(raw_code)
        if not cleaned:
            continue
        raw_hash = ex.get("raw_hash")
        norm_hash = ex.get("normalized_hash")
        if not raw_hash or not norm_hash:
            raw_hash, norm_hash = compute_code_hashes(raw_code, cleaned)
        item = dict(ex)
        item["code"] = cleaned
        item["raw_code"] = raw_code
        item["raw_hash"] = raw_hash
        item["normalized_hash"] = norm_hash
        pid = (item.get("problem_id") or "").strip()
        status = (item.get("raw_status") or item.get("label") or "").strip()
        if pid:
            prob_norm_statuses[(pid, norm_hash)].add(status)
        enriched.append(item)

    conflicting_keys = {
        key for key, statuses in prob_norm_statuses.items() if len(statuses) > 1
    }

    seen_prob_norm: set[tuple[str, str]] = set()
    deduped: list[dict[str, Any]] = []
    dropped_sub_id = 0
    dropped_exact_raw = 0
    dropped_within_problem = 0
    dropped_label_conflict = 0
    dropped_global = 0

    for item in enriched:
        sid = (item.get("submission_id") or "").strip()
        pid = (item.get("problem_id") or "").strip()
        raw_hash = item["raw_hash"]
        norm_hash = item["normalized_hash"]

        if sid:
            if sid in seen_sub_ids:
                dropped_sub_id += 1
                continue
            seen_sub_ids.add(sid)

        if pid and (pid, norm_hash) in conflicting_keys:
            dropped_label_conflict += 1
            continue

        if raw_hash in seen_raw_hashes:
            dropped_exact_raw += 1
            continue
        seen_raw_hashes.add(raw_hash)

        if pid:
            key = (pid, norm_hash)
            if key in seen_prob_norm:
                dropped_within_problem += 1
                continue
            seen_prob_norm.add(key)

        if deduplicate_global:
            if norm_hash in seen_global_norm:
                dropped_global += 1
                continue
            seen_global_norm.add(norm_hash)

        deduped.append(item)

    stats = {
        "input_count": len(examples),
        "valid_cleaned_count": len(enriched),
        "kept_count": len(deduped),
        "dropped_invalid_or_empty": len(examples) - len(enriched),
        "dropped_duplicate_submission_id": dropped_sub_id,
        "dropped_exact_raw_duplicate": dropped_exact_raw,
        "dropped_within_problem_normalized_duplicate": dropped_within_problem,
        "dropped_conflicting_label_duplicate": dropped_label_conflict,
        "dropped_global_normalized_duplicate": dropped_global,
        "total_dropped": len(examples) - len(deduped),
    }
    return deduped, stats


def format_model_text(
    code: str,
    compiler_message: str = "",
    problem_description: str = "",
    sample_input: str = "",
    sample_output: str = "",
    *,
    strip_boilerplate: bool = False,
) -> str:
    """Build consistent model input for training and serving, keeping problem context before code."""
    cleaned_code = strip_cpp_boilerplate(code) if strip_boilerplate else clean_cpp_code(code)
    if not cleaned_code:
        cleaned_code = (code or "").strip()

    desc, s_in, s_out = summarize_problem_context(
        problem_description, sample_input, sample_output
    )
    parts: list[str] = []
    context = {
        "COMPILER_MESSAGE": compiler_message,
        "PROBLEM": desc,
        "SAMPLE_INPUT": s_in,
        "SAMPLE_OUTPUT": s_out,
    }
    for name, value in context.items():
        if value and value.strip():
            parts.extend((f"<{name}>", value.strip(), f"</{name}>"))
    parts.extend(("<CODE>", cleaned_code, "</CODE>"))
    return "\n".join(parts)


def _find_rar_extractor() -> tuple[str, str] | None:
    """Locate an available RAR archive extractor (UnRAR, 7-Zip, or bsdtar) on Windows or Linux/WSL."""
    candidates: list[tuple[str, str | None]] = [
        ("unrar", shutil.which("unrar")),
        ("unrar", shutil.which("UnRAR")),
        ("unrar", r"C:\Program Files\WinRAR\UnRAR.exe"),
        ("unrar", r"C:\Program Files (x86)\WinRAR\UnRAR.exe"),
        ("7z", shutil.which("7z")),
        ("7z", r"C:\Program Files\7-Zip\7z.exe"),
        ("7z", r"C:\Program Files (x86)\7-Zip\7z.exe"),
        ("tar", shutil.which("bsdtar")),
        ("tar", shutil.which("tar")),
    ]
    for kind, exe in candidates:
        if exe and Path(exe).is_file():
            return kind, exe
    return None


def _list_rar_problem_ids(rar_path: Path, extractor: tuple[str, str]) -> set[str]:
    """List top-level CodeNet problem IDs (e.g. p00001) inside a .rar archive."""
    kind, exe = extractor
    if kind == "unrar":
        cmd = [exe, "lb", str(rar_path)]
    elif kind == "7z":
        cmd = [exe, "l", "-ba", str(rar_path)]
    else:
        cmd = [exe, "-tf", str(rar_path)]
    try:
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            check=False,
        )
    except OSError:
        return set()
    if proc.returncode not in (0, 1):
        return set()
    problem_ids: set[str] = set()
    for line in proc.stdout.splitlines():
        match = re.search(r"(?:^|[\\/])(p\d{5})(?:[\\/]|$)", line.strip())
        if match:
            problem_ids.add(match.group(1))
        else:
            head = line.strip().replace("\\", "/").split("/")[0]
            if re.fullmatch(r"p\d{5}", head):
                problem_ids.add(head)
    return problem_ids


def _build_rar_index(data_dir: Path, extractor: tuple[str, str] | None) -> dict[str, Path]:
    """Map problem_id -> rar_path for all .rar files in data_dir, caching the index on disk."""
    rar_files = sorted(data_dir.glob("*.rar"))
    if not rar_files or extractor is None:
        return {}
    index_path = data_dir / ".rar_problem_index.json"
    sig = {p.name: p.stat().st_size for p in rar_files}
    if index_path.is_file():
        try:
            cached = json.loads(index_path.read_text(encoding="utf-8"))
            if cached.get("signature") == sig:
                return {
                    pid: data_dir / fname
                    for pid, fname in cached.get("problems", {}).items()
                    if (data_dir / fname).is_file()
                }
        except (OSError, ValueError, TypeError):
            pass

    mapping: dict[str, str] = {}
    for rar_path in rar_files:
        for pid in _list_rar_problem_ids(rar_path, extractor):
            mapping.setdefault(pid, rar_path.name)
    try:
        index_path.write_text(
            json.dumps({"signature": sig, "problems": mapping}, indent=2),
            encoding="utf-8",
        )
    except OSError:
        pass
    return {pid: data_dir / fname for pid, fname in mapping.items()}


def _extract_missing_problems_from_rar(
    problem_ids: list[str],
    data_dir: Path,
    rar_index: dict[str, Path],
    extractor: tuple[str, str] | None,
) -> int:
    """Extract missing problem C++ folders from .rar archives into data_dir without overwriting."""
    if not rar_index or extractor is None:
        return 0
    by_rar: dict[Path, list[str]] = defaultdict(list)
    for pid in problem_ids:
        cpp_dir = data_dir / pid / "C++"
        if cpp_dir.is_dir():
            continue
        rar_path = rar_index.get(pid)
        if rar_path is not None and rar_path.is_file():
            by_rar[rar_path].append(pid)

    if not by_rar:
        return 0

    kind, exe = extractor
    extracted = 0
    for rar_path, pids in by_rar.items():
        # Chunk patterns to avoid Windows command-line length limits
        for start in range(0, len(pids), 40):
            chunk = pids[start : start + 40]
            if kind == "unrar":
                patterns = [f"{pid}\\C++\\*" for pid in chunk]
                cmd = [exe, "x", "-y", "-o-", str(rar_path), *patterns, str(data_dir) + os.sep]
            elif kind == "7z":
                patterns = [f"{pid}/C++/*" for pid in chunk]
                cmd = [exe, "x", "-aos", f"-o{data_dir}", str(rar_path), *patterns]
            else:
                patterns = [f"{pid}/C++/*" for pid in chunk]
                cmd = [exe, "-xf", str(rar_path), "-k", "-C", str(data_dir), *patterns]
            proc = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                check=False,
            )
            if proc.returncode == 0:
                extracted += len(chunk)
    return extracted


def _read_text(path: Path) -> str:
    if not path.is_file():
        return ""
    return path.read_text(encoding="utf-8", errors="replace")


def _load_problem_context(root: Path, problem_id: str) -> tuple[str, str, str]:
    description = _read_text(root / "problem_descriptions" / f"{problem_id}.html")
    input_dir = root / "derived" / "input_output" / "data" / problem_id
    sample_input = _read_text(input_dir / "input.txt")
    sample_output = _read_text(input_dir / "output.txt")
    return description, sample_input, sample_output


def _load_metadata_folder(
    metadata_path: Path,
    data_dir: Path,
    allowed_statuses: dict[str, str],
) -> tuple[list[dict[str, str]], Counter[str], int]:
    samples: list[dict[str, str]] = []
    raw_status_counts: Counter[str] = Counter()
    dropped_empty_or_corrupt = 0

    with metadata_path.open(encoding="utf-8-sig", newline="") as source:
        for row in csv.DictReader(source):
            if row.get("language", "").strip() != "C++":
                continue
            raw_status = row.get("status", "").strip()
            if raw_status:
                raw_status_counts[raw_status] += 1
            label = allowed_statuses.get(raw_status)
            if label is None:
                continue
            problem_id = row.get("problem_id", "").strip()
            submission_id = row.get("submission_id", "").strip()
            extension = row.get("filename_ext", "cpp").strip() or "cpp"
            code_path = data_dir / problem_id / "C++" / f"{submission_id}.{extension}"
            raw_code = _read_text(code_path)
            cleaned_code = clean_cpp_code(raw_code)
            if not cleaned_code:
                dropped_empty_or_corrupt += 1
                continue
            raw_hash, norm_hash = compute_code_hashes(raw_code, cleaned_code)
            samples.append(
                {
                    "code": cleaned_code,
                    "raw_code": raw_code,
                    "label": label,
                    "raw_status": raw_status,
                    "compiler_message": "",
                    "problem_id": problem_id,
                    "submission_id": submission_id,
                    "user_id": (row.get("user_id") or "").strip(),
                    "original_language": (row.get("original_language") or "").strip(),
                    "raw_hash": raw_hash,
                    "normalized_hash": norm_hash,
                }
            )
    return samples, raw_status_counts, dropped_empty_or_corrupt


def _print_distribution(title: str, counts: Counter[str]) -> None:
    total = sum(counts.values())
    print(f"{title} (total={total}):", flush=True)
    for label, count in counts.most_common():
        pct = (count / total * 100.0) if total else 0.0
        print(f"  - {label}: {count} ({pct:.2f}%)", flush=True)


def load_examples(
    dataset_path: Path,
    max_per_label: int = 500,
    folder_fraction: float = 1.0,
    folder_batch_size: int = 50,
    seed: int = 42,
    io_workers: int = 8,
    include_rare_labels: bool = False,
    label_config: str | None = None,
    deduplicate: bool = True,
) -> list[dict[str, str]]:
    """Load CSV examples or sample C++ submissions from CodeNet, with optional label config and deduplication."""
    resolved_config = resolve_label_config_name(label_config)
    if dataset_path.is_file():
        examples = _load_csv(
            dataset_path,
            include_rare_labels=include_rare_labels,
            label_config=resolved_config,
        )
        if deduplicate:
            examples, dedup_stats = deduplicate_examples(examples)
            if dedup_stats["total_dropped"] > 0:
                print(
                    f"Deduplication | kept={dedup_stats['kept_count']} | "
                    f"dropped={dedup_stats['total_dropped']} "
                    f"(exact={dedup_stats['dropped_exact_raw_duplicate']}, "
                    f"within_problem={dedup_stats['dropped_within_problem_normalized_duplicate']}, "
                    f"conflicts={dedup_stats['dropped_conflicting_label_duplicate']})",
                    flush=True,
                )
        return examples

    if not dataset_path.is_dir():
        raise FileNotFoundError(f"Dataset does not exist: {dataset_path}")

    metadata_dir = dataset_path / "metadata"
    data_dir = dataset_path / "data"
    if not metadata_dir.is_dir() or not data_dir.is_dir():
        raise ValueError(
            f"Expected CodeNet folders metadata and data under {dataset_path}"
        )
    if max_per_label < 0:
        raise ValueError("max_per_label must be non-negative")
    if not 0 < folder_fraction <= 1:
        raise ValueError("folder_fraction must be greater than 0 and at most 1")
    if folder_batch_size < 1:
        raise ValueError("folder_batch_size must be positive")
    if io_workers < 1:
        raise ValueError("io_workers must be positive")

    if resolved_config is not None:
        cfg = load_label_configs()
        allowed_statuses = {
            k: v
            for k, v in cfg["configs"][resolved_config]["mapping"].items()
            if k[0].isupper()
        }
    else:
        allowed_statuses = STATUS_LABELS if include_rare_labels else CORE_STATUS_LABELS

    rng = random.Random(seed)
    samples: dict[str, list[dict[str, str]]] = defaultdict(list)
    seen: dict[str, int] = defaultdict(int)
    raw_status_totals: Counter[str] = Counter()
    dropped_corrupt_total = 0
    contexts: dict[str, tuple[str, str, str]] = {}
    metadata_files = sorted(metadata_dir.glob("p[0-9][0-9][0-9][0-9][0-9].csv"))
    if not metadata_files:
        raise FileNotFoundError(f"No CodeNet metadata CSV files found in {metadata_dir}")

    target_folder_count = max(1, round(len(metadata_files) * folder_fraction))
    selected_indices = sorted(rng.sample(range(len(metadata_files)), target_folder_count))
    selected_metadata_files = [metadata_files[index] for index in selected_indices]

    print(
        f"Folders | selected {target_folder_count}/{len(metadata_files)} "
        f"({folder_fraction:.0%}) | batch size {folder_batch_size}",
        flush=True,
    )

    for batch_start in range(0, len(selected_metadata_files), folder_batch_size):
        metadata_batch = selected_metadata_files[batch_start:batch_start + folder_batch_size]
        batch_folder_count = len(metadata_batch)
        processed_folder_count = min(batch_start + batch_folder_count, target_folder_count)

        with ThreadPoolExecutor(max_workers=io_workers) as executor:
            folder_results = executor.map(
                lambda path: _load_metadata_folder(path, data_dir, allowed_statuses),
                metadata_batch,
            )
            for folder_samples, raw_counts, dropped_count in folder_results:
                raw_status_totals.update(raw_counts)
                dropped_corrupt_total += dropped_count
                for sample in folder_samples:
                    label = sample["label"]
                    problem_id = sample["problem_id"]
                    seen[label] += 1
                    if problem_id not in contexts:
                        contexts[problem_id] = _load_problem_context(dataset_path, problem_id)
                    description, sample_input, sample_output = contexts[problem_id]
                    sample.update(
                        {
                            "problem_description": description,
                            "sample_input": sample_input,
                            "sample_output": sample_output,
                        }
                    )
                    bucket = samples[label]
                    if max_per_label == 0 or len(bucket) < max_per_label:
                        bucket.append(sample)
                    else:
                        replacement = rng.randrange(seen[label])
                        if replacement < max_per_label:
                            bucket[replacement] = sample

        print(
            f"Data pushed | {processed_folder_count}/{target_folder_count} folders "
            f"| batch {batch_start // folder_batch_size + 1}/"
            f"{math.ceil(target_folder_count / folder_batch_size)}",
            flush=True,
        )

    if raw_status_totals:
        _print_distribution("Raw CodeNet C++ metadata distribution", raw_status_totals)
    if dropped_corrupt_total:
        print(f"Filtered out {dropped_corrupt_total} empty or corrupted C++ files", flush=True)

    examples = [sample for label in sorted(samples) for sample in samples[label]]
    if deduplicate and examples:
        examples, dedup_stats = deduplicate_examples(examples)
        if dedup_stats["total_dropped"] > 0:
            print(
                f"Deduplication | kept={dedup_stats['kept_count']} | "
                f"dropped={dedup_stats['total_dropped']}",
                flush=True,
            )
    if examples:
        _print_distribution("Loaded sampled distribution", Counter(s["label"] for s in examples))
    print(f"CodeNet | loaded {len(examples)} samples from {dataset_path}", flush=True)
    return examples


def _load_csv(
    dataset_path: Path,
    include_rare_labels: bool = False,
    label_config: str | None = None,
) -> list[dict[str, str]]:
    examples: list[dict[str, str]] = []
    raw_counts: Counter[str] = Counter()
    dropped = 0
    rare_values = set(RARE_STATUS_LABELS.values())
    csv.field_size_limit(min(sys.maxsize, (1 << 31) - 1))
    with dataset_path.open(encoding="utf-8-sig", newline="") as source:
        reader = csv.DictReader(source)
        fieldnames = set(reader.fieldnames or set())
        if "code" not in fieldnames or not ({"label", "raw_status"} & fieldnames):
            raise ValueError("Dataset CSV must include 'code' and ('label' or 'raw_status') columns")
        for row in reader:
            raw_code = row.get("code") or ""
            raw_status = (row.get("raw_status") or "").strip()
            label = (row.get("label") or "").strip()
            effective_raw = raw_status or label
            if effective_raw:
                raw_counts[effective_raw] += 1

            if label_config is not None:
                mapped_label = map_verdict_label(effective_raw, label_config=label_config)
                if mapped_label is None:
                    dropped += 1
                    continue
                target_label = mapped_label
            else:
                if not include_rare_labels and label in rare_values:
                    continue
                target_label = label

            cleaned = clean_cpp_code(raw_code)
            if cleaned and target_label:
                item = dict(row)
                item["raw_code"] = raw_code
                item["code"] = cleaned
                item["raw_status"] = raw_status or effective_raw
                item["label"] = target_label
                raw_hash, norm_hash = compute_code_hashes(raw_code, cleaned)
                item.setdefault("raw_hash", raw_hash)
                item.setdefault("normalized_hash", norm_hash)
                examples.append(item)
            else:
                dropped += 1
    if raw_counts:
        _print_distribution("Raw CSV verdict distribution", raw_counts)
    if dropped:
        print(f"Filtered out {dropped} empty/corrupted/excluded rows from CSV", flush=True)
    return examples


def _split_grouped(
    examples: list[dict[str, Any]],
    groups: list[str],
    val_size: float,
    test_size: float,
    seed: int,
) -> tuple[list[int], list[int], list[int]] | None:
    """Split indices into train/val/test keeping groups disjoint and all classes represented."""
    labels = [sample["label"] for sample in examples]
    classes = set(labels)
    if len(set(groups)) < 3:
        return None

    for try_seed in range(seed, seed + 50):
        gss_test = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=try_seed)
        train_val_idx, test_idx = next(gss_test.split(examples, labels, groups))
        if {labels[i] for i in test_idx} != classes or {labels[i] for i in train_val_idx} != classes:
            continue
        rel_val = val_size / (1.0 - test_size)
        tv_groups = [groups[i] for i in train_val_idx]
        if len(set(tv_groups)) < 2:
            continue
        gss_val = GroupShuffleSplit(n_splits=1, test_size=rel_val, random_state=try_seed)
        tr_sub, val_sub = next(
            gss_val.split(train_val_idx, [labels[i] for i in train_val_idx], tv_groups)
        )
        train_idx = train_val_idx[tr_sub]
        val_idx = train_val_idx[val_sub]
        if {labels[i] for i in train_idx} == classes and {labels[i] for i in val_idx} == classes:
            tr_set, va_set, te_set = set(train_idx.tolist()), set(val_idx.tolist()), set(test_idx.tolist())
            assert not (tr_set & va_set) and not (tr_set & te_set) and not (va_set & te_set)
            tr_g = {groups[i] for i in tr_set}
            va_g = {groups[i] for i in va_set}
            te_g = {groups[i] for i in te_set}
            assert not (tr_g & va_g) and not (tr_g & te_g) and not (va_g & te_g)
            return train_idx.tolist(), val_idx.tolist(), test_idx.tolist()
    return None


def filter_indices_by_label_config(
    examples: list[dict[str, Any]],
    label_config: str | None = None,
    config_path: Path | None = None,
) -> tuple[list[int], list[str], dict[str, Any]]:
    """
    Return (kept_indices, classes, stats) for applying label_config over an existing
    legacy cache without duplicating the cache on disk or mutating raw labels.
    Strictly forbids Accepted and Compile Error in AI-only configs.
    """
    resolved = resolve_label_config_name(label_config, config_path=config_path)
    if resolved is None:
        dist = Counter(str(ex.get("label", "")) for ex in examples)
        return list(range(len(examples))), sorted(dist.keys()), {
            "label_config": "legacy",
            "input_count": len(examples),
            "kept_count": len(examples),
            "dropped_count": 0,
            "dropped_by_label": {},
            "distribution": dict(sorted(dist.items())),
        }

    cfg = load_label_configs(config_path)
    spec = cfg["configs"][resolved]
    mapping: dict[str, str] = spec["mapping"]
    never_include = set(cfg.get("tier_ownership", {}).get("ai_candidates", {}).get("never_include", []))
    is_non_tool = resolved in {"config_3_label", "config_5_label_non_tool"} or resolved.startswith("ai_only")

    kept_indices: list[int] = []
    dropped_by_label: Counter[str] = Counter()
    kept_dist: Counter[str] = Counter()
    for idx, ex in enumerate(examples):
        raw_lbl = str(ex.get("label", "")).strip()
        target = mapping.get(raw_lbl)
        if target is None or (is_non_tool and target in never_include):
            dropped_by_label[raw_lbl or "<empty>"] += 1
            continue
        kept_indices.append(idx)
        kept_dist[target] += 1

    if is_non_tool:
        overlap = set(kept_dist.keys()) & never_include
        if overlap:
            raise ValueError(f"Non-tool config '{resolved}' must not contain excluded labels: {sorted(overlap)}")

    classes = sorted(kept_dist.keys())
    stats = {
        "label_config": resolved,
        "config_name": spec.get("name", resolved),
        "expected_classes": list(spec.get("classes", [])),
        "present_classes": classes,
        "missing_classes": sorted(set(spec.get("classes", [])) - set(classes)),
        "input_count": len(examples),
        "kept_count": len(kept_indices),
        "dropped_count": len(examples) - len(kept_indices),
        "dropped_by_label": dict(dropped_by_label.most_common()),
        "distribution": dict(sorted(kept_dist.items())),
        "excluded_reason": spec.get("excluded_reason", {}),
    }
    return kept_indices, classes, stats


def split_dataset_indices(
    examples: list[dict[str, Any]],
    val_size: float = 0.15,
    test_size: float = 0.15,
    seed: int = 42,
    eval_mode: str = "unseen_problem",
    subset_indices: list[int] | None = None,
) -> tuple[list[int], list[int], list[int], str]:
    """
    Split into train/val/test according to eval_mode:
      - 'unseen_problem': Problem IDs are strictly disjoint across train/val/test ('problem-disjoint').
      - 'known_problem': Problem IDs may overlap, but submission_id and normalized code hashes are disjoint ('known-problem').
    If subset_indices is provided, splits strictly within those indices and maps back to original indices.
    """
    if subset_indices is not None:
        sub_examples = [examples[i] for i in subset_indices]
        tr, va, te, split_name = split_dataset_indices(
            sub_examples,
            val_size=val_size,
            test_size=test_size,
            seed=seed,
            eval_mode=eval_mode,
            subset_indices=None,
        )
        return (
            [subset_indices[i] for i in tr],
            [subset_indices[i] for i in va],
            [subset_indices[i] for i in te],
            split_name,
        )
    if eval_mode not in VALID_EVAL_MODES:
        raise ValueError(f"eval_mode must be one of {VALID_EVAL_MODES}, got '{eval_mode}'")
    if not (0.0 < val_size < 1.0 and 0.0 < test_size < 1.0 and val_size + test_size < 1.0):
        raise ValueError("val_size and test_size must be in (0, 1) and sum to < 1.0")

    labels = [sample["label"] for sample in examples]
    classes = set(labels)
    all_indices = np.arange(len(examples))

    if eval_mode == "unseen_problem":
        groups = [(sample.get("problem_id") or "").strip() for sample in examples]
        if all(groups) and len(set(groups)) >= 3:
            grouped_result = _split_grouped(examples, groups, val_size, test_size, seed)
            if grouped_result is not None:
                return (*grouped_result, "problem-disjoint")
        raise ValueError(
            "Unable to construct a problem-disjoint split with all classes represented in train/val/test. "
            "Check Problem ID count and per-class problem coverage."
        )

    # Known-problem mode: group by normalized code hash (or submission_id / index) to prevent duplicate leakage
    leak_groups: list[str] = []
    for idx, sample in enumerate(examples):
        norm_hash = (sample.get("normalized_hash") or "").strip()
        if not norm_hash:
            raw_code = sample.get("raw_code") or sample.get("code") or ""
            _, norm_hash = compute_code_hashes(raw_code, sample.get("code"))
        leak_groups.append(norm_hash or f"idx_{idx}")

    if len(set(leak_groups)) >= 3:
        # Use StratifiedGroupKFold-style grouping via GroupShuffleSplit on leak_groups
        grouped_result = _split_grouped(examples, leak_groups, val_size, test_size, seed)
        if grouped_result is not None:
            return (*grouped_result, "known-problem")

    # Stratified fallback if groups are degenerate
    test_count = max(len(classes), math.ceil(len(examples) * test_size))
    train_val_idx, test_idx = train_test_split(
        all_indices,
        test_size=test_count,
        random_state=seed,
        stratify=labels,
    )
    tv_labels = [labels[i] for i in train_val_idx]
    val_count = max(len(classes), math.ceil(len(examples) * val_size))
    if len(train_val_idx) - val_count < len(classes):
        val_count = max(len(classes), len(train_val_idx) // 5)
    train_idx, val_idx = train_test_split(
        train_val_idx,
        test_size=val_count,
        random_state=seed,
        stratify=tv_labels,
    )
    tr_set, va_set, te_set = set(train_idx.tolist()), set(val_idx.tolist()), set(test_idx.tolist())
    assert not (tr_set & va_set) and not (tr_set & te_set) and not (va_set & te_set)
    return train_idx.tolist(), val_idx.tolist(), test_idx.tolist(), "known-problem"


def compute_label_distribution(
    indices: list[int],
    examples: list[dict[str, Any]],
) -> dict[str, int]:
    """Return sorted label counts for the specified indices."""
    counts = Counter(examples[i]["label"] for i in indices)
    return dict(sorted(counts.items()))


def summarize_split(
    examples: list[dict[str, Any]],
    train_idx: list[int],
    val_idx: list[int],
    test_idx: list[int],
    split_name: str,
) -> dict[str, Any]:
    """Compute detailed split statistics and verify zero leakage."""
    tr_pids = {examples[i].get("problem_id", "") for i in train_idx if examples[i].get("problem_id")}
    va_pids = {examples[i].get("problem_id", "") for i in val_idx if examples[i].get("problem_id")}
    te_pids = {examples[i].get("problem_id", "") for i in test_idx if examples[i].get("problem_id")}

    tr_hashes = {examples[i].get("normalized_hash", "") for i in train_idx if examples[i].get("normalized_hash")}
    va_hashes = {examples[i].get("normalized_hash", "") for i in val_idx if examples[i].get("normalized_hash")}
    te_hashes = {examples[i].get("normalized_hash", "") for i in test_idx if examples[i].get("normalized_hash")}

    return {
        "split_name": split_name,
        "counts": {
            "train": len(train_idx),
            "val": len(val_idx),
            "test": len(test_idx),
            "total": len(train_idx) + len(val_idx) + len(test_idx),
        },
        "label_distribution": {
            "train": compute_label_distribution(train_idx, examples),
            "val": compute_label_distribution(val_idx, examples),
            "test": compute_label_distribution(test_idx, examples),
        },
        "problem_stats": {
            "train_unique_problems": len(tr_pids),
            "val_unique_problems": len(va_pids),
            "test_unique_problems": len(te_pids),
            "train_val_problem_overlap": len(tr_pids & va_pids),
            "train_test_problem_overlap": len(tr_pids & te_pids),
            "val_test_problem_overlap": len(va_pids & te_pids),
        },
        "hash_overlap": {
            "train_val": len(tr_hashes & va_hashes),
            "train_test": len(tr_hashes & te_hashes),
            "val_test": len(va_hashes & te_hashes),
        },
    }


def balance_train_indices(
    train_indices: list[int],
    examples: list[dict[str, Any]],
    seed: int = 42,
    max_ratio: float = 2.0,
    strategy: str = "none",
) -> list[int]:
    """
    Apply a controlled training-set balancing strategy:
      - 'none': keep natural distribution (default).
      - 'class_weight': keep natural distribution (weighting handled by model loss).
      - 'mild_undersample': cap majority classes at max_ratio * min_class_count without oversampling.
      - 'mild_hybrid': mild undersampling of majority + capped (<=1.5x) oversampling of minority.
    """
    if strategy not in VALID_BALANCE_STRATEGIES:
        raise ValueError(f"strategy must be one of {VALID_BALANCE_STRATEGIES}, got '{strategy}'")
    if strategy in {"none", "class_weight"}:
        return list(train_indices)

    rng = random.Random(seed)
    by_label: dict[str, list[int]] = defaultdict(list)
    for idx in train_indices:
        by_label[examples[idx]["label"]].append(idx)

    counts = sorted(len(v) for v in by_label.values())
    if not counts:
        return list(train_indices)

    min_count = counts[0]
    median_count = counts[len(counts) // 2]

    balanced: list[int] = []
    if strategy == "mild_undersample":
        target_max = max(min_count, int(min_count * max_ratio))
        for label in sorted(by_label):
            bucket = by_label[label].copy()
            rng.shuffle(bucket)
            if len(bucket) > target_max:
                bucket = bucket[:target_max]
            balanced.extend(bucket)
    elif strategy == "mild_hybrid":
        target_max = max(1, int(median_count * max_ratio))
        for label in sorted(by_label):
            bucket = by_label[label].copy()
            rng.shuffle(bucket)
            if len(bucket) > target_max:
                bucket = bucket[:target_max]
            elif len(bucket) < median_count:
                # Never duplicate minority more than 1.5x its original size
                max_allowed = min(median_count, int(math.ceil(len(bucket) * 1.5)))
                needed = max(0, max_allowed - len(bucket))
                if needed > 0:
                    bucket.extend(rng.choices(bucket, k=needed))
            balanced.extend(bucket)

    rng.shuffle(balanced)
    return balanced


def _digest_key(problem_id: str, norm_hash: str) -> bytes:
    """Compact 16-byte key for (problem_id, normalized_hash) deduplication."""
    return hashlib.blake2b(f"{problem_id}\x00{norm_hash}".encode("utf-8"), digest_size=16).digest()


class _MetaRecordView:
    """Memory-efficient sequence view over DiskBackedCodeNetDataset metadata (0 extra dict RAM)."""

    def __init__(
        self,
        labels: list[str],
        problem_ids: list[str],
        normalized_hashes: list[str] | None = None,
    ) -> None:
        self._labels = labels
        self._problem_ids = problem_ids
        self._normalized_hashes = normalized_hashes

    def __len__(self) -> int:
        return len(self._labels)

    def __getitem__(self, idx: int) -> dict[str, str]:
        return {
            "label": self._labels[idx],
            "problem_id": self._problem_ids[idx],
            "normalized_hash": self._normalized_hashes[idx] if self._normalized_hashes is not None else "",
        }


class DiskBackedCodeNetDataset:
    """
    Disk-backed dataset cache for large (~8GB+) CodeNet datasets.
    Stores metadata in Parquet, problem contexts in JSON, static features in mmap .npy,
    and cleaned code samples in JSONL + int64 byte-offset index for O(1) random access.
    """

    def __init__(self, cache_dir: Path, *, load_hashes: bool = False) -> None:
        self.cache_dir = Path(cache_dir)
        self.manifest_path = self.cache_dir / "manifest.json"
        self.samples_path = self.cache_dir / "samples.jsonl"
        self.offsets_path = self.cache_dir / "offsets.npy"
        self.meta_path = self.cache_dir / "meta.parquet"
        self.contexts_path = self.cache_dir / "problem_contexts.json"
        self.static_path = self.cache_dir / "static_features.npy"

        if not self.manifest_path.is_file():
            raise FileNotFoundError(f"Dataset cache manifest not found: {self.manifest_path}")

        self.manifest: dict[str, Any] = json.loads(self.manifest_path.read_text(encoding="utf-8"))
        self.offsets: np.ndarray = np.load(self.offsets_path, mmap_mode="r")
        cols = ["label", "problem_id", "normalized_hash"] if load_hashes else ["label", "problem_id"]
        meta_df = pd.read_parquet(self.meta_path, columns=cols)
        self.labels: list[str] = [sys.intern(str(x)) for x in meta_df["label"].tolist()]
        self.problem_ids: list[str] = [sys.intern(str(x)) for x in meta_df["problem_id"].tolist()]
        self.normalized_hashes: list[str] | None = (
            meta_df["normalized_hash"].astype(str).tolist() if load_hashes else None
        )
        del meta_df
        gc.collect()
        self.meta_records: Any = _MetaRecordView(self.labels, self.problem_ids, self.normalized_hashes)
        self.problem_contexts: dict[str, dict[str, Any]] = (
            json.loads(self.contexts_path.read_text(encoding="utf-8"))
            if self.contexts_path.is_file()
            else {}
        )
        self._context_headers: dict[str, str] = {}
        for pid, ctx in self.problem_contexts.items():
            desc, s_in, s_out = summarize_problem_context(
                ctx.get("description", ""),
                ctx.get("sample_input", ""),
                ctx.get("sample_output", ""),
            )
            parts: list[str] = []
            for name, value in (("PROBLEM", desc), ("SAMPLE_INPUT", s_in), ("SAMPLE_OUTPUT", s_out)):
                if value and value.strip():
                    parts.extend((f"<{name}>", value.strip(), f"</{name}>"))
            self._context_headers[pid] = "\n".join(parts)
        self._samples_size: int = self.samples_path.stat().st_size if self.samples_path.is_file() else 0
        self._static_mmap: np.ndarray | None = None
        self._fh: Any = None

    def __len__(self) -> int:
        return len(self.labels)

    @property
    def static_features(self) -> np.ndarray:
        if self._static_mmap is None:
            self._static_mmap = np.load(self.static_path, mmap_mode="r")
        return self._static_mmap

    def _get_fh(self) -> Any:
        if self._fh is None or self._fh.closed:
            self._fh = self.samples_path.open("rb")
        return self._fh

    def close(self) -> None:
        if self._fh is not None and not self._fh.closed:
            self._fh.close()
        self._fh = None

    def get_sample(self, idx: int, *, include_context: bool = True) -> dict[str, Any]:
        fh = self._get_fh()
        fh.seek(int(self.offsets[idx]))
        line = fh.readline()
        rec = json.loads(line.decode("utf-8", errors="replace"))
        if include_context:
            pid = rec.get("problem_id") or ""
            ctx = self.problem_contexts.get(pid)
            if ctx:
                rec["problem_description"] = ctx.get("description", "")
                rec["sample_input"] = ctx.get("sample_input", "")
                rec["sample_output"] = ctx.get("sample_output", "")
                if rec.get("time_limit_ms") is None:
                    rec["time_limit_ms"] = ctx.get("time_limit_ms")
                if rec.get("memory_limit_kb") is None:
                    rec["memory_limit_kb"] = ctx.get("memory_limit_kb")
        return rec

    def get_code(self, idx: int) -> str:
        return str(self.get_sample(idx, include_context=False).get("code") or "")

    def get_approx_byte_length(self, idx: int) -> int:
        start = int(self.offsets[idx])
        end = int(self.offsets[idx + 1]) if idx + 1 < len(self.offsets) else self._samples_size
        return max(0, end - start)

    def get_formatted_text(self, idx: int, *, strip_boilerplate: bool = False) -> str:
        rec = self.get_sample(idx, include_context=False)
        code = rec.get("code") or ""
        if strip_boilerplate:
            cleaned_code = strip_cpp_boilerplate(code) or code.strip()
        else:
            cleaned_code = code.strip()
        parts: list[str] = []
        comp_msg = (rec.get("compiler_message") or "").strip()
        if comp_msg:
            parts.extend(("<COMPILER_MESSAGE>", comp_msg, "</COMPILER_MESSAGE>"))
        header = self._context_headers.get(rec.get("problem_id") or "", "")
        if header:
            parts.append(header)
        parts.extend(("<CODE>", cleaned_code, "</CODE>"))
        return "\n".join(parts)


def _cache_signature(
    dataset_path: Path,
    *,
    label_config: str | None,
    include_rare_labels: bool,
    folder_fraction: float,
    max_per_label: int,
) -> dict[str, Any]:
    return {
        "version": 1,
        "dataset_path": str(dataset_path.resolve()),
        "label_config": label_config or "legacy",
        "include_rare_labels": bool(include_rare_labels),
        "folder_fraction": float(folder_fraction),
        "max_per_label": int(max_per_label),
    }


def is_valid_dataset_cache(
    cache_dir: Path,
    dataset_path: Path,
    *,
    label_config: str | None = None,
    include_rare_labels: bool = False,
    folder_fraction: float = 1.0,
    max_per_label: int = 0,
) -> bool:
    manifest_path = cache_dir / "manifest.json"
    required = (
        manifest_path,
        cache_dir / "samples.jsonl",
        cache_dir / "offsets.npy",
        cache_dir / "meta.parquet",
        cache_dir / "static_features.npy",
    )
    if not all(p.is_file() for p in required):
        return False
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        expected = _cache_signature(
            dataset_path,
            label_config=label_config,
            include_rare_labels=include_rare_labels,
            folder_fraction=folder_fraction,
            max_per_label=max_per_label,
        )
        return all(manifest.get(k) == v for k, v in expected.items())
    except (OSError, ValueError, TypeError):
        return False


def prepare_dataset_cache(
    dataset_path: Path,
    cache_dir: Path,
    *,
    max_per_label: int = 0,
    folder_fraction: float = 1.0,
    folder_batch_size: int = 50,
    seed: int = 42,
    io_workers: int = 8,
    include_rare_labels: bool = False,
    label_config: str | None = None,
    force: bool = False,
    load_hashes: bool = False,
) -> DiskBackedCodeNetDataset:
    """
    Build (or reuse) a disk-backed dataset cache from a Project_CodeNet directory
    (including .rar archives in data/) or a CSV file, using bounded RAM.
    """
    resolved_config = resolve_label_config_name(label_config)
    cache_dir = Path(cache_dir)
    if not force and is_valid_dataset_cache(
        cache_dir,
        dataset_path,
        label_config=resolved_config,
        include_rare_labels=include_rare_labels,
        folder_fraction=folder_fraction,
        max_per_label=max_per_label,
    ):
        print(f"Cache hit | reusing prepared dataset at {cache_dir}", flush=True)
        return DiskBackedCodeNetDataset(cache_dir, load_hashes=load_hashes)
    if (
        not force
        and resolved_config is not None
        and is_valid_dataset_cache(
            cache_dir,
            dataset_path,
            label_config=None,
            include_rare_labels=include_rare_labels,
            folder_fraction=folder_fraction,
            max_per_label=max_per_label,
        )
    ):
        print(
            f"Cache hit (superset legacy cache) | reusing {cache_dir} for label_config='{resolved_config}' without rebuilding",
            flush=True,
        )
        return DiskBackedCodeNetDataset(cache_dir, load_hashes=load_hashes)

    cache_dir.mkdir(parents=True, exist_ok=True)
    raw_jsonl_path = cache_dir / "_raw_stage.jsonl"
    samples_path = cache_dir / "samples.jsonl"
    offsets_path = cache_dir / "offsets.npy"
    meta_path = cache_dir / "meta.parquet"
    contexts_path = cache_dir / "problem_contexts.json"
    static_path = cache_dir / "static_features.npy"
    manifest_path = cache_dir / "manifest.json"

    prob_norm_status: dict[bytes, str] = {}
    contexts: dict[str, dict[str, Any]] = {}
    raw_status_totals: Counter[str] = Counter()
    dropped_corrupt_total = 0
    staged_count = 0

    meta_map: dict[str, dict[str, Any]] = {}
    if CODE_NET_METADATA.is_dir():
        meta_map = load_problem_metadata_map(CODE_NET_METADATA)

    def _ensure_context(pid: str, root: Path | None) -> None:
        if not pid or pid in contexts:
            return
        desc = ""
        s_in = ""
        s_out = ""
        tl_ms: int | None = None
        ml_kb: int | None = None
        if root is not None:
            desc, s_in, s_out = _load_problem_context(root, pid)
        desc_dir = (root / "problem_descriptions") if root is not None else PROBLEM_DESCRIPTIONS
        r_desc, tl_ms, ml_kb = resolve_problem_context(
            pid, descriptions_dir=desc_dir, metadata_map=meta_map
        )
        if not desc and r_desc:
            desc = r_desc
        contexts[pid] = {
            "description": desc,
            "sample_input": s_in,
            "sample_output": s_out,
            "time_limit_ms": tl_ms,
            "memory_limit_kb": ml_kb,
        }

    with raw_jsonl_path.open("wb") as stage_fh:
        if dataset_path.is_file():
            rare_values = set(RARE_STATUS_LABELS.values())
            csv.field_size_limit(min(sys.maxsize, (1 << 31) - 1))
            with dataset_path.open(encoding="utf-8-sig", newline="") as source:
                reader = csv.DictReader(source)
                fieldnames = set(reader.fieldnames or set())
                if "code" not in fieldnames or not ({"label", "raw_status"} & fieldnames):
                    raise ValueError("Dataset CSV must include 'code' and ('label' or 'raw_status') columns")
                for row in reader:
                    raw_code = row.get("code") or ""
                    raw_status = (row.get("raw_status") or "").strip()
                    label = (row.get("label") or "").strip()
                    effective_raw = raw_status or label
                    if effective_raw:
                        raw_status_totals[effective_raw] += 1
                    if resolved_config is not None:
                        target_label = map_verdict_label(effective_raw, label_config=resolved_config)
                        if target_label is None:
                            dropped_corrupt_total += 1
                            continue
                    else:
                        if not include_rare_labels and label in rare_values:
                            continue
                        target_label = label
                    if is_corrupted_code(raw_code):
                        dropped_corrupt_total += 1
                        continue
                    cleaned = clean_cpp_code(raw_code)
                    if not cleaned or not target_label:
                        dropped_corrupt_total += 1
                        continue
                    raw_hash, norm_hash = compute_code_hashes(raw_code, cleaned)
                    pid = (row.get("problem_id") or "").strip()
                    if pid:
                        _ensure_context(pid, None)
                        if pid in contexts:
                            if not contexts[pid]["description"] and (row.get("problem_description") or "").strip():
                                contexts[pid]["description"] = (row.get("problem_description") or "").strip()
                            if not contexts[pid]["sample_input"] and (row.get("sample_input") or "").strip():
                                contexts[pid]["sample_input"] = (row.get("sample_input") or "").strip()
                            if not contexts[pid]["sample_output"] and (row.get("sample_output") or "").strip():
                                contexts[pid]["sample_output"] = (row.get("sample_output") or "").strip()
                        dkey = _digest_key(pid, norm_hash)
                        prev = prob_norm_status.get(dkey)
                        eff_status = raw_status or effective_raw
                        if prev is None:
                            prob_norm_status[dkey] = eff_status
                        elif prev != eff_status:
                            prob_norm_status[dkey] = ""

                    static_feats = safe_extract_static_features(raw_code, cleaned_code=cleaned)
                    record = {
                        "code": cleaned,
                        "label": target_label,
                        "raw_status": raw_status or effective_raw,
                        "compiler_message": (row.get("compiler_message") or "").strip(),
                        "problem_id": pid,
                        "submission_id": (row.get("submission_id") or "").strip(),
                        "raw_hash": raw_hash,
                        "normalized_hash": norm_hash,
                        "static_features": static_feats,
                    }
                    stage_fh.write((json.dumps(record, ensure_ascii=False) + "\n").encode("utf-8"))
                    staged_count += 1
        elif dataset_path.is_dir():
            metadata_dir = dataset_path / "metadata"
            data_dir = dataset_path / "data"
            if not metadata_dir.is_dir() or not data_dir.is_dir():
                raise ValueError(f"Expected CodeNet folders metadata and data under {dataset_path}")

            if resolved_config is not None:
                cfg = load_label_configs()
                allowed_statuses = {
                    k: v
                    for k, v in cfg["configs"][resolved_config]["mapping"].items()
                    if k[0].isupper()
                }
            else:
                allowed_statuses = STATUS_LABELS if include_rare_labels else CORE_STATUS_LABELS

            metadata_files = sorted(metadata_dir.glob("p[0-9][0-9][0-9][0-9][0-9].csv"))
            if not metadata_files:
                raise FileNotFoundError(f"No CodeNet metadata CSV files found in {metadata_dir}")

            rng = random.Random(seed)
            target_folder_count = max(1, round(len(metadata_files) * folder_fraction))
            selected_indices = sorted(rng.sample(range(len(metadata_files)), target_folder_count))
            selected_metadata_files = [metadata_files[index] for index in selected_indices]

            extractor = _find_rar_extractor()
            rar_index = _build_rar_index(data_dir, extractor)
            if rar_index:
                print(
                    f"RAR index | indexed {len(rar_index)} problems from .rar archives in {data_dir}",
                    flush=True,
                )

            print(
                f"Streaming CodeNet | {target_folder_count}/{len(metadata_files)} folders "
                f"({folder_fraction:.0%}) | batch_size={folder_batch_size}",
                flush=True,
            )

            for batch_start in range(0, len(selected_metadata_files), folder_batch_size):
                metadata_batch = selected_metadata_files[batch_start : batch_start + folder_batch_size]
                batch_pids = [p.stem for p in metadata_batch]
                if rar_index:
                    extracted = _extract_missing_problems_from_rar(batch_pids, data_dir, rar_index, extractor)
                    if extracted:
                        print(f"RAR extracted | {extracted} missing problem folders into {data_dir}", flush=True)

                with ThreadPoolExecutor(max_workers=io_workers) as executor:
                    folder_results = executor.map(
                        lambda path: _load_metadata_folder(path, data_dir, allowed_statuses),
                        metadata_batch,
                    )
                    for folder_samples, raw_counts, dropped_count in folder_results:
                        raw_status_totals.update(raw_counts)
                        dropped_corrupt_total += dropped_count
                        for sample in folder_samples:
                            pid = sample["problem_id"]
                            _ensure_context(pid, dataset_path)
                            if pid:
                                dkey = _digest_key(pid, sample["normalized_hash"])
                                prev = prob_norm_status.get(dkey)
                                eff_status = sample["raw_status"]
                                if prev is None:
                                    prob_norm_status[dkey] = eff_status
                                elif prev != eff_status:
                                    prob_norm_status[dkey] = ""
                            static_feats = safe_extract_static_features(
                                sample.get("raw_code") or sample["code"],
                                cleaned_code=sample["code"],
                            )
                            record = {
                                "code": sample["code"],
                                "label": sample["label"],
                                "raw_status": sample["raw_status"],
                                "compiler_message": sample["compiler_message"],
                                "problem_id": pid,
                                "submission_id": sample["submission_id"],
                                "raw_hash": sample["raw_hash"],
                                "normalized_hash": sample["normalized_hash"],
                                "static_features": static_feats,
                            }
                            stage_fh.write((json.dumps(record, ensure_ascii=False) + "\n").encode("utf-8"))
                            staged_count += 1

                processed_folder_count = min(batch_start + len(metadata_batch), target_folder_count)
                print(
                    f"Data staged | {processed_folder_count}/{target_folder_count} folders | "
                    f"staged_samples={staged_count}",
                    flush=True,
                )
        else:
            raise FileNotFoundError(f"Dataset does not exist: {dataset_path}")

    if raw_status_totals:
        _print_distribution("Raw CodeNet C++ metadata distribution", raw_status_totals)
    if dropped_corrupt_total:
        print(f"Filtered out {dropped_corrupt_total} empty/corrupted/excluded samples", flush=True)

    # Pass 2: Streaming deduplication + write final samples.jsonl, offsets.npy, static_features.npy, meta.parquet
    seen_sub_ids: set[str] = set()
    seen_raw_hashes: set[str] = set()
    seen_prob_norm: set[bytes] = set()
    label_counts: Counter[str] = Counter()
    offsets: list[int] = []
    meta_rows: list[tuple[str, str, str, str, str]] = []
    static_rows: list[list[float]] = []

    dropped_dup = 0
    with raw_jsonl_path.open("rb") as in_fh, samples_path.open("wb") as out_fh:
        for raw_line in in_fh:
            rec = json.loads(raw_line.decode("utf-8", errors="replace"))
            sid = rec.get("submission_id", "")
            pid = rec.get("problem_id", "")
            rh = rec["raw_hash"]
            nh = rec["normalized_hash"]
            lbl = rec["label"]

            if sid:
                if sid in seen_sub_ids:
                    dropped_dup += 1
                    continue
                seen_sub_ids.add(sid)
            if pid:
                dkey = _digest_key(pid, nh)
                if prob_norm_status.get(dkey) == "":
                    dropped_dup += 1
                    continue
                if dkey in seen_prob_norm:
                    dropped_dup += 1
                    continue
                seen_prob_norm.add(dkey)
            if rh in seen_raw_hashes:
                dropped_dup += 1
                continue
            seen_raw_hashes.add(rh)

            if max_per_label > 0 and label_counts[lbl] >= max_per_label:
                continue

            static_feats = rec.pop("static_features")
            offset = out_fh.tell()
            out_fh.write((json.dumps(rec, ensure_ascii=False) + "\n").encode("utf-8"))
            offsets.append(offset)
            meta_rows.append((lbl, pid, nh, rh, sid))
            static_rows.append(static_feats)
            label_counts[lbl] += 1

    raw_jsonl_path.unlink(missing_ok=True)
    del prob_norm_status, seen_sub_ids, seen_raw_hashes, seen_prob_norm
    gc.collect()

    np.save(offsets_path, np.asarray(offsets, dtype=np.int64))
    np.save(
        static_path,
        np.asarray(static_rows, dtype=np.float32)
        if static_rows
        else np.empty((0, len(STATIC_FEATURE_NAMES)), dtype=np.float32),
    )
    meta_df = pd.DataFrame(
        meta_rows,
        columns=["label", "problem_id", "normalized_hash", "raw_hash", "submission_id"],
    )
    meta_df.to_parquet(meta_path, index=False)
    contexts_path.write_text(json.dumps(contexts, ensure_ascii=False), encoding="utf-8")

    manifest = {
        **_cache_signature(
            dataset_path,
            label_config=resolved_config,
            include_rare_labels=include_rare_labels,
            folder_fraction=folder_fraction,
            max_per_label=max_per_label,
        ),
        "num_samples": len(meta_rows),
        "classes": sorted(label_counts),
        "label_counts": dict(sorted(label_counts.items())),
    }
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    if dropped_dup:
        print(f"Deduplication | kept={len(meta_rows)} | dropped={dropped_dup}", flush=True)
    _print_distribution("Prepared cached dataset distribution", label_counts)
    print(f"Saved disk cache to {cache_dir} ({len(meta_rows)} samples)", flush=True)
    return DiskBackedCodeNetDataset(cache_dir, load_hashes=load_hashes)
