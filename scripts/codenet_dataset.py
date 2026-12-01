from __future__ import annotations

import csv
import hashlib
import json
import logging
import math
import random
import re
import sys
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.model_selection import GroupShuffleSplit, StratifiedGroupKFold, train_test_split

from app.services.code_preprocessing import (
    CPP_TOKEN_PATTERN,
    clean_cpp_code,
    is_corrupted_code,
    strip_cpp_boilerplate,
    summarize_problem_context,
)

LOGGER = logging.getLogger(__name__)
PROJECT_ROOT = Path(__file__).resolve().parents[1]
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
        f"Unknown label_config '{label_config}'. Expected one of: config_a (binary), config_b (three_class), legacy."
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


def split_dataset_indices(
    examples: list[dict[str, Any]],
    val_size: float = 0.15,
    test_size: float = 0.15,
    seed: int = 42,
    eval_mode: str = "unseen_problem",
) -> tuple[list[int], list[int], list[int], str]:
    """
    Split into train/val/test according to eval_mode:
      - 'unseen_problem': Problem IDs are strictly disjoint across train/val/test ('problem-disjoint').
      - 'known_problem': Problem IDs may overlap, but submission_id and normalized code hashes are disjoint ('known-problem').
    """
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
