from __future__ import annotations

import csv
import math
import random
import sys
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.model_selection import GroupShuffleSplit, train_test_split

from app.services.code_preprocessing import (
    clean_cpp_code,
    strip_cpp_boilerplate,
    summarize_problem_context,
)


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
            samples.append(
                {
                    "code": cleaned_code,
                    "raw_code": raw_code,
                    "label": label,
                    "compiler_message": "",
                    "problem_id": problem_id,
                    "submission_id": submission_id,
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
) -> list[dict[str, str]]:
    """Load CSV examples or sample balanced C++ submissions directly from CodeNet."""
    if dataset_path.is_file():
        return _load_csv(dataset_path, include_rare_labels=include_rare_labels)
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
    if examples:
        _print_distribution("Loaded sampled distribution", Counter(s["label"] for s in examples))
    print(f"CodeNet | loaded {len(examples)} samples from {dataset_path}", flush=True)
    return examples


def _load_csv(dataset_path: Path, include_rare_labels: bool = False) -> list[dict[str, str]]:
    examples: list[dict[str, str]] = []
    raw_counts: Counter[str] = Counter()
    dropped = 0
    rare_values = set(RARE_STATUS_LABELS.values())
    csv.field_size_limit(min(sys.maxsize, (1 << 31) - 1))
    with dataset_path.open(encoding="utf-8-sig", newline="") as source:
        reader = csv.DictReader(source)
        if not {"code", "label"}.issubset(reader.fieldnames or set()):
            raise ValueError("Dataset CSV must include 'code' and 'label' columns")
        for row in reader:
            raw_code = row.get("code") or ""
            label = (row.get("label") or "").strip()
            if label:
                raw_counts[label] += 1
            if not include_rare_labels and label in rare_values:
                continue
            cleaned = clean_cpp_code(raw_code)
            if cleaned and label:
                item = dict(row)
                item["raw_code"] = raw_code
                item["code"] = cleaned
                examples.append(item)
            else:
                dropped += 1
    if raw_counts:
        _print_distribution("Raw CSV label distribution", raw_counts)
    if dropped:
        print(f"Filtered out {dropped} empty/corrupted/rare rows from CSV", flush=True)
    return examples


def split_dataset_indices(
    examples: list[dict[str, Any]],
    val_size: float = 0.1,
    test_size: float = 0.2,
    seed: int = 42,
) -> tuple[list[int], list[int], list[int], str]:
    """Split into train/val/test using GroupShuffleSplit by problem_id when available, else stratified."""
    labels = [sample["label"] for sample in examples]
    classes = set(labels)
    groups = [sample.get("problem_id", "") for sample in examples]
    all_indices = np.arange(len(examples))

    if all(groups) and len(set(groups)) >= 3:
        for try_seed in range(seed, seed + 30):
            gss_test = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=try_seed)
            train_val_idx, test_idx = next(gss_test.split(examples, labels, groups))
            if {labels[i] for i in test_idx} != classes:
                continue
            if {labels[i] for i in train_val_idx} != classes:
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
                return train_idx.tolist(), val_idx.tolist(), test_idx.tolist(), "problem-disjoint"

    # Stratified fallback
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
    return train_idx.tolist(), val_idx.tolist(), test_idx.tolist(), "stratified"


def balance_train_indices(
    train_indices: list[int],
    examples: list[dict[str, Any]],
    seed: int = 42,
    max_ratio: float = 2.0,
) -> list[int]:
    """Balance training indices by capping majority classes and oversampling minority classes."""
    rng = random.Random(seed)
    by_label: dict[str, list[int]] = defaultdict(list)
    for idx in train_indices:
        by_label[examples[idx]["label"]].append(idx)

    counts = sorted(len(v) for v in by_label.values())
    if not counts:
        return train_indices
    median_count = counts[len(counts) // 2]
    target_min = max(1, median_count)
    target_max = max(target_min, int(median_count * max_ratio))

    balanced: list[int] = []
    for label in sorted(by_label):
        bucket = by_label[label].copy()
        rng.shuffle(bucket)
        if len(bucket) > target_max:
            bucket = bucket[:target_max]
        elif len(bucket) < target_min:
            needed = target_min - len(bucket)
            bucket.extend(rng.choices(bucket, k=needed))
        balanced.extend(bucket)
    rng.shuffle(balanced)
    return balanced
