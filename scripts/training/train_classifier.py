from __future__ import annotations

import argparse
import csv
import gc
import json
import random
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Iterator, Sequence

import joblib
import numpy as np
import scipy.sparse as sp
from sklearn.feature_extraction.text import HashingVectorizer
from sklearn.linear_model import SGDClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.utils.class_weight import compute_class_weight

PROJECT_ROOT = Path(__file__).resolve().parents[2]
for stream in (sys.stdout, sys.stderr):
    if hasattr(stream, "reconfigure"):
        stream.reconfigure(encoding="utf-8", errors="replace")
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.services.classifier import CppStaticMetricsExtractor, build_classifier_pipeline
from app.services.code_preprocessing import CPP_TOKEN_PATTERN, extract_cpp_static_features
from scripts.data_prep.codenet_dataset import (
    DiskBackedCodeNetDataset,
    VALID_BALANCE_STRATEGIES,
    VALID_EVAL_MODES,
    balance_train_indices,
    compute_label_distribution,
    filter_indices_by_label_config,
    format_model_text,
    load_examples as load_dataset_examples,
    prepare_dataset_cache,
    resolve_label_config_name,
    split_dataset_indices,
    summarize_split,
)
from scripts.evaluation.evaluation_utils import (
    build_confused_pair_report,
    check_low_recall_warnings,
    compute_inv_sqrt_class_weights,
    compute_prediction_distribution,
)


def load_examples(
    dataset_path: Path,
    folder_fraction: float = 1.0,
    folder_batch_size: int = 50,
    io_workers: int = 8,
    max_per_label: int = 0,
    include_rare_labels: bool = False,
    label_config: str | None = None,
) -> list[dict[str, str]]:
    examples = [
        {
            "code": (row.get("code") or "").strip(),
            "raw_code": (row.get("raw_code") or row.get("code") or ""),
            "label": (row.get("label") or "").strip(),
            "raw_status": (row.get("raw_status") or row.get("label") or "").strip(),
            "compiler_message": (row.get("compiler_message") or "").strip(),
            "problem_id": (row.get("problem_id") or "").strip(),
            "submission_id": (row.get("submission_id") or "").strip(),
            "raw_hash": (row.get("raw_hash") or "").strip(),
            "normalized_hash": (row.get("normalized_hash") or "").strip(),
            "problem_description": (row.get("problem_description") or "").strip(),
            "sample_input": (row.get("sample_input") or "").strip(),
            "sample_output": (row.get("sample_output") or "").strip(),
        }
        for row in load_dataset_examples(
            dataset_path,
            max_per_label=max_per_label,
            folder_fraction=folder_fraction,
            folder_batch_size=folder_batch_size,
            seed=42,
            io_workers=io_workers,
            include_rare_labels=include_rare_labels,
            label_config=label_config,
        )
        if (row.get("code") or "").strip() and (row.get("label") or "").strip()
    ]
    print(f"Classifier | valid cleaned samples: {len(examples)}", flush=True)
    return examples


class LazyTextSequence(Sequence[str]):
    """Re-iterable lazy sequence that streams formatted texts from DiskBackedCodeNetDataset."""

    def __init__(self, disk_dataset: DiskBackedCodeNetDataset, indices: Sequence[int]) -> None:
        self.disk_dataset = disk_dataset
        self.indices = list(indices)

    def __len__(self) -> int:
        return len(self.indices)

    def __iter__(self) -> Iterator[str]:
        for idx in self.indices:
            yield self.disk_dataset.get_formatted_text(idx)

    def __getitem__(self, item: int | slice) -> Any:
        if isinstance(item, slice):
            return [self.disk_dataset.get_formatted_text(i) for i in self.indices[item]]
        return self.disk_dataset.get_formatted_text(self.indices[item])


def _to_text(sample: dict[str, str]) -> str:
    return format_model_text(
        sample["code"],
        sample.get("compiler_message", ""),
        sample.get("problem_description", ""),
        sample.get("sample_input", ""),
        sample.get("sample_output", ""),
    )


def _stratified_sample_indices(
    indices: list[int],
    examples: list[dict[str, Any]],
    max_samples: int,
    seed: int,
) -> tuple[list[int], dict[str, int], dict[str, int]]:
    """Deterministically subsample indices while preserving label proportions and rare labels."""
    before_dist = compute_label_distribution(indices, examples)
    if max_samples <= 0 or len(indices) <= max_samples:
        return list(indices), before_dist, before_dist

    by_label: dict[str, list[int]] = {}
    for idx in indices:
        lbl = examples[idx]["label"]
        by_label.setdefault(lbl, []).append(idx)

    total = len(indices)
    quotas: dict[str, int] = {}
    for lbl, bucket in by_label.items():
        min_keep = min(len(bucket), 2)
        prop = int(round(len(bucket) / total * max_samples))
        quotas[lbl] = max(min_keep, min(len(bucket), prop))

    diff = sum(quotas.values()) - max_samples
    if diff > 0:
        for lbl in sorted(quotas, key=lambda k: quotas[k], reverse=True):
            if diff <= 0:
                break
            min_keep = min(len(by_label[lbl]), 2)
            reducible = max(0, quotas[lbl] - min_keep)
            take = min(diff, reducible)
            quotas[lbl] -= take
            diff -= take
    elif diff < 0:
        need = -diff
        for lbl in sorted(quotas, key=lambda k: len(by_label[k]) - quotas[k], reverse=True):
            if need <= 0:
                break
            room = len(by_label[lbl]) - quotas[lbl]
            add = min(need, room)
            quotas[lbl] += add
            need -= add

    rng = random.Random(seed)
    selected: list[int] = []
    for lbl in sorted(by_label):
        bucket = by_label[lbl]
        q = quotas[lbl]
        if q >= len(bucket):
            selected.extend(bucket)
        else:
            selected.extend(rng.sample(bucket, q))
    selected.sort()
    after_dist = compute_label_distribution(selected, examples)
    return selected, before_dist, after_dist


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train Token TF-IDF + Static C++ Metrics + Logistic Regression classifier."
    )
    parser.add_argument("--dataset", type=Path, default=PROJECT_ROOT / "Dataset" / "codenet_verdicts.csv")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=PROJECT_ROOT / "artifacts" / "code-models" / "classifier",
    )
    parser.add_argument("--label-config", default=None, help="config_a (binary), config_b (three_class), or legacy")
    parser.add_argument("--eval-mode", choices=list(VALID_EVAL_MODES), default="unseen_problem")
    parser.add_argument("--balance-strategy", choices=list(VALID_BALANCE_STRATEGIES), default="none")
    parser.add_argument("--val-size", type=float, default=0.15)
    parser.add_argument("--test-size", type=float, default=0.15)
    parser.add_argument("--folder-fraction", type=float, default=1.0)
    parser.add_argument("--folder-batch-size", type=int, default=50)
    parser.add_argument("--io-workers", type=int, default=8)
    parser.add_argument(
        "--max-per-label",
        type=int,
        default=0,
        help="Maximum samples per label for a CodeNet directory; 0 means no cap",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--include-rare-labels",
        action="store_true",
        help="Include ultra-rare verdicts (MLE, Presentation Error, Output Limit Exceeded) in legacy mode",
    )
    parser.add_argument(
        "--cache-dir",
        type=Path,
        default=None,
        help="Optional directory for shared disk-backed dataset cache",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-train even if metrics.json and model.joblib already exist",
    )
    parser.add_argument(
        "--chunk-size",
        type=int,
        default=50000,
        help="Number of samples per chunk for streaming partial_fit training (default: 50000)",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=2,
        help="Number of passes over chunks for SGDClassifier partial_fit (default: 2)",
    )
    parser.add_argument(
        "--max-train-samples",
        type=int,
        default=0,
        help="Optional stratified cap on train split indices after splitting (preserves val/test splits).",
    )
    parser.add_argument(
        "--max-val-samples",
        type=int,
        default=0,
        help="Optional stratified cap on val split indices after splitting (preserves test split).",
    )
    parser.add_argument(
        "--time-budget-sec",
        type=float,
        default=0.0,
        help="Optional wall-clock budget in seconds for this model (0 means unlimited)",
    )
    args = parser.parse_args()
    if not args.dataset.is_file() and not args.dataset.is_dir():
        parser.error(f"Dataset not found: {args.dataset}")
    if args.chunk_size < 1:
        parser.error("--chunk-size must be positive")

    model_path = args.output_dir / "model.joblib"
    report_path = args.output_dir / "metrics.json"
    if not args.force and model_path.is_file() and report_path.is_file():
        print(f"Classifier | skipping (already completed): {report_path}", flush=True)
        return

    resolved_config = resolve_label_config_name(args.label_config)
    use_disk_cache = args.cache_dir is not None or args.dataset.is_dir()
    disk_dataset: DiskBackedCodeNetDataset | None = None
    examples: list[dict[str, Any]]

    if use_disk_cache:
        cache_dir = args.cache_dir or (args.output_dir.parent / "dataset_cache")
        disk_dataset = prepare_dataset_cache(
            args.dataset,
            cache_dir,
            max_per_label=args.max_per_label,
            folder_fraction=args.folder_fraction,
            folder_batch_size=args.folder_batch_size,
            seed=args.seed,
            io_workers=args.io_workers,
            include_rare_labels=args.include_rare_labels,
            label_config=resolved_config,
            load_hashes=(args.eval_mode == "known_problem"),
        )
        examples = disk_dataset.meta_records
    else:
        examples = load_examples(
            args.dataset,
            args.folder_fraction,
            args.folder_batch_size,
            args.io_workers,
            args.max_per_label,
            include_rare_labels=args.include_rare_labels,
            label_config=resolved_config,
            load_hashes=(args.eval_mode == "known_problem"),
        )

    import time as _time
    train_wall_start = _time.perf_counter()

    kept_indices, label_order, label_filter_stats = filter_indices_by_label_config(
        examples, label_config=resolved_config
    )
    kept_counts = label_filter_stats.get("distribution", {})
    if len(kept_counts) < 2 or min(kept_counts.values(), default=0) < 2:
        if disk_dataset is not None:
            disk_dataset.close()
        parser.error(
            f"Filtered dataset needs at least 2 labels with >=2 samples each. Got: {kept_counts}"
        )
    if resolved_config:
        print(
            f"Classifier | label_config='{resolved_config}' kept {len(kept_indices)}/{len(examples)} "
            f"samples | dropped={label_filter_stats.get('dropped_by_label', {})}",
            flush=True,
        )

    raw_train_idx, val_idx, test_idx, split_name = split_dataset_indices(
        examples,
        val_size=args.val_size,
        test_size=args.test_size,
        seed=args.seed,
        eval_mode=args.eval_mode,
        subset_indices=kept_indices,
    )
    stratified_meta: dict[str, Any] = {}
    if args.max_train_samples > 0 and len(raw_train_idx) > args.max_train_samples:
        raw_train_idx, tr_before, tr_after = _stratified_sample_indices(
            raw_train_idx, examples, args.max_train_samples, args.seed
        )
        stratified_meta["train_sampling"] = {
            "target_max": args.max_train_samples,
            "seed": args.seed,
            "before": tr_before,
            "after": tr_after,
            "selected_count": len(raw_train_idx),
        }
        print(
            f"Classifier | stratified train sampling: {sum(tr_before.values())} -> {len(raw_train_idx)} "
            f"(before={tr_before}, after={tr_after})",
            flush=True,
        )
    if args.max_val_samples > 0 and len(val_idx) > args.max_val_samples:
        val_idx, val_before, val_after = _stratified_sample_indices(
            val_idx, examples, args.max_val_samples, args.seed + 1
        )
        stratified_meta["val_sampling"] = {
            "target_max": args.max_val_samples,
            "seed": args.seed + 1,
            "before": val_before,
            "after": val_after,
            "selected_count": len(val_idx),
        }
        print(
            f"Classifier | stratified val sampling: {sum(val_before.values())} -> {len(val_idx)} "
            f"(before={val_before}, after={val_after})",
            flush=True,
        )
    dist_before = compute_label_distribution(raw_train_idx, examples)
    train_idx = balance_train_indices(
        raw_train_idx, examples, seed=args.seed, strategy=args.balance_strategy
    )
    dist_after = compute_label_distribution(train_idx, examples)
    split_summary = summarize_split(examples, raw_train_idx, val_idx, test_idx, split_name)

    chunk_size = max(1, int(args.chunk_size))
    use_chunked = disk_dataset is not None or len(train_idx) > chunk_size

    print(
        f"===== Model: Token Hashing/TF-IDF + Static C++ Metrics + Logistic Regression (Chunked={use_chunked}) =====\n"
        f"Config={resolved_config or 'legacy'} | Eval={args.eval_mode} ({split_name}) | "
        f"Balance={args.balance_strategy} | train={len(train_idx)} (from {len(raw_train_idx)}) | "
        f"val={len(val_idx)} | test={len(test_idx)} | {len(label_order)} labels | chunk_size={chunk_size}",
        flush=True,
    )

    if use_chunked:
        vectorizer = HashingVectorizer(
            token_pattern=CPP_TOKEN_PATTERN,
            ngram_range=(1, 3),
            n_features=65536,
            lowercase=False,
            alternate_sign=False,
            norm="l2",
        )
        scaler = StandardScaler()

        def _get_chunk_texts(idxs: list[int]) -> list[str]:
            if disk_dataset is not None:
                return [disk_dataset.get_formatted_text(i) for i in idxs]
            return [_to_text(examples[i]) for i in idxs]

        def _get_chunk_static(idxs: list[int]) -> np.ndarray:
            if disk_dataset is not None:
                return np.asarray(disk_dataset.static_features[idxs], dtype=np.float64)
            return np.asarray(
                [extract_cpp_static_features(examples[i]["code"]) for i in idxs],
                dtype=np.float64,
            )

        # Pass 1: fit StandardScaler on static features chunk-by-chunk
        for start in range(0, len(train_idx), chunk_size):
            c_idx = train_idx[start : start + chunk_size]
            c_static = _get_chunk_static(c_idx)
            scaler.partial_fit(c_static)
            del c_static
            gc.collect()

        class_weight_map: dict[str, float] | None = None
        if args.balance_strategy == "class_weight":
            train_y_all = [examples[i]["label"] for i in train_idx]
            class_weight_map = compute_inv_sqrt_class_weights(train_y_all, label_order)
            print(f"Classifier | inv_sqrt class_weights (mean=1.0): { {k: round(v, 4) for k, v in class_weight_map.items()} }", flush=True)
            del train_y_all
            gc.collect()

        clf = SGDClassifier(
            loss="log_loss",
            alpha=1e-5,
            max_iter=1,
            tol=None,
            random_state=args.seed,
        )
        total_chunks = max(1, (len(train_idx) + chunk_size - 1) // chunk_size)
        for epoch_idx in range(1, max(1, args.epochs) + 1):
            for chunk_num, start in enumerate(range(0, len(train_idx), chunk_size), start=1):
                c_idx = train_idx[start : start + chunk_size]
                c_texts = _get_chunk_texts(c_idx)
                c_tfidf = vectorizer.transform(c_texts)
                c_static = scaler.transform(_get_chunk_static(c_idx))
                X_chunk = sp.hstack([c_tfidf, sp.csr_matrix(c_static)], format="csr")
                y_chunk = [examples[i]["label"] for i in c_idx]
                sw_chunk = (
                    np.array([class_weight_map[lbl] for lbl in y_chunk], dtype=np.float64)
                    if class_weight_map is not None
                    else None
                )
                clf.partial_fit(X_chunk, y_chunk, classes=label_order, sample_weight=sw_chunk)
                del c_texts, c_tfidf, c_static, X_chunk, y_chunk, sw_chunk
                gc.collect()
                if chunk_num % max(1, total_chunks // 10) == 0 or chunk_num == total_chunks:
                    print(
                        f"Classifier | epoch {epoch_idx}/{max(1, args.epochs)} | "
                        f"chunk {chunk_num}/{total_chunks}",
                        flush=True,
                    )

        def _predict_chunked(idxs: list[int]) -> list[str]:
            preds: list[str] = []
            for start in range(0, len(idxs), chunk_size):
                c_idx = idxs[start : start + chunk_size]
                c_texts = _get_chunk_texts(c_idx)
                c_tfidf = vectorizer.transform(c_texts)
                c_static = scaler.transform(_get_chunk_static(c_idx))
                X_chunk = sp.hstack([c_tfidf, sp.csr_matrix(c_static)], format="csr")
                preds.extend(clf.predict(X_chunk).tolist())
                del c_texts, c_tfidf, c_static, X_chunk
                gc.collect()
            return preds

        val_y = [examples[i]["label"] for i in val_idx]
        val_preds = _predict_chunked(val_idx)
        val_acc = accuracy_score(val_y, val_preds)
        val_f1 = f1_score(val_y, val_preds, average="macro", zero_division=0)
        print(f"Classifier | val_accuracy={val_acc:.4f} | val_macro_f1={val_f1:.4f}", flush=True)

        test_y = [examples[i]["label"] for i in test_idx]
        predictions = _predict_chunked(test_idx)

        model = Pipeline(
            [
                (
                    "features",
                    FeatureUnion(
                        [
                            ("tfidf", vectorizer),
                            (
                                "static_metrics",
                                Pipeline(
                                    [
                                        ("extract", CppStaticMetricsExtractor()),
                                        ("scale", scaler),
                                    ]
                                ),
                            ),
                        ]
                    ),
                ),
                ("classifier", clf),
            ]
        )
    else:
        train_x = [_to_text(examples[i]) for i in train_idx]
        val_x = [_to_text(examples[i]) for i in val_idx]
        test_x = [_to_text(examples[i]) for i in test_idx]
        train_y = [examples[i]["label"] for i in train_idx]
        val_y = [examples[i]["label"] for i in val_idx]
        test_y = [examples[i]["label"] for i in test_idx]

        class_weight = "balanced" if args.balance_strategy == "class_weight" else None
        model = build_classifier_pipeline(class_weight=class_weight)
        model.fit(train_x, train_y)

        val_preds = model.predict(val_x)
        val_acc = accuracy_score(val_y, val_preds)
        val_f1 = f1_score(val_y, val_preds, average="macro", zero_division=0)
        print(f"Classifier | val_accuracy={val_acc:.4f} | val_macro_f1={val_f1:.4f}", flush=True)

        predictions = model.predict(test_x)
        del train_x, val_x, test_x
        gc.collect()

    cm = confusion_matrix(test_y, predictions, labels=label_order)
    cls_report_text = classification_report(
        test_y, predictions, labels=label_order, digits=4, zero_division=0
    )
    cls_report_dict = classification_report(
        test_y, predictions, labels=label_order, output_dict=True, zero_division=0
    )
    acc = round(accuracy_score(test_y, predictions), 4)
    macro_prec = round(precision_score(test_y, predictions, labels=label_order, average="macro", zero_division=0), 4)
    macro_rec = round(recall_score(test_y, predictions, labels=label_order, average="macro", zero_division=0), 4)
    macro_f1 = round(f1_score(test_y, predictions, labels=label_order, average="macro", zero_division=0), 4)
    weighted_f1 = round(f1_score(test_y, predictions, labels=label_order, average="weighted", zero_division=0), 4)
    confused_pairs = build_confused_pair_report(cm, label_order)
    pred_dist = compute_prediction_distribution(predictions, label_order)
    low_recall_warnings = check_low_recall_warnings(cls_report_dict, label_order)
    training_time_sec = round(_time.perf_counter() - train_wall_start, 3)

    print(
        f"\n[CLASSIFIER] Test Accuracy={acc:.4f} | Macro-P={macro_prec:.4f} | "
        f"Macro-R={macro_rec:.4f} | Macro-F1={macro_f1:.4f} | Weighted-F1={weighted_f1:.4f} | "
        f"time={training_time_sec:.1f}s",
        flush=True,
    )
    if low_recall_warnings:
        for w in low_recall_warnings:
            print(f"[CLASSIFIER] {w}", flush=True)
    print(f"[CLASSIFIER] Confusion Matrix (labels={label_order}):", flush=True)
    print(cm, flush=True)
    print(f"[CLASSIFIER] Prediction distribution: {pred_dist}", flush=True)
    print(f"[CLASSIFIER] Classification Report:\n{cls_report_text}", flush=True)

    report: dict[str, Any] = {
        "model": "hashing_static_sgd_classifier" if use_chunked else "tfidf_static_logistic_regression",
        "dataset": str(args.dataset),
        "label_config": resolved_config or "legacy",
        "label_filter_stats": label_filter_stats,
        "eval_mode": args.eval_mode,
        "balance_strategy": args.balance_strategy,
        "class_weight_formula": "inv_sqrt_freq_mean1" if args.balance_strategy == "class_weight" else "none",
        "class_weights": {k: round(v, 6) for k, v in class_weight_map.items()} if (use_chunked and class_weight_map) else None,
        "sample_count": len(kept_indices),
        "train_count": len(train_idx),
        "raw_train_count": len(raw_train_idx),
        "val_count": len(val_idx),
        "test_count": len(test_idx),
        "split": split_name,
        "split_summary": split_summary,
        "stratified_sampling": stratified_meta if stratified_meta else None,
        "distribution_before_sampling": dist_before,
        "distribution_after_sampling": dist_after,
        "prediction_distribution": pred_dist,
        "low_recall_warnings": low_recall_warnings,
        "labels": label_order,
        "epochs_completed": int(args.epochs),
        "training_time_sec": training_time_sec,
        "val_accuracy": round(val_acc, 4),
        "val_macro_f1": round(val_f1, 4),
        "accuracy": acc,
        "macro_precision": macro_prec,
        "macro_recall": macro_rec,
        "macro_f1": macro_f1,
        "weighted_f1": weighted_f1,
        "confusion_matrix": cm.tolist(),
        "confused_pairs": confused_pairs,
        "classification_report": cls_report_dict,
    }

    args.output_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, model_path)
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Saved model: {model_path}", flush=True)
    print(f"Saved metrics: {report_path}", flush=True)
    if disk_dataset is not None:
        disk_dataset.close()
    del model
    gc.collect()


if __name__ == "__main__":
    try:
        main()
    except (OSError, csv.Error, ValueError) as exc:
        print(f"Classifier training failed: {exc}", file=sys.stderr)
        raise SystemExit(1) from exc
