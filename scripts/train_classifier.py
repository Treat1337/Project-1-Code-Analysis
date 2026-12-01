from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any

import joblib
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
for stream in (sys.stdout, sys.stderr):
    if hasattr(stream, "reconfigure"):
        stream.reconfigure(encoding="utf-8", errors="replace")
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.services.classifier import build_classifier_pipeline
from scripts.codenet_dataset import (
    VALID_BALANCE_STRATEGIES,
    VALID_EVAL_MODES,
    balance_train_indices,
    compute_label_distribution,
    format_model_text,
    load_examples as load_dataset_examples,
    resolve_label_config_name,
    split_dataset_indices,
    summarize_split,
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


def _to_text(sample: dict[str, str]) -> str:
    return format_model_text(
        sample["code"],
        sample.get("compiler_message", ""),
        sample.get("problem_description", ""),
        sample.get("sample_input", ""),
        sample.get("sample_output", ""),
    )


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
    args = parser.parse_args()
    if not args.dataset.is_file() and not args.dataset.is_dir():
        parser.error(f"Dataset not found: {args.dataset}")

    resolved_config = resolve_label_config_name(args.label_config)
    examples = load_examples(
        args.dataset,
        args.folder_fraction,
        args.folder_batch_size,
        args.io_workers,
        args.max_per_label,
        include_rare_labels=args.include_rare_labels,
        label_config=resolved_config,
    )
    counts = Counter(sample["label"] for sample in examples)
    if len(counts) < 2 or min(counts.values(), default=0) < 3:
        parser.error("Dataset needs at least 2 labels and at least 3 samples per label.")

    raw_train_idx, val_idx, test_idx, split_name = split_dataset_indices(
        examples,
        val_size=args.val_size,
        test_size=args.test_size,
        seed=args.seed,
        eval_mode=args.eval_mode,
    )
    dist_before = compute_label_distribution(raw_train_idx, examples)
    train_idx = balance_train_indices(
        raw_train_idx, examples, seed=args.seed, strategy=args.balance_strategy
    )
    dist_after = compute_label_distribution(train_idx, examples)
    split_summary = summarize_split(examples, raw_train_idx, val_idx, test_idx, split_name)

    train_x = [_to_text(examples[i]) for i in train_idx]
    train_y = [examples[i]["label"] for i in train_idx]
    val_x = [_to_text(examples[i]) for i in val_idx]
    val_y = [examples[i]["label"] for i in val_idx]
    test_x = [_to_text(examples[i]) for i in test_idx]
    test_y = [examples[i]["label"] for i in test_idx]

    print(
        f"===== Model: Token TF-IDF (1,3) + Static C++ Metrics + Logistic Regression =====\n"
        f"Config={resolved_config or 'legacy'} | Eval={args.eval_mode} ({split_name}) | "
        f"Balance={args.balance_strategy} | train={len(train_x)} (from {len(raw_train_idx)}) | "
        f"val={len(val_x)} | test={len(test_x)} | {len(counts)} labels",
        flush=True,
    )
    class_weight = "balanced" if args.balance_strategy == "class_weight" else None
    model = build_classifier_pipeline(class_weight=class_weight)
    model.fit(train_x, train_y)

    val_preds = model.predict(val_x)
    val_acc = accuracy_score(val_y, val_preds)
    val_f1 = f1_score(val_y, val_preds, average="macro", zero_division=0)
    print(f"Classifier | val_accuracy={val_acc:.4f} | val_macro_f1={val_f1:.4f}", flush=True)

    predictions = model.predict(test_x)
    label_order = sorted(counts)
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

    print(
        f"\n[CLASSIFIER] Test Accuracy={acc:.4f} | Macro-P={macro_prec:.4f} | "
        f"Macro-R={macro_rec:.4f} | Macro-F1={macro_f1:.4f}",
        flush=True,
    )
    print(f"[CLASSIFIER] Confusion Matrix (labels={label_order}):", flush=True)
    print(cm, flush=True)
    print(f"[CLASSIFIER] Classification Report:\n{cls_report_text}", flush=True)

    report: dict[str, Any] = {
        "model": "tfidf_static_logistic_regression",
        "dataset": str(args.dataset),
        "label_config": resolved_config or "legacy",
        "eval_mode": args.eval_mode,
        "balance_strategy": args.balance_strategy,
        "sample_count": len(examples),
        "train_count": len(train_x),
        "raw_train_count": len(raw_train_idx),
        "val_count": len(val_x),
        "test_count": len(test_x),
        "split": split_name,
        "split_summary": split_summary,
        "distribution_before_sampling": dist_before,
        "distribution_after_sampling": dist_after,
        "labels": label_order,
        "val_accuracy": round(val_acc, 4),
        "val_macro_f1": round(val_f1, 4),
        "accuracy": acc,
        "macro_precision": macro_prec,
        "macro_recall": macro_rec,
        "macro_f1": macro_f1,
        "confusion_matrix": cm.tolist(),
        "classification_report": cls_report_dict,
    }

    args.output_dir.mkdir(parents=True, exist_ok=True)
    model_path = args.output_dir / "model.joblib"
    report_path = args.output_dir / "metrics.json"
    joblib.dump(model, model_path)
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Saved model: {model_path}", flush=True)
    print(f"Saved metrics: {report_path}", flush=True)


if __name__ == "__main__":
    try:
        main()
    except (OSError, csv.Error, ValueError) as exc:
        print(f"Classifier training failed: {exc}", file=sys.stderr)
        raise SystemExit(1) from exc
