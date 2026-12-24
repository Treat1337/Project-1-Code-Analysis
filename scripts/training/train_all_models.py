from __future__ import annotations

import argparse
import gc
import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
for stream in (sys.stdout, sys.stderr):
    if hasattr(stream, "reconfigure"):
        stream.reconfigure(encoding="utf-8", errors="replace")

from scripts.data_prep.codenet_dataset import prepare_dataset_cache, resolve_label_config_name
from scripts.training.training_budget import (
    DEFAULT_RESERVE_SEC,
    DEFAULT_TOTAL_BUDGET_SEC,
    TrainingBudgetManager,
)
MODELS = [
    ("TF-IDF + Logistic Regression", "train_classifier.py"),
    ("CodeBERT", "train_codebert.py"),
    ("ASTNN", "train_astnn.py"),
]
DEFAULT_DATASETS = (
    PROJECT_ROOT / "Dataset" / "Project_CodeNet",
    PROJECT_ROOT / "Dataset" / "codenet_verdicts_50pct_compiler.csv",
    PROJECT_ROOT / "Dataset" / "codenet_verdicts_50pct.csv",
    PROJECT_ROOT / "Dataset" / "codenet_verdicts_compiler.csv",
    PROJECT_ROOT / "Dataset" / "codenet_verdicts.csv",
)
ML_DEPENDENCIES = {
    "torch": "torch",
    "transformers": "transformers",
    "tree-sitter": "tree_sitter",
    "tree-sitter-cpp": "tree_sitter_cpp",
    "pyarrow": "pyarrow",
    "pandas": "pandas",
}


def _cleanup_resources(device_name: str) -> None:
    gc.collect()
    if device_name == "cuda":
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def missing_ml_dependencies() -> list[str]:
    return [
        package
        for package, module in ML_DEPENDENCIES.items()
        if importlib.util.find_spec(module) is None
    ]


def default_dataset() -> Path:
    for dataset_path in DEFAULT_DATASETS:
        if dataset_path.is_file() or dataset_path.is_dir():
            return dataset_path
    return DEFAULT_DATASETS[0]


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Train all trainable code models sequentially on the GPU."
    )
    parser.add_argument(
        "--dataset",
        type=Path,
        default=None,
        help="CSV or Project_CodeNet directory; defaults to the directory when available",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=PROJECT_ROOT / "artifacts" / "code-models",
    )
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--max-length", type=int, default=512)
    parser.add_argument(
        "--device",
        choices=["cuda", "cpu"],
        default="cuda",
        help="Training device; defaults to CUDA",
    )
    parser.add_argument(
        "--folder-fraction",
        type=float,
        default=1.0,
        help="Fraction of Project_CodeNet metadata folders to use (default: 1.0)",
    )
    parser.add_argument(
        "--folder-batch-size",
        type=int,
        default=50,
        help="Number of folders loaded and reported per batch (default: 50)",
    )
    parser.add_argument(
        "--io-workers",
        type=int,
        default=8,
        help="Parallel workers for reading metadata and source files (default: 8)",
    )
    parser.add_argument(
        "--max-per-label",
        type=int,
        default=0,
        help="Maximum samples per label for a CodeNet directory; 0 means no cap",
    )
    parser.add_argument("--label-config", default=None, help="config_a (binary), config_b (three_class), or legacy")
    parser.add_argument("--eval-mode", choices=["unseen_problem", "known_problem"], default="unseen_problem")
    parser.add_argument(
        "--balance-strategy",
        choices=["none", "class_weight", "mild_undersample", "mild_hybrid"],
        default="none",
    )
    parser.add_argument("--val-size", type=float, default=0.15)
    parser.add_argument("--test-size", type=float, default=0.15)
    parser.add_argument("--use-static-features", action="store_true")
    parser.add_argument("--pooling", choices=["mean", "cls"], default="mean")
    parser.add_argument(
        "--include-rare-labels",
        action="store_true",
        help="Include ultra-rare verdicts (MLE, Presentation Error, Output Limit Exceeded) in legacy mode",
    )
    parser.add_argument(
        "--grad-accum-steps",
        type=int,
        default=4,
        help="Gradient accumulation steps for CodeBERT (default: 4 to fit limited VRAM)",
    )
    parser.add_argument(
        "--gradient-checkpointing",
        action="store_true",
        help="Enable gradient checkpointing for CodeBERT to further reduce VRAM usage",
    )
    parser.add_argument(
        "--cache-dir",
        type=Path,
        default=None,
        help="Shared disk-backed dataset cache directory (default: <output-dir>/dataset_cache)",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Rebuild cache and retrain all models even if outputs already exist",
    )
    parser.add_argument(
        "--no-resume",
        action="store_true",
        help="Do not skip completed models or resume from epoch checkpoints",
    )
    parser.add_argument(
        "--chunk-size",
        type=int,
        default=50000,
        help="Number of samples per chunk for streaming/chunked training across all models (default: 50000)",
    )
    parser.add_argument(
        "--total-budget-hours",
        type=float,
        default=24.0,
        help="Shared wall-clock training budget across all 3 models in hours (default: 24.0)",
    )
    parser.add_argument(
        "--reserve-minutes",
        type=float,
        default=30.0,
        help="Reserve minutes at end of budget for checkpointing, evaluation, and reporting (default: 30.0)",
    )
    args = parser.parse_args()
    if args.chunk_size < 1:
        parser.error("--chunk-size must be positive")
    args.dataset = (args.dataset or default_dataset()).resolve()
    args.output_dir = args.output_dir.resolve()
    cache_dir = (args.cache_dir or (args.output_dir / "dataset_cache")).resolve()
    if not args.dataset.is_file() and not args.dataset.is_dir():
        parser.error(
            f"Không tìm thấy {args.dataset}; chạy trước "
            "'python scripts\\data_prep\\prepare_codenet_dataset.py' hoặc truyền --dataset."
        )
    missing_dependencies = missing_ml_dependencies()
    if missing_dependencies:
        requirements = PROJECT_ROOT / "requirements-ml.txt"
        parser.error(
            f"Thiếu dependency ML: {', '.join(missing_dependencies)}. "
            f"Cài bằng đúng Python này: \"{sys.executable}\" -m pip install -r "
            f"\"{requirements}\"."
        )
    import torch

    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error(
            "CUDA được yêu cầu nhưng PyTorch không nhìn thấy GPU. "
            "Trên Colab hãy chọn Runtime > Change runtime type > T4 GPU; "
            "trên local hãy cài PyTorch bản CUDA."
        )
    if args.device == "cuda":
        props = torch.cuda.get_device_properties(0)
        vram_gb = props.total_memory / (1024 ** 3)
        print(f"GPU: {props.name} ({vram_gb:.1f} GB VRAM)", flush=True)
    print(f"Dataset: {args.dataset}", flush=True)
    print(f"Cache: {cache_dir}", flush=True)
    print(f"Output: {args.output_dir}", flush=True)

    resolved_config = resolve_label_config_name(args.label_config)
    disk_dataset = prepare_dataset_cache(
        args.dataset,
        cache_dir,
        max_per_label=args.max_per_label,
        folder_fraction=args.folder_fraction,
        folder_batch_size=args.folder_batch_size,
        io_workers=args.io_workers,
        include_rare_labels=args.include_rare_labels,
        label_config=resolved_config,
        force=args.force,
    )
    label_counts = disk_dataset.manifest.get("label_counts", {})
    disk_dataset.close()
    del disk_dataset
    _cleanup_resources(args.device)

    if len(label_counts) < 2 or min(label_counts.values(), default=0) < 2:
        parser.error(
            f"Dataset cần ít nhất 2 nhãn và mỗi nhãn có ít nhất 2 mẫu. "
            f"Hiện có: {label_counts}"
        )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    common_args = [
        "--dataset",
        str(args.dataset),
        "--output-dir",
        str(args.output_dir),
        "--cache-dir",
        str(cache_dir),
        "--eval-mode",
        args.eval_mode,
        "--balance-strategy",
        args.balance_strategy,
        "--val-size",
        str(args.val_size),
        "--test-size",
        str(args.test_size),
        "--chunk-size",
        str(args.chunk_size),
    ]
    if args.label_config:
        common_args.extend(["--label-config", args.label_config])
    if args.include_rare_labels:
        common_args.append("--include-rare-labels")
    if args.force:
        common_args.append("--force")
    if args.dataset.is_dir():
        common_args.extend(
            [
                "--folder-fraction",
                str(args.folder_fraction),
                "--folder-batch-size",
                str(args.folder_batch_size),
                "--io-workers",
                str(args.io_workers),
                "--max-per-label",
                str(args.max_per_label),
            ]
        )
    neural_args = [
        "--epochs",
        str(args.epochs),
        "--batch-size",
        str(args.batch_size),
    ]
    if args.no_resume:
        neural_args.append("--no-resume")
    codebert_args = [
        *neural_args,
        "--max-length",
        str(args.max_length),
        "--grad-accum-steps",
        str(max(1, args.grad_accum_steps)),
    ]
    if args.gradient_checkpointing:
        codebert_args.append("--gradient-checkpointing")
    if args.device:
        neural_args.extend(["--device", args.device])
        codebert_args.extend(["--device", args.device])

    sub_env = os.environ.copy()
    sub_env["PYTHONUTF8"] = "1"
    sub_env["PYTHONIOENCODING"] = "utf-8"

    budget_path = args.output_dir / "training_budget.json"
    budget_mgr = TrainingBudgetManager.load_or_create(
        budget_path,
        total_budget_sec=max(60.0, float(args.total_budget_hours) * 3600.0),
        reserve_sec=max(0.0, float(args.reserve_minutes) * 60.0),
        reset=bool(args.force or args.no_resume),
    )
    print(
        f"Shared Budget: total={args.total_budget_hours:.2f}h | reserve={args.reserve_minutes:.1f}m | "
        f"remaining_usable={budget_mgr.remaining_total_sec() / 3600.0:.2f}h | state={budget_path}",
        flush=True,
    )

    model_keys = {"train_classifier.py": "classifier", "train_codebert.py": "codebert", "train_astnn.py": "astnn"}
    for index, (model_name, script_name) in enumerate(MODELS, start=1):
        model_key = model_keys[script_name]
        metrics_file = args.output_dir / model_key / "metrics.json"
        if not args.force and not args.no_resume and metrics_file.is_file():
            budget_mgr.finish_model(model_key, status="completed", stop_reason="already_completed")
            print(
                f"\n{'=' * 16} MODEL {index}/{len(MODELS)}: {model_name} (SKIPPED - already done) {'=' * 16}",
                flush=True,
            )
            continue

        allocated_sec = budget_mgr.start_model(model_key)
        print(
            f"\n{'=' * 16} MODEL {index}/{len(MODELS)}: {model_name} "
            f"(budget={allocated_sec / 3600.0:.2f}h) {'=' * 16}",
            flush=True,
        )
        model_args = common_args.copy()
        model_args.extend(["--time-budget-sec", f"{allocated_sec:.2f}"])
        if script_name == "train_classifier.py":
            model_args[model_args.index(str(args.output_dir))] = str(args.output_dir / "classifier")
        elif script_name == "train_codebert.py":
            model_args.extend(codebert_args)
            if args.use_static_features:
                model_args.extend(["--use-static-features", "--pooling", args.pooling])
        else:
            model_args.extend(neural_args)
            if args.use_static_features:
                model_args.append("--use-static-features")
        command = [sys.executable, str(PROJECT_ROOT / "scripts" / "training" / script_name), *model_args]
        result = subprocess.run(command, cwd=PROJECT_ROOT, env=sub_env, check=False)
        _cleanup_resources(args.device)
        if result.returncode:
            budget_mgr.finish_model(model_key, status="failed", stop_reason=f"exit_code={result.returncode}")
            print(
                f"\nStopped at model {index}/{len(MODELS)} ({model_name}); "
                f"exit code={result.returncode}. Earlier models and checkpoints were saved.",
                file=sys.stderr,
                flush=True,
            )
            return result.returncode
        model_stop_reason = "completed"
        if metrics_file.is_file():
            try:
                m_payload = json.loads(metrics_file.read_text(encoding="utf-8"))
                model_stop_reason = str(m_payload.get("stop_reason") or "completed")
            except (OSError, ValueError):
                pass
        budget_status = "stopped_budget" if model_stop_reason == "time_budget_reached" else "completed"
        budget_mgr.finish_model(model_key, status=budget_status, stop_reason=model_stop_reason)
        print(
            f"Completed model {index}/{len(MODELS)}: {model_name} "
            f"(status={budget_status}, remaining_usable={budget_mgr.remaining_total_sec() / 3600.0:.2f}h)",
            flush=True,
        )

    model_reports = []
    for model_key in ("classifier", "codebert", "astnn"):
        metrics_path = args.output_dir / model_key / "metrics.json"
        model_reports.append(json.loads(metrics_path.read_text(encoding="utf-8")))
    report_path = args.output_dir / "comparison.json"
    report_path.write_text(
        json.dumps(
            {
                "dataset": str(args.dataset),
                "label_config": resolved_config or "legacy",
                "budget_summary": budget_mgr.to_dict(),
                "results": model_reports,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"Combined report: {report_path}", flush=True)
    print("\nAll trainable models completed.", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
