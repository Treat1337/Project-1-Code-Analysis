from __future__ import annotations

import argparse
import copy
import json
import random
import sys
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
for stream in (sys.stdout, sys.stderr):
    if hasattr(stream, "reconfigure"):
        stream.reconfigure(encoding="utf-8", errors="replace")

import numpy as np
import torch
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from sklearn.utils.class_weight import compute_class_weight
from torch import Tensor, nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import ReduceLROnPlateau
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    get_linear_schedule_with_warmup,
)

from app.services.astnn_model import (
    ASTNNClassifier,
    ASTNN_UNKNOWN_TOKEN,
    build_ast_vocabulary,
    create_cpp_parser,
    encode_ast,
    extract_ast_token_sequences,
    pretrain_ast_word2vec,
)
from app.services.codebert_model import CODEBERT_MODEL
from scripts.codenet_dataset import (
    balance_train_indices,
    format_model_text,
    load_examples as load_dataset_examples,
    split_dataset_indices,
)


def load_examples(
    dataset_path: Path,
    folder_fraction: float = 1.0,
    folder_batch_size: int = 50,
    seed: int = 42,
    io_workers: int = 8,
    max_per_label: int = 0,
    include_rare_labels: bool = False,
) -> list[dict[str, str]]:
    examples = [
        {
            "code": (row.get("code") or "").strip(),
            "raw_code": (row.get("raw_code") or row.get("code") or ""),
            "label": (row.get("label") or "").strip(),
            "compiler_message": (row.get("compiler_message") or "").strip(),
            "problem_id": (row.get("problem_id") or "").strip(),
            "problem_description": (row.get("problem_description") or "").strip(),
            "sample_input": (row.get("sample_input") or "").strip(),
            "sample_output": (row.get("sample_output") or "").strip(),
        }
        for row in load_dataset_examples(
            dataset_path,
            max_per_label=max_per_label,
            folder_fraction=folder_fraction,
            folder_batch_size=folder_batch_size,
            seed=seed,
            io_workers=io_workers,
            include_rare_labels=include_rare_labels,
        )
        if (row.get("code") or "").strip() and (row.get("label") or "").strip()
    ]
    print(f"Valid cleaned samples: {len(examples)}", flush=True)
    labels = {sample["label"] for sample in examples}
    if len(labels) < 2:
        raise ValueError("Dataset needs at least two labels with non-empty code")
    if any(sum(sample["label"] == label for sample in examples) < 3 for label in labels):
        raise ValueError("Dataset needs at least three examples per label for train/val/test split")
    return examples


def _batches(indices: list[int], batch_size: int, shuffle: bool) -> list[list[int]]:
    order = indices.copy()
    if shuffle:
        random.shuffle(order)
    return [order[start : start + batch_size] for start in range(0, len(order), batch_size)]


def _class_weights(labels: list[str], classes: list[str], device: torch.device) -> Tensor:
    weights = compute_class_weight(
        class_weight="balanced",
        classes=np.array(classes),
        y=np.array(labels),
    )
    return torch.tensor(weights, dtype=torch.float32, device=device)


def _model_text(sample: dict[str, str], *, strip_boilerplate: bool = False) -> str:
    return format_model_text(
        sample["code"],
        sample["compiler_message"],
        sample.get("problem_description", ""),
        sample.get("sample_input", ""),
        sample.get("sample_output", ""),
        strip_boilerplate=strip_boilerplate,
    )


def _print_and_build_report(
    model_name: str,
    true_labels: list[str],
    predicted_labels: list[str],
    classes: list[str],
    epoch_history: list[dict[str, Any]],
) -> dict[str, Any]:
    acc = round(accuracy_score(true_labels, predicted_labels), 4)
    macro_f1 = round(
        f1_score(true_labels, predicted_labels, labels=classes, average="macro", zero_division=0),
        4,
    )
    cm = confusion_matrix(true_labels, predicted_labels, labels=classes)
    cls_report_text = classification_report(
        true_labels,
        predicted_labels,
        labels=classes,
        digits=4,
        zero_division=0,
    )
    cls_report_dict = classification_report(
        true_labels,
        predicted_labels,
        labels=classes,
        output_dict=True,
        zero_division=0,
    )
    print(f"\n[{model_name.upper()}] Test Accuracy={acc:.4f} | Test Macro-F1={macro_f1:.4f}", flush=True)
    print(f"[{model_name.upper()}] Confusion Matrix (labels={classes}):", flush=True)
    print(cm, flush=True)
    print(f"[{model_name.upper()}] Classification Report:\n{cls_report_text}", flush=True)

    return {
        "model": model_name,
        "accuracy": acc,
        "macro_f1": macro_f1,
        "labels": classes,
        "confusion_matrix": cm.tolist(),
        "classification_report": cls_report_dict,
        "epoch_history": epoch_history,
    }


def _evaluate_codebert(
    model: nn.Module,
    tokenizer: Any,
    examples: list[dict[str, str]],
    indices: list[int],
    classes: list[str],
    label_ids: dict[str, int],
    weights: Tensor,
    device: torch.device,
    batch_size: int,
    max_length: int,
    use_amp: bool,
) -> tuple[float, float, float, list[str]]:
    model.eval()
    total_loss = 0.0
    batch_count = 0
    predictions: list[str] = []
    true_labels = [examples[i]["label"] for i in indices]
    with torch.no_grad():
        for batch_idx in _batches(indices, batch_size, shuffle=False):
            texts = [_model_text(examples[i], strip_boilerplate=True) for i in batch_idx]
            inputs = tokenizer(
                texts,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=max_length,
            ).to(device)
            targets = torch.tensor(
                [label_ids[examples[i]["label"]] for i in batch_idx], device=device
            )
            with torch.amp.autocast("cuda", enabled=use_amp):
                logits = model(**inputs).logits
                loss = nn.functional.cross_entropy(logits, targets, weight=weights)
            total_loss += float(loss.detach())
            batch_count += 1
            predictions.extend(classes[idx] for idx in logits.argmax(dim=-1).tolist())
    avg_loss = total_loss / max(1, batch_count)
    acc = accuracy_score(true_labels, predictions)
    macro_f1 = f1_score(true_labels, predictions, labels=classes, average="macro", zero_division=0)
    return avg_loss, acc, macro_f1, predictions


def train_codebert(
    examples: list[dict[str, str]],
    train_indices: list[int],
    val_indices: list[int],
    test_indices: list[int],
    classes: list[str],
    output_dir: Path,
    device: torch.device,
    epochs: int,
    batch_size: int,
    max_length: int,
    model_name: str,
    lr: float = 2e-5,
) -> dict[str, Any]:
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSequenceClassification.from_pretrained(
        model_name,
        num_labels=len(classes),
        id2label=dict(enumerate(classes)),
        label2id={label: index for index, label in enumerate(classes)},
    ).to(device)

    # Ensure all encoder and classification head layers are unfrozen
    for param in model.parameters():
        param.requires_grad = True

    no_decay = ("bias", "LayerNorm.weight", "LayerNorm.bias")
    optimizer_grouped_parameters = [
        {
            "params": [
                p for n, p in model.named_parameters() if not any(nd in n for nd in no_decay)
            ],
            "weight_decay": 0.01,
        },
        {
            "params": [
                p for n, p in model.named_parameters() if any(nd in n for nd in no_decay)
            ],
            "weight_decay": 0.0,
        },
    ]
    optimizer = AdamW(optimizer_grouped_parameters, lr=lr)
    steps_per_epoch = max(1, (len(train_indices) + batch_size - 1) // batch_size)
    total_steps = steps_per_epoch * epochs
    warmup_steps = max(1, int(0.1 * total_steps))
    scheduler = get_linear_schedule_with_warmup(
        optimizer, num_warmup_steps=warmup_steps, num_training_steps=total_steps
    )
    use_amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    label_ids = {label: index for index, label in enumerate(classes)}
    weights = _class_weights([examples[i]["label"] for i in train_indices], classes, device)

    best_val_f1 = -1.0
    best_state: dict[str, Tensor] | None = None
    epoch_history: list[dict[str, Any]] = []

    for epoch in range(epochs):
        model.train()
        total_loss = 0.0
        batch_count = 0
        processed = 0
        progress_interval = max(1, len(train_indices) // (batch_size * 10))
        for indices in _batches(train_indices, batch_size, shuffle=True):
            texts = [_model_text(examples[i], strip_boilerplate=True) for i in indices]
            inputs = tokenizer(
                texts,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=max_length,
            ).to(device)
            targets = torch.tensor(
                [label_ids[examples[i]["label"]] for i in indices], device=device
            )
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=use_amp):
                logits = model(**inputs).logits
                loss = nn.functional.cross_entropy(logits, targets, weight=weights)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()

            total_loss += float(loss.detach())
            batch_count += 1
            processed += len(indices)
            if batch_count % progress_interval == 0 or processed == len(train_indices):
                print(
                    f"CodeBERT | epoch {epoch + 1}/{epochs} | "
                    f"train {processed}/{len(train_indices)} ({processed / len(train_indices):.0%}) | "
                    f"loss={total_loss / batch_count:.4f}",
                    flush=True,
                )

        train_loss = total_loss / max(1, batch_count)
        val_loss, val_acc, val_f1, _ = _evaluate_codebert(
            model, tokenizer, examples, val_indices, classes, label_ids, weights, device,
            batch_size, max_length, use_amp,
        )
        epoch_record = {
            "epoch": epoch + 1,
            "train_loss": round(train_loss, 4),
            "val_loss": round(val_loss, 4),
            "val_accuracy": round(val_acc, 4),
            "val_macro_f1": round(val_f1, 4),
        }
        epoch_history.append(epoch_record)
        print(
            f"CodeBERT | Epoch {epoch + 1}/{epochs} summary | "
            f"train_loss={train_loss:.4f} | val_loss={val_loss:.4f} | "
            f"val_acc={val_acc:.4f} | val_macro_f1={val_f1:.4f}",
            flush=True,
        )
        if val_f1 >= best_val_f1:
            best_val_f1 = val_f1
            best_state = copy.deepcopy(model.state_dict())

    if best_state is not None:
        model.load_state_dict(best_state)

    _, _, _, predictions = _evaluate_codebert(
        model, tokenizer, examples, test_indices, classes, label_ids, weights, device,
        batch_size, max_length, use_amp,
    )

    model_dir = output_dir / "codebert"
    model_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(model_dir)
    tokenizer.save_pretrained(model_dir)
    (model_dir / "model.json").write_text(
        json.dumps(
            {"model_type": "codebert", "labels": classes, "max_length": max_length},
            indent=2,
        ),
        encoding="utf-8",
    )
    metrics = _print_and_build_report(
        "codebert",
        [examples[i]["label"] for i in test_indices],
        predictions,
        classes,
        epoch_history,
    )
    (model_dir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    return metrics


def _evaluate_astnn(
    model: nn.Module,
    encoded: list[list[Any]],
    examples: list[dict[str, str]],
    indices: list[int],
    classes: list[str],
    label_ids: dict[str, int],
    weights: Tensor,
    device: torch.device,
    batch_size: int,
) -> tuple[float, float, float, list[str]]:
    model.eval()
    total_loss = 0.0
    batch_count = 0
    predictions: list[str] = []
    true_labels = [examples[i]["label"] for i in indices]
    with torch.no_grad():
        for batch_idx in _batches(indices, batch_size, shuffle=False):
            targets = torch.tensor(
                [label_ids[examples[i]["label"]] for i in batch_idx], device=device
            )
            logits = model([encoded[i] for i in batch_idx])
            loss = nn.functional.cross_entropy(logits, targets, weight=weights)
            total_loss += float(loss.detach())
            batch_count += 1
            predictions.extend(classes[idx] for idx in logits.argmax(dim=-1).tolist())
    avg_loss = total_loss / max(1, batch_count)
    acc = accuracy_score(true_labels, predictions)
    macro_f1 = f1_score(true_labels, predictions, labels=classes, average="macro", zero_division=0)
    return avg_loss, acc, macro_f1, predictions


def train_astnn(
    examples: list[dict[str, str]],
    train_indices: list[int],
    val_indices: list[int],
    test_indices: list[int],
    classes: list[str],
    output_dir: Path,
    device: torch.device,
    epochs: int,
    batch_size: int,
) -> dict[str, Any]:
    print("ASTNN | initializing tree-sitter-cpp parser and AST vocabulary...", flush=True)
    parser = create_cpp_parser()
    train_codes = [examples[i]["code"] for i in train_indices]
    vocabulary = build_ast_vocabulary(train_codes, parser, min_count=1)
    print(f"ASTNN | vocabulary size={len(vocabulary)} (min_count=1, <UNK>={ASTNN_UNKNOWN_TOKEN})", flush=True)

    print("ASTNN | pretraining Word2Vec embeddings on C++ AST node sequences...", flush=True)
    ast_sequences = extract_ast_token_sequences(train_codes, parser)
    w2v_weights = pretrain_ast_word2vec(ast_sequences, vocabulary, device=device)

    encoded: list[list[Any]] = []
    dropped_empty_ast = 0
    progress_interval = max(1, len(examples) // 20)
    for index, sample in enumerate(examples, start=1):
        trees = encode_ast(sample["code"], vocabulary, parser, allow_empty=True)
        if len(trees) == 0:
            dropped_empty_ast += 1
        encoded.append(trees)
        if index % progress_interval == 0 or index == len(examples):
            print(
                f"ASTNN | AST encoding {index}/{len(examples)} samples ({index / len(examples):.0%})",
                flush=True,
            )

    if dropped_empty_ast:
        print(f"ASTNN | dropped {dropped_empty_ast} samples with empty parsed AST (len(ast_blocks) == 0)", flush=True)
    valid_train = [i for i in train_indices if len(encoded[i]) > 0]
    valid_val = [i for i in val_indices if len(encoded[i]) > 0]
    valid_test = [i for i in test_indices if len(encoded[i]) > 0]
    if not valid_train or not valid_val or not valid_test:
        raise ValueError("ASTNN has insufficient samples after dropping empty ASTs.")

    model = ASTNNClassifier(
        len(vocabulary), len(classes), pretrained_embeddings=w2v_weights
    ).to(device)
    optimizer = AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    scheduler = ReduceLROnPlateau(optimizer, mode="max", factor=0.5, patience=1)
    label_ids = {label: index for index, label in enumerate(classes)}
    weights = _class_weights([examples[i]["label"] for i in valid_train], classes, device)

    best_val_f1 = -1.0
    best_state: dict[str, Tensor] | None = None
    epoch_history: list[dict[str, Any]] = []

    for epoch in range(epochs):
        model.train()
        total_loss = 0.0
        batch_count = 0
        processed = 0
        progress_interval = max(1, len(valid_train) // (batch_size * 10))
        for indices in _batches(valid_train, batch_size, shuffle=True):
            targets = torch.tensor(
                [label_ids[examples[i]["label"]] for i in indices], device=device
            )
            optimizer.zero_grad(set_to_none=True)
            logits = model([encoded[i] for i in indices])
            loss = nn.functional.cross_entropy(logits, targets, weight=weights)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            total_loss += float(loss.detach())
            batch_count += 1
            processed += len(indices)
            if batch_count % progress_interval == 0 or processed == len(valid_train):
                print(
                    f"ASTNN | epoch {epoch + 1}/{epochs} | "
                    f"train {processed}/{len(valid_train)} ({processed / len(valid_train):.0%}) | "
                    f"loss={total_loss / batch_count:.4f}",
                    flush=True,
                )

        train_loss = total_loss / max(1, batch_count)
        val_loss, val_acc, val_f1, _ = _evaluate_astnn(
            model, encoded, examples, valid_val, classes, label_ids, weights, device, batch_size
        )
        scheduler.step(val_f1)
        epoch_record = {
            "epoch": epoch + 1,
            "train_loss": round(train_loss, 4),
            "val_loss": round(val_loss, 4),
            "val_accuracy": round(val_acc, 4),
            "val_macro_f1": round(val_f1, 4),
            "lr": optimizer.param_groups[0]["lr"],
        }
        epoch_history.append(epoch_record)
        print(
            f"ASTNN | Epoch {epoch + 1}/{epochs} summary | "
            f"train_loss={train_loss:.4f} | val_loss={val_loss:.4f} | "
            f"val_acc={val_acc:.4f} | val_macro_f1={val_f1:.4f} | "
            f"lr={optimizer.param_groups[0]['lr']:.6f}",
            flush=True,
        )
        if val_f1 >= best_val_f1:
            best_val_f1 = val_f1
            best_state = copy.deepcopy(model.state_dict())

    if best_state is not None:
        model.load_state_dict(best_state)

    _, _, _, predictions = _evaluate_astnn(
        model, encoded, examples, valid_test, classes, label_ids, weights, device, batch_size
    )

    model_dir = output_dir / "astnn"
    model_dir.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), model_dir / "model.pt")
    (model_dir / "model.json").write_text(
        json.dumps(
            {
                "model_type": "astnn",
                "labels": classes,
                "vocabulary": vocabulary,
                "unknown_token": ASTNN_UNKNOWN_TOKEN,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    metrics = _print_and_build_report(
        "astnn",
        [examples[i]["label"] for i in valid_test],
        predictions,
        classes,
        epoch_history,
    )
    (model_dir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    return metrics


def main(default_model: str | None = None) -> None:
    parser = argparse.ArgumentParser(
        description=(
            f"Train {default_model} on a labeled code dataset."
            if default_model
            else "Train and compare CodeBERT and ASTNN on a labeled code dataset."
        )
    )
    parser.add_argument(
        "--dataset",
        type=Path,
        default=PROJECT_ROOT / "Dataset" / "codenet_verdicts.csv",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=PROJECT_ROOT / "artifacts" / "code-models",
    )
    if default_model is None:
        parser.add_argument("--model", choices=["both", "codebert", "astnn"], default="both")
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=8)
    if default_model != "astnn":
        parser.add_argument("--max-length", type=int, default=512)
        parser.add_argument("--codebert-model", default=CODEBERT_MODEL)
        parser.add_argument("--codebert-lr", type=float, default=2e-5)
    parser.add_argument("--device", default=None, help="Defaults to CUDA when available, otherwise CPU")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--folder-fraction", type=float, default=1.0)
    parser.add_argument("--folder-batch-size", type=int, default=50)
    parser.add_argument("--io-workers", type=int, default=8)
    parser.add_argument(
        "--max-per-label",
        type=int,
        default=0,
        help="Maximum samples per label for a CodeNet directory; 0 means no cap",
    )
    parser.add_argument(
        "--include-rare-labels",
        action="store_true",
        help="Include ultra-rare verdicts (MLE, Presentation Error, Output Limit Exceeded)",
    )
    args = parser.parse_args()
    if args.epochs < 1 or args.batch_size < 1:
        parser.error("epochs and batch-size must be positive")
    if default_model != "astnn" and not 1 <= args.max_length <= 512:
        parser.error("max-length must be between 1 and 512")

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    if device.type == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA requested but not available in PyTorch.")
    print(f"Training device: {device}", flush=True)

    examples = load_examples(
        args.dataset,
        args.folder_fraction,
        args.folder_batch_size,
        args.seed,
        args.io_workers,
        args.max_per_label,
        include_rare_labels=args.include_rare_labels,
    )
    raw_train_idx, val_idx, test_idx, split_name = split_dataset_indices(
        examples, val_size=0.1, test_size=0.2, seed=args.seed
    )
    train_idx = balance_train_indices(raw_train_idx, examples, seed=args.seed)
    classes = sorted({sample["label"] for sample in examples})
    args.output_dir.mkdir(parents=True, exist_ok=True)
    report: dict[str, Any] = {
        "dataset": str(args.dataset),
        "sample_count": len(examples),
        "train_count": len(train_idx),
        "val_count": len(val_idx),
        "test_count": len(test_idx),
        "split": split_name,
        "labels": classes,
        "device": str(device),
        "results": [],
    }
    print(
        f"Dataset ({split_name}): total={len(examples)} | "
        f"train={len(train_idx)} (balanced from {len(raw_train_idx)}) | "
        f"val={len(val_idx)} | test={len(test_idx)} | labels={classes}",
        flush=True,
    )

    trainers = {
        "codebert": lambda: train_codebert(
            examples, train_idx, val_idx, test_idx, classes, args.output_dir,
            device, args.epochs, args.batch_size, args.max_length, args.codebert_model,
            lr=args.codebert_lr,
        ),
        "astnn": lambda: train_astnn(
            examples, train_idx, val_idx, test_idx, classes, args.output_dir,
            device, args.epochs, args.batch_size,
        ),
    }
    model_selection = default_model or args.model
    selected_models = ["codebert", "astnn"] if model_selection == "both" else [model_selection]
    for model_index, model_name in enumerate(selected_models, start=1):
        print(
            f"\n===== Model {model_index}/{len(selected_models)}: "
            f"{model_name.upper()} =====",
            flush=True,
        )
        report["results"].append(trainers[model_name]())

    report_path = args.output_dir / "comparison.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Comparison report: {report_path}")
    for result in report["results"]:
        print(f'{result["model"]}: accuracy={result["accuracy"]:.4f} '
              f'macro_f1={result["macro_f1"]:.4f}')


if __name__ == "__main__":
    main()
