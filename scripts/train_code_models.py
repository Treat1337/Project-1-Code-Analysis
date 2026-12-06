from __future__ import annotations

import argparse
import copy
import json
import random
import sys
import time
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
    precision_score,
    recall_score,
)
from sklearn.utils.class_weight import compute_class_weight
from torch import Tensor, nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torch.utils.data import DataLoader
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    get_linear_schedule_with_warmup,
)

from app.config import CODE_NET_METADATA, PROBLEM_DESCRIPTIONS
from app.services.astnn_model import (
    ASTNN_BASELINE_VERSION,
    ASTNN_EMBEDDING_SIZE,
    ASTNN_HIDDEN_SIZE,
    ASTNN_STATIC_VERSION,
    ASTNNClassifier,
    ASTNN_UNKNOWN_TOKEN,
    build_ast_vocabulary,
    create_cpp_parser,
    encode_ast,
    extract_ast_token_sequences,
    pretrain_ast_word2vec,
)
from app.services.code_preprocessing import STATIC_FEATURE_NAMES, StaticFeatureScaler
from app.services.codebert_model import (
    CODEBERT_BASELINE_VERSION,
    CODEBERT_MODEL,
    CODEBERT_STATIC_VERSION,
    CodeBERTWithStaticFeatures,
    VALID_POOLING_MODES,
)
from app.services.problem_constraints import (
    VALID_INPUT_MODES,
    format_codebert_input,
    load_problem_metadata_map,
    resolve_problem_context,
)
from scripts.torch_datasets import (
    ASTNNDataset,
    CodeBERTDataset,
    collate_astnn_batch,
    extract_and_cache_static_features,
    make_codebert_collate_fn,
)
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
    seed: int = 42,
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
            seed=seed,
            io_workers=io_workers,
            include_rare_labels=include_rare_labels,
            label_config=label_config,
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
    extra_metadata: dict[str, Any] | None = None,
) -> dict[str, Any]:
    acc = round(accuracy_score(true_labels, predicted_labels), 4)
    macro_prec = round(
        precision_score(true_labels, predicted_labels, labels=classes, average="macro", zero_division=0),
        4,
    )
    macro_rec = round(
        recall_score(true_labels, predicted_labels, labels=classes, average="macro", zero_division=0),
        4,
    )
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
    print(
        f"\n[{model_name.upper()}] Test Accuracy={acc:.4f} | Macro-P={macro_prec:.4f} | "
        f"Macro-R={macro_rec:.4f} | Macro-F1={macro_f1:.4f}",
        flush=True,
    )
    print(f"[{model_name.upper()}] Confusion Matrix (labels={classes}):", flush=True)
    print(cm, flush=True)
    print(f"[{model_name.upper()}] Classification Report:\n{cls_report_text}", flush=True)

    payload: dict[str, Any] = {
        "model": model_name,
        "accuracy": acc,
        "macro_precision": macro_prec,
        "macro_recall": macro_rec,
        "macro_f1": macro_f1,
        "labels": classes,
        "confusion_matrix": cm.tolist(),
        "classification_report": cls_report_dict,
        "epoch_history": epoch_history,
    }
    if extra_metadata:
        payload.update(extra_metadata)
    return payload


def _evaluate_codebert(
    model: nn.Module,
    loader: DataLoader[dict[str, Any]],
    true_labels: list[str],
    classes: list[str],
    weights: Tensor | None,
    device: torch.device,
    use_amp: bool,
    use_static_features: bool,
) -> tuple[float, float, float, list[str], float]:
    model.eval()
    total_loss = 0.0
    batch_count = 0
    predictions: list[str] = []
    infer_start = time.perf_counter()
    with torch.no_grad():
        for batch in loader:
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            targets = batch["labels"].to(device)
            with torch.amp.autocast("cuda", enabled=use_amp):
                if use_static_features:
                    static_feats = batch["static_features"].to(device)
                    logits = model(
                        input_ids=input_ids,
                        attention_mask=attention_mask,
                        static_features=static_feats,
                    )["logits"]
                else:
                    logits = model(input_ids=input_ids, attention_mask=attention_mask).logits
                loss = nn.functional.cross_entropy(logits, targets, weight=weights)
            total_loss += float(loss.detach())
            batch_count += 1
            predictions.extend(classes[idx] for idx in logits.argmax(dim=-1).tolist())
    infer_sec = time.perf_counter() - infer_start
    avg_loss = total_loss / max(1, batch_count)
    acc = accuracy_score(true_labels, predictions)
    macro_f1 = f1_score(true_labels, predictions, labels=classes, average="macro", zero_division=0)
    return avg_loss, acc, macro_f1, predictions, infer_sec


def _enrich_problem_context(examples: list[dict[str, Any]]) -> None:
    """Attach problem_description, time_limit_ms, and memory_limit_kb from CodeNet metadata when missing."""
    meta_map = load_problem_metadata_map(CODE_NET_METADATA)
    cache: dict[str, tuple[str, int | None, int | None]] = {}
    for ex in examples:
        pid = (ex.get("problem_id") or "").strip()
        if not pid:
            continue
        if pid not in cache:
            cache[pid] = resolve_problem_context(
                pid,
                descriptions_dir=PROBLEM_DESCRIPTIONS,
                metadata_map=meta_map,
            )
        desc, tl_ms, ml_kb = cache[pid]
        if not (ex.get("problem_description") or "").strip() and desc:
            ex["problem_description"] = desc
        if ex.get("time_limit_ms") is None and tl_ms is not None:
            ex["time_limit_ms"] = tl_ms
        if ex.get("memory_limit_kb") is None and ml_kb is not None:
            ex["memory_limit_kb"] = ml_kb


def train_codebert(
    examples: list[dict[str, Any]],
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
    use_class_weights: bool = False,
    use_static_features: bool = False,
    pooling: str = "mean",
    input_mode: str = "legacy",
    early_stopping_patience: int = 2,
    grad_accum_steps: int = 1,
    gradient_checkpointing: bool = False,
    extra_metadata: dict[str, Any] | None = None,
) -> dict[str, Any]:
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model_dir = output_dir / "codebert"
    model_dir.mkdir(parents=True, exist_ok=True)

    if input_mode in VALID_INPUT_MODES and input_mode != "code_only":
        _enrich_problem_context(examples)

    # Extract and scale 16 static features (fit scaler strictly on train_indices)
    raw_static = extract_and_cache_static_features(
        examples, cache_path=output_dir / "static_features_cache.json"
    )
    feature_scaler: StaticFeatureScaler | None = None
    if use_static_features:
        feature_scaler = StaticFeatureScaler().fit(raw_static[train_indices])
        scaled_static = feature_scaler.transform(raw_static)
        model: nn.Module = CodeBERTWithStaticFeatures(
            model_name,
            num_classes=len(classes),
            static_feature_dim=len(STATIC_FEATURE_NAMES),
            pooling=pooling,
        ).to(device)
        model_version = CODEBERT_STATIC_VERSION
        if gradient_checkpointing and hasattr(model.encoder, "gradient_checkpointing_enable"):
            model.encoder.gradient_checkpointing_enable()
    else:
        scaled_static = raw_static
        model = AutoModelForSequenceClassification.from_pretrained(
            model_name,
            num_labels=len(classes),
            id2label=dict(enumerate(classes)),
            label2id={label: index for index, label in enumerate(classes)},
        ).to(device)
        model_version = CODEBERT_BASELINE_VERSION
        if gradient_checkpointing and hasattr(model, "gradient_checkpointing_enable"):
            model.gradient_checkpointing_enable()

    # Ensure all encoder and classification head layers are unfrozen
    for param in model.parameters():
        param.requires_grad = True

    def _build_texts_and_stats(idxs: list[int]) -> tuple[list[str], dict[str, Any]]:
        if input_mode == "legacy":
            return [_model_text(examples[i], strip_boilerplate=True) for i in idxs], {}
        texts_out: list[str] = []
        tot_toks: list[int] = []
        con_toks: list[int] = []
        cod_toks: list[int] = []
        trunc_cnt = 0
        for i in idxs:
            ex = examples[i]
            txt, meta = format_codebert_input(
                ex.get("raw_code") or ex["code"],
                input_mode=input_mode,
                problem_description=ex.get("problem_description", ""),
                time_limit_ms=ex.get("time_limit_ms"),
                memory_limit_kb=ex.get("memory_limit_kb"),
                compiler_message=ex.get("compiler_message", ""),
                tokenizer=tokenizer,
                max_length=max_length,
            )
            texts_out.append(txt)
            tu = meta.get("token_usage") or {}
            if tu:
                tot_toks.append(int(tu["total_tokens"]))
                con_toks.append(int(tu["constraints_tokens"]))
                cod_toks.append(int(tu["code_tokens"]))
                if tu.get("code_truncated"):
                    trunc_cnt += 1
        stats = {
            "avg_total_tokens": round(sum(tot_toks) / max(1, len(tot_toks)), 2) if tot_toks else 0.0,
            "avg_constraints_tokens": round(sum(con_toks) / max(1, len(con_toks)), 2) if con_toks else 0.0,
            "avg_code_tokens": round(sum(cod_toks) / max(1, len(cod_toks)), 2) if cod_toks else 0.0,
            "truncated_rate": round(trunc_cnt / max(1, len(idxs)), 4),
        }
        return texts_out, stats

    train_texts, train_tok_stats = _build_texts_and_stats(train_indices)
    val_texts, _ = _build_texts_and_stats(val_indices)
    test_texts, test_tok_stats = _build_texts_and_stats(test_indices)

    label_ids = {label: index for index, label in enumerate(classes)}
    collate_fn = make_codebert_collate_fn(tokenizer, max_length)
    train_ds = CodeBERTDataset(
        train_texts,
        scaled_static[train_indices],
        [label_ids[examples[i]["label"]] for i in train_indices],
    )
    val_ds = CodeBERTDataset(
        val_texts,
        scaled_static[val_indices],
        [label_ids[examples[i]["label"]] for i in val_indices],
    )
    test_ds = CodeBERTDataset(
        test_texts,
        scaled_static[test_indices],
        [label_ids[examples[i]["label"]] for i in test_indices],
    )
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, collate_fn=collate_fn)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, collate_fn=collate_fn)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False, collate_fn=collate_fn)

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
    accum = max(1, int(grad_accum_steps))
    steps_per_epoch = max(1, (len(train_loader) + accum - 1) // accum)
    total_steps = steps_per_epoch * epochs
    warmup_steps = max(1, int(0.1 * total_steps))
    scheduler = get_linear_schedule_with_warmup(
        optimizer, num_warmup_steps=warmup_steps, num_training_steps=total_steps
    )
    use_amp = device.type == "cuda"
    grad_scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    weights = (
        _class_weights([examples[i]["label"] for i in train_indices], classes, device)
        if use_class_weights
        else None
    )

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    train_start = time.perf_counter()

    best_val_f1 = -1.0
    best_state: dict[str, Tensor] | None = None
    no_improve_epochs = 0
    epoch_history: list[dict[str, Any]] = []
    val_true = [examples[i]["label"] for i in val_indices]

    for epoch in range(epochs):
        model.train()
        total_loss = 0.0
        batch_count = 0
        processed = 0
        progress_interval = max(1, len(train_loader) // 10)
        optimizer.zero_grad(set_to_none=True)
        for step_idx, batch in enumerate(train_loader, start=1):
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            targets = batch["labels"].to(device)
            with torch.amp.autocast("cuda", enabled=use_amp):
                if use_static_features:
                    static_feats = batch["static_features"].to(device)
                    logits = model(
                        input_ids=input_ids,
                        attention_mask=attention_mask,
                        static_features=static_feats,
                    )["logits"]
                else:
                    logits = model(input_ids=input_ids, attention_mask=attention_mask).logits
                loss = nn.functional.cross_entropy(logits, targets, weight=weights) / accum
            grad_scaler.scale(loss).backward()

            if step_idx % accum == 0 or step_idx == len(train_loader):
                grad_scaler.unscale_(optimizer)
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                grad_scaler.step(optimizer)
                grad_scaler.update()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)

            total_loss += float(loss.detach()) * accum
            batch_count += 1
            processed += targets.size(0)
            if batch_count % progress_interval == 0 or processed == len(train_indices):
                print(
                    f"CodeBERT | epoch {epoch + 1}/{epochs} | "
                    f"train {processed}/{len(train_indices)} ({processed / len(train_indices):.0%}) | "
                    f"loss={total_loss / batch_count:.4f}",
                    flush=True,
                )

        train_loss = total_loss / max(1, batch_count)
        val_loss, val_acc, val_f1, _, _ = _evaluate_codebert(
            model, val_loader, val_true, classes, weights, device, use_amp, use_static_features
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
        if val_f1 > best_val_f1:
            best_val_f1 = val_f1
            best_state = copy.deepcopy(model.state_dict())
            no_improve_epochs = 0
        else:
            no_improve_epochs += 1
            if early_stopping_patience > 0 and no_improve_epochs >= early_stopping_patience:
                print(
                    f"CodeBERT | Early stopping at epoch {epoch + 1} (no val_macro_f1 improvement for {no_improve_epochs} epochs)",
                    flush=True,
                )
                break

    training_time_sec = round(time.perf_counter() - train_start, 3)
    if best_state is not None:
        model.load_state_dict(best_state)

    test_true = [examples[i]["label"] for i in test_indices]
    _, _, _, predictions, infer_sec = _evaluate_codebert(
        model, test_loader, test_true, classes, weights, device, use_amp, use_static_features
    )
    peak_cuda_mb = (
        round(torch.cuda.max_memory_allocated(device) / (1024 * 1024), 2)
        if device.type == "cuda"
        else 0.0
    )

    tokenizer.save_pretrained(model_dir)
    model_meta: dict[str, Any] = {
        "model_type": "codebert",
        "model_version": model_version,
        "input_mode": input_mode,
        "use_static_features": use_static_features,
        "labels": classes,
        "max_length": max_length,
        "label_config": (extra_metadata or {}).get("label_config", "legacy"),
    }
    if use_static_features and feature_scaler is not None:
        assert isinstance(model, CodeBERTWithStaticFeatures)
        model.save_checkpoint(model_dir)
        feature_scaler.save(model_dir / "scaler.json")
        model_meta.update(
            {
                "pooling": pooling,
                "hidden_size": model.hidden_size,
                "static_feature_dim": len(STATIC_FEATURE_NAMES),
                "static_feature_names": list(STATIC_FEATURE_NAMES),
                "mlp_hidden_size": model.mlp_hidden_size,
                "scaler_file": "scaler.json",
            }
        )
    else:
        model.save_pretrained(model_dir)

    (model_dir / "model.json").write_text(json.dumps(model_meta, indent=2), encoding="utf-8")
    merged_meta = {
        **(extra_metadata or {}),
        "model_version": model_version,
        "input_mode": input_mode,
        "use_static_features": use_static_features,
        "pooling": pooling if use_static_features else "cls_hf_head",
        "training_time_sec": training_time_sec,
        "inference_time_sec": round(infer_sec, 4),
        "peak_cuda_memory_mb": peak_cuda_mb,
        "train_token_stats": train_tok_stats,
        "test_token_stats": test_tok_stats,
    }
    metrics = _print_and_build_report(
        "codebert",
        test_true,
        predictions,
        classes,
        epoch_history,
        extra_metadata=merged_meta,
    )
    (model_dir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    return metrics


def _evaluate_astnn(
    model: nn.Module,
    loader: DataLoader[dict[str, Any]],
    true_labels: list[str],
    classes: list[str],
    weights: Tensor | None,
    device: torch.device,
    use_static_features: bool,
) -> tuple[float, float, float, list[str], float]:
    model.eval()
    total_loss = 0.0
    batch_count = 0
    predictions: list[str] = []
    infer_start = time.perf_counter()
    with torch.no_grad():
        for batch in loader:
            targets = batch["labels"].to(device)
            static_feats = batch["static_features"].to(device) if use_static_features else None
            logits = model(batch["ast_trees"], static_features=static_feats)
            loss = nn.functional.cross_entropy(logits, targets, weight=weights)
            total_loss += float(loss.detach())
            batch_count += 1
            predictions.extend(classes[idx] for idx in logits.argmax(dim=-1).tolist())
    infer_sec = time.perf_counter() - infer_start
    avg_loss = total_loss / max(1, batch_count)
    acc = accuracy_score(true_labels, predictions)
    macro_f1 = f1_score(true_labels, predictions, labels=classes, average="macro", zero_division=0)
    return avg_loss, acc, macro_f1, predictions, infer_sec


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
    use_class_weights: bool = False,
    use_static_features: bool = False,
    extra_metadata: dict[str, Any] | None = None,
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

    raw_static = extract_and_cache_static_features(
        examples, cache_path=output_dir / "static_features_cache.json"
    )
    feature_scaler: StaticFeatureScaler | None = None
    if use_static_features:
        feature_scaler = StaticFeatureScaler().fit(raw_static[valid_train])
        scaled_static = feature_scaler.transform(raw_static)
        static_dim = len(STATIC_FEATURE_NAMES)
        model_version = ASTNN_STATIC_VERSION
    else:
        scaled_static = raw_static
        static_dim = 0
        model_version = ASTNN_BASELINE_VERSION

    label_ids = {label: index for index, label in enumerate(classes)}
    train_ds = ASTNNDataset(
        [encoded[i] for i in valid_train],
        scaled_static[valid_train],
        [label_ids[examples[i]["label"]] for i in valid_train],
    )
    val_ds = ASTNNDataset(
        [encoded[i] for i in valid_val],
        scaled_static[valid_val],
        [label_ids[examples[i]["label"]] for i in valid_val],
    )
    test_ds = ASTNNDataset(
        [encoded[i] for i in valid_test],
        scaled_static[valid_test],
        [label_ids[examples[i]["label"]] for i in valid_test],
    )
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, collate_fn=collate_astnn_batch)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, collate_fn=collate_astnn_batch)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False, collate_fn=collate_astnn_batch)

    model = ASTNNClassifier(
        len(vocabulary),
        len(classes),
        pretrained_embeddings=w2v_weights,
        static_feature_dim=static_dim,
    ).to(device)
    optimizer = AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    scheduler = ReduceLROnPlateau(optimizer, mode="max", factor=0.5, patience=1)
    weights = (
        _class_weights([examples[i]["label"] for i in valid_train], classes, device)
        if use_class_weights
        else None
    )

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    train_start = time.perf_counter()

    best_val_f1 = -1.0
    best_state: dict[str, Tensor] | None = None
    epoch_history: list[dict[str, Any]] = []
    val_true = [examples[i]["label"] for i in valid_val]

    for epoch in range(epochs):
        model.train()
        total_loss = 0.0
        batch_count = 0
        processed = 0
        progress_interval = max(1, len(train_loader) // 10)
        for batch in train_loader:
            targets = batch["labels"].to(device)
            static_feats = batch["static_features"].to(device) if use_static_features else None
            optimizer.zero_grad(set_to_none=True)
            logits = model(batch["ast_trees"], static_features=static_feats)
            loss = nn.functional.cross_entropy(logits, targets, weight=weights)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            total_loss += float(loss.detach())
            batch_count += 1
            processed += targets.size(0)
            if batch_count % progress_interval == 0 or processed == len(valid_train):
                print(
                    f"ASTNN | epoch {epoch + 1}/{epochs} | "
                    f"train {processed}/{len(valid_train)} ({processed / len(valid_train):.0%}) | "
                    f"loss={total_loss / batch_count:.4f}",
                    flush=True,
                )

        train_loss = total_loss / max(1, batch_count)
        val_loss, val_acc, val_f1, _, _ = _evaluate_astnn(
            model, val_loader, val_true, classes, weights, device, use_static_features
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

    training_time_sec = round(time.perf_counter() - train_start, 3)
    if best_state is not None:
        model.load_state_dict(best_state)

    test_true = [examples[i]["label"] for i in valid_test]
    _, _, _, predictions, infer_sec = _evaluate_astnn(
        model, test_loader, test_true, classes, weights, device, use_static_features
    )
    peak_cuda_mb = (
        round(torch.cuda.max_memory_allocated(device) / (1024 * 1024), 2)
        if device.type == "cuda"
        else 0.0
    )

    model_dir = output_dir / "astnn"
    model_dir.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), model_dir / "model.pt")
    model_meta: dict[str, Any] = {
        "model_type": "astnn",
        "model_version": model_version,
        "use_static_features": use_static_features,
        "hidden_size": ASTNN_HIDDEN_SIZE,
        "embedding_size": ASTNN_EMBEDDING_SIZE,
        "labels": classes,
        "vocabulary": vocabulary,
        "unknown_token": ASTNN_UNKNOWN_TOKEN,
        "label_config": (extra_metadata or {}).get("label_config", "legacy"),
    }
    if use_static_features and feature_scaler is not None:
        feature_scaler.save(model_dir / "scaler.json")
        model_meta.update(
            {
                "static_feature_dim": len(STATIC_FEATURE_NAMES),
                "static_feature_names": list(STATIC_FEATURE_NAMES),
                "mlp_hidden_size": 128,
                "scaler_file": "scaler.json",
            }
        )
    (model_dir / "model.json").write_text(json.dumps(model_meta, indent=2), encoding="utf-8")

    merged_meta = {
        **(extra_metadata or {}),
        "model_version": model_version,
        "use_static_features": use_static_features,
        "training_time_sec": training_time_sec,
        "inference_time_sec": round(infer_sec, 4),
        "peak_cuda_memory_mb": peak_cuda_mb,
    }
    metrics = _print_and_build_report(
        "astnn",
        test_true,
        predictions,
        classes,
        epoch_history,
        extra_metadata=merged_meta,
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
        parser.add_argument("--pooling", choices=list(VALID_POOLING_MODES), default="mean")
        parser.add_argument("--input-mode", choices=["legacy", *VALID_INPUT_MODES], default="legacy")
        parser.add_argument("--early-stopping-patience", type=int, default=2)
        parser.add_argument("--grad-accum-steps", type=int, default=1)
        parser.add_argument("--gradient-checkpointing", action="store_true")
    parser.add_argument(
        "--use-static-features",
        action="store_true",
        help="Concatenate standardized 16 static C++ features into the classification head.",
    )
    parser.add_argument(
        "--max-samples",
        type=int,
        default=0,
        help="Optional deterministic cap on total examples loaded (0 = all); useful for controlled ablations.",
    )
    parser.add_argument("--device", default=None, help="Defaults to CUDA when available, otherwise CPU")
    parser.add_argument("--seed", type=int, default=42)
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

    resolved_config = resolve_label_config_name(args.label_config)
    examples = load_examples(
        args.dataset,
        args.folder_fraction,
        args.folder_batch_size,
        args.seed,
        args.io_workers,
        args.max_per_label,
        include_rare_labels=args.include_rare_labels,
        label_config=resolved_config,
    )
    if args.max_samples > 0 and len(examples) > args.max_samples:
        rng = random.Random(args.seed)
        chosen = sorted(rng.sample(range(len(examples)), args.max_samples))
        examples = [examples[i] for i in chosen]
        print(f"Deterministically sampled {len(examples)} examples (--max-samples {args.max_samples})", flush=True)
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
    classes = sorted({sample["label"] for sample in examples})
    args.output_dir.mkdir(parents=True, exist_ok=True)
    extra_meta: dict[str, Any] = {
        "label_config": resolved_config or "legacy",
        "eval_mode": args.eval_mode,
        "balance_strategy": args.balance_strategy,
        "split": split_name,
        "split_summary": split_summary,
        "distribution_before_sampling": dist_before,
        "distribution_after_sampling": dist_after,
    }
    report: dict[str, Any] = {
        "dataset": str(args.dataset),
        "label_config": resolved_config or "legacy",
        "eval_mode": args.eval_mode,
        "balance_strategy": args.balance_strategy,
        "sample_count": len(examples),
        "train_count": len(train_idx),
        "raw_train_count": len(raw_train_idx),
        "val_count": len(val_idx),
        "test_count": len(test_idx),
        "split": split_name,
        "split_summary": split_summary,
        "distribution_before_sampling": dist_before,
        "distribution_after_sampling": dist_after,
        "labels": classes,
        "device": str(device),
        "results": [],
    }
    print(
        f"Dataset ({split_name} | config={resolved_config or 'legacy'} | balance={args.balance_strategy}): "
        f"total={len(examples)} | train={len(train_idx)} (from {len(raw_train_idx)}) | "
        f"val={len(val_idx)} | test={len(test_idx)} | labels={classes}",
        flush=True,
    )

    use_cw = args.balance_strategy == "class_weight"
    pooling = getattr(args, "pooling", "mean")
    input_mode = getattr(args, "input_mode", "legacy")
    patience = getattr(args, "early_stopping_patience", 2)
    grad_accum = getattr(args, "grad_accum_steps", 1)
    grad_ckpt = getattr(args, "gradient_checkpointing", False)
    trainers = {
        "codebert": lambda: train_codebert(
            examples, train_idx, val_idx, test_idx, classes, args.output_dir,
            device, args.epochs, args.batch_size, args.max_length, args.codebert_model,
            lr=args.codebert_lr, use_class_weights=use_cw,
            use_static_features=args.use_static_features, pooling=pooling,
            input_mode=input_mode, early_stopping_patience=patience,
            grad_accum_steps=grad_accum, gradient_checkpointing=grad_ckpt,
            extra_metadata=extra_meta,
        ),
        "astnn": lambda: train_astnn(
            examples, train_idx, val_idx, test_idx, classes, args.output_dir,
            device, args.epochs, args.batch_size,
            use_class_weights=use_cw, use_static_features=args.use_static_features,
            extra_metadata=extra_meta,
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
