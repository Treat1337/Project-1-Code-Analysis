from __future__ import annotations

import argparse
import array
import copy
import gc
import json
import os
import pickle
import random
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[2]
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
from scripts.data_prep.torch_datasets import (
    ASTNNDataset,
    CodeBERTDataset,
    LazyASTNNDataset,
    LazyCodeBERTDataset,
    collate_astnn_batch,
    extract_and_cache_static_features,
    make_codebert_collate_fn,
)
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
    capture_random_state,
    check_low_recall_warnings,
    compute_inv_sqrt_class_weights,
    compute_prediction_distribution,
    restore_random_state,
    validate_checkpoint_compatibility,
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
    counts = Counter(sample["label"] for sample in examples)
    if len(counts) < 2 or min(counts.values(), default=0) < 2:
        raise ValueError("Dataset cần ít nhất 2 nhãn và mỗi nhãn có ít nhất 2 mẫu.")
    return examples


def _release_memory(device: torch.device | None = None) -> None:
    gc.collect()
    if device is not None and device.type == "cuda" and torch.cuda.is_available():
        torch.cuda.empty_cache()


def _atomic_torch_save(payload: Any, path: Path) -> None:
    """Save a PyTorch checkpoint atomically via a temp file + os.replace."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(f"{path.name}.tmp")
    torch.save(payload, tmp_path)
    os.replace(tmp_path, path)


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
    # Allocate proportional quotas, guaranteeing at least min(len(bucket), 2) for rare labels
    quotas: dict[str, int] = {}
    for lbl, bucket in by_label.items():
        min_keep = min(len(bucket), 2)
        prop = int(round(len(bucket) / total * max_samples))
        quotas[lbl] = max(min_keep, min(len(bucket), prop))

    # Adjust total to match max_samples without dropping rare labels below min_keep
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


def _serialize_ast_trees(trees: list[Any]) -> bytes:
    """Iteratively serialize list[AstTree] into flat int32 bytes (no recursion)."""
    buf = array.array("i", [len(trees)])
    stack: list[Any] = list(reversed(trees))
    while stack:
        token_id, children = stack.pop()
        buf.append(int(token_id))
        buf.append(len(children))
        for child in reversed(children):
            stack.append(child)
    return buf.tobytes()


def _deserialize_ast_trees(blob: bytes) -> list[Any]:
    """Iteratively deserialize flat int32 bytes back into list[AstTree] (no recursion)."""
    buf = array.array("i")
    buf.frombytes(blob)
    if not buf:
        return []
    num_trees = buf[0]
    pos = 1
    trees: list[Any] = []
    for _ in range(num_trees):
        # Stack items: (is_exit, token_id, child_count)
        stack: list[tuple[bool, int, int]] = [(False, 0, 0)]
        results: list[Any] = []
        while stack:
            is_exit, tok, c_cnt = stack.pop()
            if is_exit:
                children = tuple(results[-c_cnt:])
                del results[-c_cnt:]
                results.append((tok, children))
                continue
            tok = buf[pos]
            c_cnt = buf[pos + 1]
            pos += 2
            if c_cnt == 0:
                results.append((tok, ()))
            else:
                stack.append((True, tok, c_cnt))
                for _c in range(c_cnt):
                    stack.append((False, 0, 0))
        trees.append(results[0])
    return trees


class _ASTDiskCache:
    """Append-only binary disk cache mapping dataset index -> pickled AstTree list."""

    def __init__(self, cache_dir: Path, num_samples: int, signature: dict[str, Any]) -> None:
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.sig_path = self.cache_dir / "signature.json"
        self.bin_path = self.cache_dir / "trees.bin"
        self.off_path = self.cache_dir / "offsets.npy"
        self.len_path = self.cache_dir / "lengths.npy"

        reuse = False
        if self.sig_path.is_file() and self.bin_path.is_file() and self.off_path.is_file() and self.len_path.is_file():
            try:
                existing_sig = json.loads(self.sig_path.read_text(encoding="utf-8"))
                if existing_sig == signature:
                    reuse = True
            except (OSError, ValueError):
                reuse = False

        if reuse:
            self.offsets = np.load(self.off_path)
            self.lengths = np.load(self.len_path)
            if len(self.offsets) != num_samples or len(self.lengths) != num_samples:
                reuse = False

        if not reuse:
            self.offsets = np.full(num_samples, -1, dtype=np.int64)
            self.lengths = np.zeros(num_samples, dtype=np.int32)
            self.bin_path.write_bytes(b"")
            self.sig_path.write_text(json.dumps(signature, sort_keys=True), encoding="utf-8")
            self.flush_index()

        self._wfh = self.bin_path.open("ab")
        self._rfh = self.bin_path.open("rb")
        self._write_pos = self.bin_path.stat().st_size
        self._dirty = False

    def has(self, idx: int) -> bool:
        return int(self.offsets[idx]) >= 0

    def get(self, idx: int) -> list[Any]:
        off = int(self.offsets[idx])
        length = int(self.lengths[idx])
        self._rfh.seek(off)
        return _deserialize_ast_trees(self._rfh.read(length))

    def put(self, idx: int, trees: list[Any]) -> None:
        blob = _serialize_ast_trees(trees)
        off = self._write_pos
        self._wfh.write(blob)
        self._write_pos += len(blob)
        self.offsets[idx] = off
        self.lengths[idx] = len(blob)
        self._dirty = True

    def flush_index(self) -> None:
        if hasattr(self, "_wfh") and not self._wfh.closed:
            self._wfh.flush()
        np.save(self.off_path, self.offsets)
        np.save(self.len_path, self.lengths)
        self._dirty = False

    def close(self) -> None:
        if self._dirty:
            self.flush_index()
        for fh_name in ("_wfh", "_rfh"):
            fh = getattr(self, fh_name, None)
            if fh is not None and not fh.closed:
                fh.close()


def _bucket_chunk_by_length(
    disk_dataset: DiskBackedCodeNetDataset,
    c_idx: list[int],
    batch_size: int,
    seed: int,
) -> list[int]:
    """Group samples of similar byte length into batches to minimize padding waste, then shuffle batches."""
    if len(c_idx) <= batch_size:
        return c_idx
    sorted_idx = sorted(c_idx, key=disk_dataset.get_approx_byte_length)
    batches = [sorted_idx[i : i + batch_size] for i in range(0, len(sorted_idx), batch_size)]
    random.Random(seed).shuffle(batches)
    return [i for b in batches for i in b]


def _select_amp_dtype(device: torch.device) -> tuple[bool, torch.dtype]:
    if device.type != "cuda":
        return False, torch.float32
    if hasattr(torch.cuda, "is_bf16_supported") and torch.cuda.is_bf16_supported():
        return True, torch.bfloat16
    return True, torch.float16


def _batches(indices: list[int], batch_size: int, shuffle: bool) -> list[list[int]]:
    order = indices.copy()
    if shuffle:
        random.shuffle(order)
    return [order[start : start + batch_size] for start in range(0, len(order), batch_size)]


def _class_weights(labels: list[str], classes: list[str], device: torch.device) -> Tensor:
    weight_map = compute_inv_sqrt_class_weights(labels, classes)
    weights = [weight_map[c] for c in classes]
    print(
        f"Class weights (inv_sqrt_freq_mean1): { {c: round(weight_map[c], 6) for c in classes} }",
        flush=True,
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
    weighted_f1 = round(
        f1_score(true_labels, predicted_labels, labels=classes, average="weighted", zero_division=0),
        4,
    )
    cm = confusion_matrix(true_labels, predicted_labels, labels=classes)
    confused_pairs = build_confused_pair_report(cm, classes)
    pred_dist = compute_prediction_distribution(predicted_labels, classes)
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
    low_recall_warnings = check_low_recall_warnings(cls_report_dict, classes)
    print(
        f"\n[{model_name.upper()}] Test Accuracy={acc:.4f} | Macro-P={macro_prec:.4f} | "
        f"Macro-R={macro_rec:.4f} | Macro-F1={macro_f1:.4f} | Weighted-F1={weighted_f1:.4f}",
        flush=True,
    )
    if low_recall_warnings:
        for w in low_recall_warnings:
            print(f"[{model_name.upper()}] {w}", flush=True)
    print(f"[{model_name.upper()}] Prediction distribution: {pred_dist}", flush=True)
    print(f"[{model_name.upper()}] Confusion Matrix (labels={classes}):", flush=True)
    print(cm, flush=True)
    print(f"[{model_name.upper()}] Classification Report:\n{cls_report_text}", flush=True)

    payload: dict[str, Any] = {
        "model": model_name,
        "accuracy": acc,
        "macro_precision": macro_prec,
        "macro_recall": macro_rec,
        "macro_f1": macro_f1,
        "weighted_f1": weighted_f1,
        "labels": classes,
        "epochs_completed": len(epoch_history),
        "prediction_distribution": pred_dist,
        "low_recall_warnings": low_recall_warnings,
        "confusion_matrix": cm.tolist(),
        "confused_pairs": confused_pairs,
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
    amp_dtype: torch.dtype = torch.float16,
) -> tuple[float, float, float, list[str], float]:
    model.eval()
    total_loss = 0.0
    batch_count = 0
    predictions: list[str] = []
    infer_start = time.perf_counter()
    with torch.no_grad():
        for batch in loader:
            input_ids = batch["input_ids"].to(device, non_blocking=True)
            attention_mask = batch["attention_mask"].to(device, non_blocking=True)
            targets = batch["labels"].to(device, non_blocking=True)
            with torch.amp.autocast("cuda", enabled=use_amp, dtype=amp_dtype):
                if use_static_features:
                    static_feats = batch["static_features"].to(device, non_blocking=True)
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


def _fit_static_scaler_chunked(
    raw_static: np.ndarray,
    train_indices: list[int],
    chunk_size: int,
) -> StaticFeatureScaler:
    """Fit StaticFeatureScaler in chunks without copying all train_indices rows at once."""
    if len(train_indices) <= chunk_size:
        return StaticFeatureScaler().fit(np.asarray(raw_static[train_indices], dtype=np.float32))
    n_total = len(train_indices)
    dim = raw_static.shape[1]
    mean_acc = np.zeros(dim, dtype=np.float64)
    sq_acc = np.zeros(dim, dtype=np.float64)
    for start in range(0, n_total, chunk_size):
        c_idx = train_indices[start : start + chunk_size]
        arr = np.nan_to_num(np.asarray(raw_static[c_idx], dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)
        mean_acc += arr.sum(axis=0)
        sq_acc += np.square(arr).sum(axis=0)
        del arr
    mean = mean_acc / n_total
    var = np.maximum(0.0, sq_acc / n_total - np.square(mean))
    std = np.sqrt(var)
    std[std < 1e-6] = 1.0
    return StaticFeatureScaler(mean=mean.astype(np.float32), scale=std.astype(np.float32))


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
    disk_dataset: DiskBackedCodeNetDataset | None = None,
    resume: bool = True,
    force: bool = False,
    chunk_size: int = 50000,
    time_budget_sec: float = 0.0,
) -> dict[str, Any]:
    model_dir = output_dir / "codebert"
    model_dir.mkdir(parents=True, exist_ok=True)
    metrics_file = model_dir / "metrics.json"
    if not force and resume and metrics_file.is_file():
        print(f"CodeBERT | skipping (already completed): {metrics_file}", flush=True)
        return json.loads(metrics_file.read_text(encoding="utf-8"))

    tokenizer = AutoTokenizer.from_pretrained(model_name)

    if disk_dataset is None and input_mode in VALID_INPUT_MODES and input_mode != "code_only":
        _enrich_problem_context(examples)

    # Extract and scale 16 static features (fit scaler strictly on train_indices)
    if disk_dataset is not None:
        raw_static = disk_dataset.static_features
    else:
        raw_static = extract_and_cache_static_features(
            examples, cache_path=output_dir / "static_features_cache.json"
        )
    feature_scaler: StaticFeatureScaler | None = None
    if use_static_features:
        feature_scaler = _fit_static_scaler_chunked(raw_static, train_indices, chunk_size)
        scaled_static = (
            raw_static
            if disk_dataset is not None
            else feature_scaler.transform(np.asarray(raw_static, dtype=np.float32))
        )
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

    label_ids = {label: index for index, label in enumerate(classes)}
    collate_fn = make_codebert_collate_fn(tokenizer, max_length)
    train_tok_stats: dict[str, Any] = {}
    test_tok_stats: dict[str, Any] = {}
    pin_mem = device.type == "cuda"
    chunk_size = max(1, int(chunk_size))

    if disk_dataset is None:
        train_texts, train_tok_stats = _build_texts_and_stats(train_indices)
        val_texts, _ = _build_texts_and_stats(val_indices)
        test_texts, test_tok_stats = _build_texts_and_stats(test_indices)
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
        train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, collate_fn=collate_fn, pin_memory=pin_mem)
        val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, collate_fn=collate_fn, pin_memory=pin_mem)
        test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False, collate_fn=collate_fn, pin_memory=pin_mem)
        num_train_batches = len(train_loader)
    else:
        num_train_batches = max(1, (len(train_indices) + batch_size - 1) // batch_size)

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
    steps_per_epoch = max(1, (num_train_batches + accum - 1) // accum)
    total_steps = steps_per_epoch * epochs
    warmup_steps = max(1, int(0.1 * total_steps))
    scheduler = get_linear_schedule_with_warmup(
        optimizer, num_warmup_steps=warmup_steps, num_training_steps=total_steps
    )
    use_amp, amp_dtype = _select_amp_dtype(device)
    use_scaler = use_amp and amp_dtype == torch.float16
    grad_scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)

    weights = (
        _class_weights([examples[i]["label"] for i in train_indices], classes, device)
        if use_class_weights
        else None
    )

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    train_start = time.perf_counter()

    ckpt_last_path = model_dir / "checkpoint_last.pt"
    ckpt_best_path = model_dir / "checkpoint_best.pt"
    active_label_config = str((extra_metadata or {}).get("label_config", "legacy"))
    model_deadline = (time.monotonic() + time_budget_sec) if time_budget_sec > 0 else None
    stop_reason = "completed_epochs"
    global_step = 0
    start_epoch = 0
    resume_chunk = 0
    best_val_f1 = -1.0
    no_improve_epochs = 0
    epoch_history: list[dict[str, Any]] = []
    if resume and not force and ckpt_last_path.is_file():
        ckpt = torch.load(ckpt_last_path, map_location=device, weights_only=False)
        compat_ok, compat_msg = validate_checkpoint_compatibility(
            ckpt,
            expected_classes=classes,
            expected_label_config=active_label_config,
            expected_model_version=model_version,
        )
        if not compat_ok:
            raise ValueError(f"CodeBERT incompatible checkpoint at {ckpt_last_path}: {compat_msg}")
        model.load_state_dict(ckpt["model_state"])
        optimizer.load_state_dict(ckpt["optimizer_state"])
        scheduler.load_state_dict(ckpt["scheduler_state"])
        if use_scaler and ckpt.get("scaler_state"):
            grad_scaler.load_state_dict(ckpt["scaler_state"])
        restore_random_state(ckpt.get("random_state"))
        start_epoch = int(ckpt.get("epoch", 0))
        resume_chunk = int(ckpt.get("next_chunk", 0))
        global_step = int(ckpt.get("global_step", 0))
        best_val_f1 = float(ckpt.get("best_val_f1", -1.0))
        no_improve_epochs = int(ckpt.get("no_improve_epochs", 0))
        epoch_history = list(ckpt.get("epoch_history", []))
        print(
            f"CodeBERT | resumed from epoch {start_epoch}/{epochs}, chunk {resume_chunk}, "
            f"global_step={global_step} (best_val_f1={best_val_f1:.4f})",
            flush=True,
        )

    def _chunk_static(c_idx: list[int]) -> np.ndarray:
        arr = np.asarray(raw_static[c_idx], dtype=np.float32)
        if use_static_features and feature_scaler is not None:
            return feature_scaler.transform(arr)
        return arr

    def _eval_codebert_chunked(idxs: list[int]) -> tuple[float, float, float, list[str], float]:
        if disk_dataset is None:
            loader = val_loader if idxs is val_indices else test_loader
            true_lbls = [examples[i]["label"] for i in idxs]
            return _evaluate_codebert(
                model, loader, true_lbls, classes, weights, device, use_amp, use_static_features, amp_dtype=amp_dtype
            )
        model.eval()
        total_l = 0.0
        b_cnt = 0
        preds: list[str] = []
        t0 = time.perf_counter()
        with torch.no_grad():
            for start in range(0, len(idxs), chunk_size):
                c_idx = idxs[start : start + chunk_size]
                c_static = _chunk_static(c_idx)
                c_ds = LazyCodeBERTDataset(
                    disk_dataset,
                    c_idx,
                    c_static,
                    [label_ids[examples[i]["label"]] for i in c_idx],
                    input_mode=input_mode,
                    tokenizer=tokenizer,
                    max_length=max_length,
                    static_by_local_idx=True,
                )
                c_loader = DataLoader(c_ds, batch_size=batch_size, shuffle=False, collate_fn=collate_fn, pin_memory=pin_mem)
                for batch in c_loader:
                    input_ids = batch["input_ids"].to(device, non_blocking=True)
                    attention_mask = batch["attention_mask"].to(device, non_blocking=True)
                    targets = batch["labels"].to(device, non_blocking=True)
                    with torch.amp.autocast("cuda", enabled=use_amp, dtype=amp_dtype):
                        if use_static_features:
                            static_feats = batch["static_features"].to(device, non_blocking=True)
                            logits = model(
                                input_ids=input_ids,
                                attention_mask=attention_mask,
                                static_features=static_feats,
                            )["logits"]
                        else:
                            logits = model(input_ids=input_ids, attention_mask=attention_mask).logits
                        loss = nn.functional.cross_entropy(logits, targets, weight=weights)
                    total_l += float(loss.detach())
                    b_cnt += 1
                    preds.extend(classes[i] for i in logits.argmax(dim=-1).tolist())
                del c_ds, c_loader, c_static
                _release_memory(device)
        infer_s = time.perf_counter() - t0
        true_lbls = [examples[i]["label"] for i in idxs]
        return (
            total_l / max(1, b_cnt),
            accuracy_score(true_lbls, preds),
            f1_score(true_lbls, preds, labels=classes, average="macro", zero_division=0),
            preds,
            infer_s,
        )

    avg_epoch_sec = 0.0
    for epoch in range(start_epoch, epochs):
        if model_deadline is not None:
            remaining_sec = model_deadline - time.monotonic()
            needed_sec = (avg_epoch_sec + 120.0) if avg_epoch_sec > 0 else 120.0
            if remaining_sec < needed_sec and epoch > start_epoch:
                stop_reason = "time_budget_reached"
                print(
                    f"CodeBERT | stopping safely before epoch {epoch + 1}/{epochs} "
                    f"(remaining={remaining_sec:.1f}s < needed={needed_sec:.1f}s)",
                    flush=True,
                )
                break
        epoch_t0 = time.perf_counter()
        model.train()
        total_loss = 0.0
        batch_count = 0
        processed = 0
        optimizer.zero_grad(set_to_none=True)

        if disk_dataset is not None:
            epoch_order = train_indices.copy()
            random.Random(42 + epoch).shuffle(epoch_order)
            total_chunks = max(1, (len(epoch_order) + chunk_size - 1) // chunk_size)
            for chunk_num, c_start in enumerate(range(0, len(epoch_order), chunk_size)):
                if epoch == start_epoch and chunk_num < resume_chunk:
                    processed += min(chunk_size, len(epoch_order) - c_start)
                    continue
                c_idx = _bucket_chunk_by_length(
                    disk_dataset,
                    epoch_order[c_start : c_start + chunk_size],
                    batch_size,
                    seed=42 + epoch * 10000 + chunk_num,
                )
                c_static = _chunk_static(c_idx)
                c_ds = LazyCodeBERTDataset(
                    disk_dataset,
                    c_idx,
                    c_static,
                    [label_ids[examples[i]["label"]] for i in c_idx],
                    input_mode=input_mode,
                    tokenizer=tokenizer,
                    max_length=max_length,
                    static_by_local_idx=True,
                )
                c_loader = DataLoader(c_ds, batch_size=batch_size, shuffle=False, collate_fn=collate_fn, pin_memory=pin_mem)
                progress_interval = max(1, len(c_loader) // 5)
                for step_idx, batch in enumerate(c_loader, start=1):
                    input_ids = batch["input_ids"].to(device, non_blocking=True)
                    attention_mask = batch["attention_mask"].to(device, non_blocking=True)
                    targets = batch["labels"].to(device, non_blocking=True)
                    with torch.amp.autocast("cuda", enabled=use_amp, dtype=amp_dtype):
                        if use_static_features:
                            static_feats = batch["static_features"].to(device, non_blocking=True)
                            logits = model(
                                input_ids=input_ids,
                                attention_mask=attention_mask,
                                static_features=static_feats,
                            )["logits"]
                        else:
                            logits = model(input_ids=input_ids, attention_mask=attention_mask).logits
                        loss = nn.functional.cross_entropy(logits, targets, weight=weights) / accum
                    if use_scaler:
                        grad_scaler.scale(loss).backward()
                    else:
                        loss.backward()

                    if step_idx % accum == 0 or step_idx == len(c_loader):
                        if use_scaler:
                            grad_scaler.unscale_(optimizer)
                        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                        if use_scaler:
                            grad_scaler.step(optimizer)
                            grad_scaler.update()
                        else:
                            optimizer.step()
                        scheduler.step()
                        optimizer.zero_grad(set_to_none=True)

                    total_loss += float(loss.detach()) * accum
                    batch_count += 1
                    processed += targets.size(0)
                    if step_idx % progress_interval == 0 or step_idx == len(c_loader):
                        print(
                            f"CodeBERT | epoch {epoch + 1}/{epochs} | chunk {chunk_num + 1}/{total_chunks} | "
                            f"train {processed}/{len(train_indices)} ({processed / len(train_indices):.1%}) | "
                            f"loss={total_loss / batch_count:.4f}",
                            flush=True,
                        )

                del c_ds, c_loader, c_static
                _release_memory(device)
                torch.save(
                    {
                        "epoch": epoch,
                        "next_chunk": chunk_num + 1,
                        "model_state": {k: v.detach().cpu() for k, v in model.state_dict().items()},
                        "optimizer_state": optimizer.state_dict(),
                        "scheduler_state": scheduler.state_dict(),
                        "scaler_state": grad_scaler.state_dict() if use_scaler else None,
                        "best_val_f1": best_val_f1,
                        "no_improve_epochs": no_improve_epochs,
                        "epoch_history": epoch_history,
                    },
                    ckpt_last_path,
                )
            resume_chunk = 0
        else:
            progress_interval = max(1, len(train_loader) // 10)
            for step_idx, batch in enumerate(train_loader, start=1):
                input_ids = batch["input_ids"].to(device, non_blocking=True)
                attention_mask = batch["attention_mask"].to(device, non_blocking=True)
                targets = batch["labels"].to(device, non_blocking=True)
                with torch.amp.autocast("cuda", enabled=use_amp, dtype=amp_dtype):
                    if use_static_features:
                        static_feats = batch["static_features"].to(device, non_blocking=True)
                        logits = model(
                            input_ids=input_ids,
                            attention_mask=attention_mask,
                            static_features=static_feats,
                        )["logits"]
                    else:
                        logits = model(input_ids=input_ids, attention_mask=attention_mask).logits
                    loss = nn.functional.cross_entropy(logits, targets, weight=weights) / accum
                if use_scaler:
                    grad_scaler.scale(loss).backward()
                else:
                    loss.backward()

                if step_idx % accum == 0 or step_idx == len(train_loader):
                    if use_scaler:
                        grad_scaler.unscale_(optimizer)
                    nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    if use_scaler:
                        grad_scaler.step(optimizer)
                        grad_scaler.update()
                    else:
                        optimizer.step()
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
        global_step += max(1, batch_count // accum)
        val_loss, val_acc, val_f1, val_preds, val_infer_sec = _eval_codebert_chunked(val_indices)
        val_true = [examples[i]["label"] for i in val_indices]
        val_cm = confusion_matrix(val_true, val_preds, labels=classes)
        val_cls_rep = classification_report(val_true, val_preds, labels=classes, output_dict=True, zero_division=0)
        val_pred_dist = compute_prediction_distribution(val_preds, classes)
        val_warnings = check_low_recall_warnings(val_cls_rep, classes)
        epoch_sec = time.perf_counter() - epoch_t0
        avg_epoch_sec = epoch_sec if avg_epoch_sec <= 0 else (0.6 * epoch_sec + 0.4 * avg_epoch_sec)
        epoch_record = {
            "epoch": epoch + 1,
            "train_loss": round(train_loss, 4),
            "val_loss": round(val_loss, 4),
            "val_accuracy": round(val_acc, 4),
            "val_macro_f1": round(val_f1, 4),
            "val_pred_distribution": val_pred_dist,
            "val_low_recall_warnings": val_warnings,
            "val_per_class": {
                c: {
                    "precision": round(float(val_cls_rep.get(c, {}).get("precision", 0.0)), 4),
                    "recall": round(float(val_cls_rep.get(c, {}).get("recall", 0.0)), 4),
                    "f1": round(float(val_cls_rep.get(c, {}).get("f1-score", 0.0)), 4),
                }
                for c in classes
            },
            "epoch_sec": round(epoch_sec, 2),
            "val_sec": round(val_infer_sec, 2),
        }
        epoch_history.append(epoch_record)
        print(
            f"CodeBERT | Epoch {epoch + 1}/{epochs} summary | "
            f"train_loss={train_loss:.4f} | val_loss={val_loss:.4f} | "
            f"val_acc={val_acc:.4f} | val_macro_f1={val_f1:.4f} | time={epoch_sec:.1f}s",
            flush=True,
        )
        print(f"CodeBERT | Val CM (labels={classes}):\n{val_cm}", flush=True)
        for w in val_warnings:
            print(f"CodeBERT | {w}", flush=True)
        if val_f1 > best_val_f1:
            best_val_f1 = val_f1
            _atomic_torch_save({k: v.detach().cpu() for k, v in model.state_dict().items()}, ckpt_best_path)
            no_improve_epochs = 0
        else:
            no_improve_epochs += 1

        _atomic_torch_save(
            {
                "epoch": epoch + 1,
                "next_chunk": 0,
                "global_step": global_step,
                "model_state": {k: v.detach().cpu() for k, v in model.state_dict().items()},
                "optimizer_state": optimizer.state_dict(),
                "scheduler_state": scheduler.state_dict(),
                "scaler_state": grad_scaler.state_dict() if use_scaler else None,
                "best_val_f1": best_val_f1,
                "no_improve_epochs": no_improve_epochs,
                "early_stopping_state": {"patience": early_stopping_patience, "no_improve_epochs": no_improve_epochs},
                "random_state": capture_random_state(),
                "classes": classes,
                "label_config": active_label_config,
                "model_version": model_version,
                "epoch_history": epoch_history,
            },
            ckpt_last_path,
        )
        if early_stopping_patience > 0 and no_improve_epochs >= early_stopping_patience:
            stop_reason = "early_stopping"
            print(
                f"CodeBERT | Early stopping at epoch {epoch + 1} (no val_macro_f1 improvement for {no_improve_epochs} epochs)",
                flush=True,
            )
            break

    training_time_sec = round(time.perf_counter() - train_start, 3)
    if ckpt_best_path.is_file():
        model.load_state_dict(torch.load(ckpt_best_path, map_location=device, weights_only=True))

    test_true = [examples[i]["label"] for i in test_indices]
    _, _, _, predictions, infer_sec = _eval_codebert_chunked(test_indices)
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
        "stop_reason": stop_reason,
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
    del model, optimizer, scheduler
    _release_memory(device)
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
    early_stopping_patience: int = 2,
    seed: int = 42,
    extra_metadata: dict[str, Any] | None = None,
    disk_dataset: DiskBackedCodeNetDataset | None = None,
    resume: bool = True,
    force: bool = False,
    chunk_size: int = 20000,
    time_budget_sec: float = 0.0,
) -> dict[str, Any]:
    model_dir = output_dir / "astnn"
    model_dir.mkdir(parents=True, exist_ok=True)
    stop_reason = "completed_epochs"
    if extra_metadata and "stratified_sampling" in extra_metadata:
        np.save(model_dir / "selected_train_indices.npy", np.asarray(train_indices, dtype=np.int64))
        np.save(model_dir / "selected_val_indices.npy", np.asarray(val_indices, dtype=np.int64))
    metrics_file = model_dir / "metrics.json"
    if not force and resume and metrics_file.is_file():
        print(f"ASTNN | skipping (already completed): {metrics_file}", flush=True)
        return json.loads(metrics_file.read_text(encoding="utf-8"))

    print("ASTNN | initializing tree-sitter-cpp parser and AST vocabulary...", flush=True)
    parser = create_cpp_parser()
    ast_chunk_size = max(1, min(int(chunk_size), 50000))

    if disk_dataset is not None:
        ckpt_last_path = model_dir / "checkpoint_last.pt"
        ckpt_best_path = model_dir / "checkpoint_best.pt"
        resuming_ckpt: dict[str, Any] | None = None
        if resume and not force and ckpt_last_path.is_file():
            resuming_ckpt = torch.load(ckpt_last_path, map_location=device, weights_only=False)

        if resuming_ckpt is not None and "vocabulary" in resuming_ckpt:
            vocabulary = dict(resuming_ckpt["vocabulary"])
            w2v_weights = None
            print(f"ASTNN | loaded vocabulary from checkpoint (size={len(vocabulary)})", flush=True)
        else:
            vocab_sample_limit = min(len(train_indices), 100000)
            vocab_indices = (
                train_indices
                if len(train_indices) <= vocab_sample_limit
                else random.Random(seed).sample(train_indices, vocab_sample_limit)
            )
            vocab_counts: Counter[str] = Counter()
            for start in range(0, len(vocab_indices), 5000):
                chunk_codes = [disk_dataset.get_code(i) for i in vocab_indices[start : start + 5000]]
                for seq in extract_ast_token_sequences(chunk_codes, parser):
                    vocab_counts.update(seq)
                del chunk_codes
            vocabulary = {
                token: idx
                for idx, token in enumerate(sorted({ASTNN_UNKNOWN_TOKEN, *vocab_counts.keys()}))
            }
            del vocab_counts, vocab_indices
            _release_memory(device)
            print(f"ASTNN | vocabulary size={len(vocabulary)} (min_count=1, <UNK>={ASTNN_UNKNOWN_TOKEN})", flush=True)

            print("ASTNN | pretraining Word2Vec embeddings on C++ AST node sequences...", flush=True)
            w2v_sample_indices = (
                train_indices[:10000]
                if len(train_indices) <= 10000
                else random.Random(seed).sample(train_indices, 10000)
            )
            w2v_codes = [disk_dataset.get_code(i) for i in w2v_sample_indices]
            ast_sequences = extract_ast_token_sequences(w2v_codes, parser)
            w2v_weights = pretrain_ast_word2vec(ast_sequences, vocabulary, device=device, seed=seed)
            del w2v_codes, ast_sequences, w2v_sample_indices
            _release_memory(device)

        raw_static = disk_dataset.static_features
        feature_scaler: StaticFeatureScaler | None = None
        if use_static_features:
            feature_scaler = _fit_static_scaler_chunked(raw_static, train_indices, ast_chunk_size)
            static_dim = len(STATIC_FEATURE_NAMES)
            model_version = ASTNN_STATIC_VERSION
        else:
            static_dim = 0
            model_version = ASTNN_BASELINE_VERSION

        label_ids = {label: index for index, label in enumerate(classes)}
        pin_mem = device.type == "cuda"
        model = ASTNNClassifier(
            len(vocabulary),
            len(classes),
            pretrained_embeddings=w2v_weights,
            static_feature_dim=static_dim,
        ).to(device)
        optimizer = AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
        scheduler = ReduceLROnPlateau(optimizer, mode="max", factor=0.5, patience=1)
        weights = (
            _class_weights([examples[i]["label"] for i in train_indices], classes, device)
            if use_class_weights
            else None
        )

        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        train_start = time.perf_counter()

        start_epoch = 0
        resume_chunk = 0
        best_val_f1 = -1.0
        epochs_without_improvement = 0
        epoch_history: list[dict[str, Any]] = []
        if resuming_ckpt is not None:
            model.load_state_dict(resuming_ckpt["model_state"])
            optimizer.load_state_dict(resuming_ckpt["optimizer_state"])
            scheduler.load_state_dict(resuming_ckpt["scheduler_state"])
            start_epoch = int(resuming_ckpt.get("epoch", 0))
            resume_chunk = int(resuming_ckpt.get("next_chunk", 0))
            best_val_f1 = float(resuming_ckpt.get("best_val_f1", -1.0))
            epochs_without_improvement = int(resuming_ckpt.get("epochs_without_improvement", 0))
            epoch_history = list(resuming_ckpt.get("epoch_history", []))
            if "rng_state" in resuming_ckpt:
                rng_st = resuming_ckpt["rng_state"]
                if "python" in rng_st:
                    random.setstate(rng_st["python"])
                if "numpy" in rng_st:
                    np.random.set_state(rng_st["numpy"])
                if "torch" in rng_st:
                    torch.set_rng_state(rng_st["torch"].cpu())
            print(
                f"ASTNN | resumed from epoch {start_epoch}/{epochs}, chunk {resume_chunk} "
                f"(best_val_f1={best_val_f1:.4f}, no_improve={epochs_without_improvement})",
                flush=True,
            )
            del resuming_ckpt

        ast_cache = _ASTDiskCache(
            model_dir / "ast_cache",
            len(disk_dataset),
            signature={
                "format": "flat_int32_v2",
                "vocab_size": len(vocabulary),
                "num_samples": len(disk_dataset),
                "seed": seed,
                "train_count": len(train_indices),
            },
        )
        dataset_config_meta = {
            "label_config": (extra_metadata or {}).get("label_config", "legacy"),
            "eval_mode": (extra_metadata or {}).get("eval_mode", "unseen_problem"),
            "balance_strategy": (extra_metadata or {}).get("balance_strategy", "none"),
            "train_count": len(train_indices),
            "val_count": len(val_indices),
            "test_count": len(test_indices),
            "use_static_features": use_static_features,
            "batch_size": batch_size,
            "seed": seed,
        }

        def _checkpoint_payload(ep: int, nxt_chunk: int) -> dict[str, Any]:
            return {
                "epoch": ep,
                "next_chunk": nxt_chunk,
                "model_state": {k: v.detach().cpu() for k, v in model.state_dict().items()},
                "optimizer_state": optimizer.state_dict(),
                "scheduler_state": scheduler.state_dict(),
                "best_val_f1": best_val_f1,
                "epochs_without_improvement": epochs_without_improvement,
                "epoch_history": epoch_history,
                "vocabulary": vocabulary,
                "classes": classes,
                "dataset_config": dataset_config_meta,
                "rng_state": {
                    "python": random.getstate(),
                    "numpy": np.random.get_state(),
                    "torch": torch.get_rng_state(),
                },
            }

        def _build_chunk_ast_loader(
            c_idx: list[int],
            shuffle_flag: bool,
            *,
            use_cache: bool = True,
            eval_batch_size: int | None = None,
        ) -> tuple[DataLoader[dict[str, Any]] | None, list[str]]:
            c_trees: list[list[Any]] = []
            c_kept_pos: list[int] = []
            c_labels: list[int] = []
            c_true_lbls: list[str] = []
            for i in c_idx:
                if use_cache and ast_cache.has(i):
                    trees = ast_cache.get(i)
                else:
                    trees = encode_ast(disk_dataset.get_code(i), vocabulary, parser, allow_empty=True)
                    if use_cache:
                        ast_cache.put(i, trees)
                if len(trees) > 0:
                    c_trees.append(trees)
                    c_kept_pos.append(i)
                    lbl = examples[i]["label"]
                    c_labels.append(label_ids[lbl])
                    c_true_lbls.append(lbl)
            if use_cache and ast_cache._dirty:
                ast_cache.flush_index()
            if not c_trees:
                return None, []
            arr = np.asarray(raw_static[c_kept_pos], dtype=np.float32)
            c_static = feature_scaler.transform(arr) if (use_static_features and feature_scaler is not None) else arr
            ds = ASTNNDataset(c_trees, c_static, c_labels)
            bs = eval_batch_size or batch_size
            loader = DataLoader(ds, batch_size=bs, shuffle=shuffle_flag, collate_fn=collate_astnn_batch, pin_memory=False)
            return loader, c_true_lbls

        def _eval_astnn_chunked(idxs: list[int], *, use_cache: bool = True) -> tuple[float, float, float, list[str], float, list[str]]:
            model.eval()
            total_l = 0.0
            b_cnt = 0
            preds: list[str] = []
            true_lbls: list[str] = []
            t0 = time.perf_counter()
            eval_bs = max(batch_size, min(batch_size * 2, 256))
            with torch.no_grad():
                for c_start in range(0, len(idxs), ast_chunk_size):
                    c_idx = idxs[c_start : c_start + ast_chunk_size]
                    c_loader, c_true = _build_chunk_ast_loader(c_idx, False, use_cache=use_cache, eval_batch_size=eval_bs)
                    if c_loader is None:
                        continue
                    true_lbls.extend(c_true)
                    for batch in c_loader:
                        targets = batch["labels"].to(device, non_blocking=True)
                        static_feats = batch["static_features"].to(device, non_blocking=True) if use_static_features else None
                        logits = model(batch["ast_trees"], static_features=static_feats)
                        loss = nn.functional.cross_entropy(logits, targets, weight=weights)
                        total_l += float(loss.detach())
                        b_cnt += 1
                        preds.extend(classes[i] for i in logits.argmax(dim=-1).tolist())
                    del c_loader
                    _release_memory(device)
            infer_s = time.perf_counter() - t0
            return (
                total_l / max(1, b_cnt),
                accuracy_score(true_lbls, preds),
                f1_score(true_lbls, preds, labels=classes, average="macro", zero_division=0),
                preds,
                infer_s,
                true_lbls,
            )

        model_deadline = (time.monotonic() + time_budget_sec) if time_budget_sec > 0 else None
        active_label_config = str((extra_metadata or {}).get("label_config", "legacy"))
        stop_reason = "completed_epochs"
        avg_epoch_sec = 0.0
        total_train_samples_seen = 0
        for epoch in range(start_epoch, epochs):
            if model_deadline is not None:
                remaining_sec = model_deadline - time.monotonic()
                needed_sec = (avg_epoch_sec + 120.0) if avg_epoch_sec > 0 else 120.0
                if remaining_sec < needed_sec and epoch > start_epoch:
                    stop_reason = "time_budget_reached"
                    print(
                        f"ASTNN | stopping safely before epoch {epoch + 1}/{epochs} "
                        f"(remaining={remaining_sec:.1f}s < needed={needed_sec:.1f}s)",
                        flush=True,
                    )
                    break
            epoch_t0 = time.perf_counter()
            model.train()
            total_loss = 0.0
            batch_count = 0
            processed = 0
            epoch_order = train_indices.copy()
            random.Random(seed + epoch).shuffle(epoch_order)
            total_chunks = max(1, (len(epoch_order) + ast_chunk_size - 1) // ast_chunk_size)

            for chunk_num, c_start in enumerate(range(0, len(epoch_order), ast_chunk_size)):
                if epoch == start_epoch and chunk_num < resume_chunk:
                    processed += min(ast_chunk_size, len(epoch_order) - c_start)
                    continue
                c_idx = _bucket_chunk_by_length(
                    disk_dataset,
                    epoch_order[c_start : c_start + ast_chunk_size],
                    batch_size,
                    seed=seed + epoch * 1000 + chunk_num,
                )
                c_loader, _ = _build_chunk_ast_loader(c_idx, False, use_cache=True)
                if c_loader is not None:
                    progress_interval = max(1, len(c_loader) // 5)
                    for step_idx, batch in enumerate(c_loader, start=1):
                        targets = batch["labels"].to(device, non_blocking=True)
                        static_feats = batch["static_features"].to(device, non_blocking=True) if use_static_features else None
                        optimizer.zero_grad(set_to_none=True)
                        logits = model(batch["ast_trees"], static_features=static_feats)
                        loss = nn.functional.cross_entropy(logits, targets, weight=weights)
                        loss.backward()
                        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                        optimizer.step()
                        total_loss += float(loss.detach())
                        batch_count += 1
                        processed += targets.size(0)
                        total_train_samples_seen += targets.size(0)
                        if step_idx % progress_interval == 0 or step_idx == len(c_loader):
                            elapsed = max(1e-6, time.perf_counter() - train_start)
                            print(
                                f"ASTNN | epoch {epoch + 1}/{epochs} | chunk {chunk_num + 1}/{total_chunks} | "
                                f"train {processed}/{len(train_indices)} ({processed / len(train_indices):.1%}) | "
                                f"loss={total_loss / batch_count:.4f} | {total_train_samples_seen / elapsed:.1f} samples/s",
                                flush=True,
                            )
                del c_loader
                _release_memory(device)
                _atomic_torch_save(_checkpoint_payload(epoch, chunk_num + 1), ckpt_last_path)
            resume_chunk = 0

            train_loss = total_loss / max(1, batch_count)
            val_loss, val_acc, val_f1, _, val_sec, _ = _eval_astnn_chunked(val_indices, use_cache=True)
            scheduler.step(val_f1)
            epoch_record = {
                "epoch": epoch + 1,
                "train_loss": round(train_loss, 4),
                "val_loss": round(val_loss, 4),
                "val_accuracy": round(val_acc, 4),
                "val_macro_f1": round(val_f1, 4),
                "val_sec": round(val_sec, 2),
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
            if val_f1 > best_val_f1:
                best_val_f1 = val_f1
                epochs_without_improvement = 0
                _atomic_torch_save({k: v.detach().cpu() for k, v in model.state_dict().items()}, ckpt_best_path)
            else:
                epochs_without_improvement += 1

            _atomic_torch_save(_checkpoint_payload(epoch + 1, 0), ckpt_last_path)
            epoch_sec = time.perf_counter() - epoch_t0
            avg_epoch_sec = epoch_sec if avg_epoch_sec <= 0 else (0.6 * epoch_sec + 0.4 * avg_epoch_sec)
            if early_stopping_patience > 0 and epochs_without_improvement >= early_stopping_patience:
                stop_reason = "early_stopping"
                print(
                    f"ASTNN | early stopping triggered at epoch {epoch + 1} "
                    f"(no improvement for {epochs_without_improvement} epochs, best_val_f1={best_val_f1:.4f})",
                    flush=True,
                )
                break

        training_time_sec = round(time.perf_counter() - train_start, 3)
        ast_cache.close()
        if ckpt_best_path.is_file():
            model.load_state_dict(torch.load(ckpt_best_path, map_location=device, weights_only=True))

        _, _, _, predictions, infer_sec, test_true = _eval_astnn_chunked(test_indices, use_cache=False)
        peak_cuda_mb = (
            round(torch.cuda.max_memory_allocated(device) / (1024 * 1024), 2)
            if device.type == "cuda"
            else 0.0
        )
        _atomic_torch_save(model.state_dict(), model_dir / "model.pt")
    else:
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
        valid_train = [i for i in train_indices if len(encoded[i]) > 0]
        valid_val = [i for i in val_indices if len(encoded[i]) > 0]
        valid_test = [i for i in test_indices if len(encoded[i]) > 0]

        if dropped_empty_ast:
            print(f"ASTNN | dropped {dropped_empty_ast} samples with empty parsed AST (len(ast_blocks) == 0)", flush=True)
        if not valid_train or not valid_val or not valid_test:
            raise ValueError("ASTNN has insufficient samples after dropping empty ASTs.")

        raw_static = extract_and_cache_static_features(
            examples, cache_path=output_dir / "static_features_cache.json"
        )
        feature_scaler = None
        if use_static_features:
            feature_scaler = StaticFeatureScaler().fit(np.asarray(raw_static[valid_train], dtype=np.float32))
            scaled_static = feature_scaler.transform(np.asarray(raw_static, dtype=np.float32))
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

        train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, collate_fn=collate_astnn_batch, pin_memory=False)
        val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, collate_fn=collate_astnn_batch, pin_memory=False)
        test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False, collate_fn=collate_astnn_batch, pin_memory=False)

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

        ckpt_last_path = model_dir / "checkpoint_last.pt"
        ckpt_best_path = model_dir / "checkpoint_best.pt"
        start_epoch = 0
        best_val_f1 = -1.0
        epoch_history = []
        if resume and not force and ckpt_last_path.is_file():
            ckpt = torch.load(ckpt_last_path, map_location=device, weights_only=False)
            model.load_state_dict(ckpt["model_state"])
            optimizer.load_state_dict(ckpt["optimizer_state"])
            scheduler.load_state_dict(ckpt["scheduler_state"])
            start_epoch = int(ckpt.get("epoch", 0))
            best_val_f1 = float(ckpt.get("best_val_f1", -1.0))
            epoch_history = list(ckpt.get("epoch_history", []))
            print(f"ASTNN | resumed from epoch {start_epoch}/{epochs} (best_val_f1={best_val_f1:.4f})", flush=True)

        val_true = [examples[i]["label"] for i in valid_val]

        for epoch in range(start_epoch, epochs):
            model.train()
            total_loss = 0.0
            batch_count = 0
            processed = 0
            progress_interval = max(1, len(train_loader) // 10)
            for batch in train_loader:
                targets = batch["labels"].to(device, non_blocking=True)
                static_feats = batch["static_features"].to(device, non_blocking=True) if use_static_features else None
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
                torch.save({k: v.detach().cpu() for k, v in model.state_dict().items()}, ckpt_best_path)

            torch.save(
                {
                    "epoch": epoch + 1,
                    "model_state": {k: v.detach().cpu() for k, v in model.state_dict().items()},
                    "optimizer_state": optimizer.state_dict(),
                    "scheduler_state": scheduler.state_dict(),
                    "best_val_f1": best_val_f1,
                    "epoch_history": epoch_history,
                },
                ckpt_last_path,
            )

        training_time_sec = round(time.perf_counter() - train_start, 3)
        if ckpt_best_path.is_file():
            model.load_state_dict(torch.load(ckpt_best_path, map_location=device, weights_only=True))

        test_true = [examples[i]["label"] for i in valid_test]
        _, _, _, predictions, infer_sec = _evaluate_astnn(
            model, test_loader, test_true, classes, weights, device, use_static_features
        )
        peak_cuda_mb = (
            round(torch.cuda.max_memory_allocated(device) / (1024 * 1024), 2)
            if device.type == "cuda"
            else 0.0
        )
        torch.save(model.state_dict(), model_dir / "model.pt")
        del train_loader, val_loader, test_loader, train_ds, val_ds, test_ds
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

    weighted_f1 = round(
        f1_score(test_true, predictions, labels=classes, average="weighted", zero_division=0),
        4,
    )
    total_eval_samples = len(test_true)
    merged_meta = {
        **(extra_metadata or {}),
        "model_version": model_version,
        "use_static_features": use_static_features,
        "stop_reason": stop_reason,
        "train_count": len(train_indices),
        "val_count": len(val_indices),
        "test_count": total_eval_samples,
        "weighted_f1": weighted_f1,
        "training_time_sec": training_time_sec,
        "inference_time_sec": round(infer_sec, 4),
        "eval_throughput_samples_per_sec": round(total_eval_samples / max(1e-6, infer_sec), 2),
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
    del model, optimizer, scheduler
    _release_memory(device)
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
        parser.add_argument("--grad-accum-steps", type=int, default=1)
        parser.add_argument("--gradient-checkpointing", action="store_true")
    parser.add_argument("--early-stopping-patience", type=int, default=2)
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
    parser.add_argument(
        "--cache-dir",
        type=Path,
        default=None,
        help="Optional directory for shared disk-backed dataset cache",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-train even if metrics.json already exists",
    )
    parser.add_argument(
        "--no-resume",
        action="store_true",
        help="Do not resume from epoch checkpoints",
    )
    parser.add_argument(
        "--chunk-size",
        type=int,
        default=50000,
        help="Number of samples per chunk when streaming from disk cache (default: 50000)",
    )
    parser.add_argument(
        "--time-budget-sec",
        type=float,
        default=0.0,
        help="Optional wall-clock budget in seconds for this model (0 means unlimited)",
    )
    args = parser.parse_args()
    if args.epochs < 1 or args.batch_size < 1 or args.chunk_size < 1:
        parser.error("epochs, batch-size, and chunk-size must be positive")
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
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    print(f"Training device: {device}", flush=True)

    resolved_config = resolve_label_config_name(args.label_config)
    use_disk_cache = args.cache_dir is not None or args.dataset.is_dir()
    disk_dataset: DiskBackedCodeNetDataset | None = None
    examples: list[dict[str, Any]]
    if use_disk_cache:
        cache_dir = args.cache_dir or (args.output_dir / "dataset_cache")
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
        counts = Counter(sample["label"] for sample in examples)
        if len(counts) < 2 or min(counts.values(), default=0) < 2:
            disk_dataset.close()
            parser.error("Dataset cần ít nhất 2 nhãn và mỗi nhãn có ít nhất 2 mẫu.")
    else:
        examples = load_examples(
            args.dataset,
            args.folder_fraction,
            args.folder_batch_size,
            args.seed,
            args.io_workers,
            args.max_per_label,
            include_rare_labels=args.include_rare_labels,
            label_config=resolved_config,
            load_hashes=(args.eval_mode == "known_problem"),
        )
    if args.max_samples > 0 and len(examples) > args.max_samples:
        rng = random.Random(args.seed)
        chosen = sorted(rng.sample(range(len(examples)), args.max_samples))
        examples = [examples[i] for i in chosen]
        print(f"Deterministically sampled {len(examples)} examples (--max-samples {args.max_samples})", flush=True)

    kept_indices, classes, label_filter_stats = filter_indices_by_label_config(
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
            f"Dataset filter | label_config='{resolved_config}' kept {len(kept_indices)}/{len(examples)} "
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
            f"Stratified train sampling: {sum(tr_before.values())} -> {len(raw_train_idx)} "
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
            f"Stratified val sampling: {sum(val_before.values())} -> {len(val_idx)} "
            f"(before={val_before}, after={val_after})",
            flush=True,
        )
    dist_before = compute_label_distribution(raw_train_idx, examples)
    train_idx = balance_train_indices(
        raw_train_idx, examples, seed=args.seed, strategy=args.balance_strategy
    )
    dist_after = compute_label_distribution(train_idx, examples)
    split_summary = summarize_split(examples, raw_train_idx, val_idx, test_idx, split_name)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    extra_meta: dict[str, Any] = {
        "label_config": resolved_config or "legacy",
        "label_filter_stats": label_filter_stats,
        "eval_mode": args.eval_mode,
        "balance_strategy": args.balance_strategy,
        "split": split_name,
        "split_summary": split_summary,
        "distribution_before_sampling": dist_before,
        "distribution_after_sampling": dist_after,
        **({"stratified_sampling": stratified_meta} if stratified_meta else {}),
    }
    report: dict[str, Any] = {
        "dataset": str(args.dataset),
        "label_config": resolved_config or "legacy",
        "label_filter_stats": label_filter_stats,
        "eval_mode": args.eval_mode,
        "balance_strategy": args.balance_strategy,
        "sample_count": len(kept_indices),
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
        f"kept={len(kept_indices)}/{len(examples)} | train={len(train_idx)} (from {len(raw_train_idx)}) | "
        f"val={len(val_idx)} | test={len(test_idx)} | labels={classes}",
        flush=True,
    )

    use_cw = args.balance_strategy == "class_weight"
    cw_map = (
        compute_inv_sqrt_class_weights([examples[i]["label"] for i in train_idx], classes)
        if use_cw
        else None
    )
    if cw_map is not None:
        extra_meta["class_weight_formula"] = "inv_sqrt_freq_mean1"
        extra_meta["class_weights"] = {k: round(v, 6) for k, v in cw_map.items()}
        report["class_weight_formula"] = "inv_sqrt_freq_mean1"
        report["class_weights"] = extra_meta["class_weights"]
    else:
        extra_meta["class_weight_formula"] = "none"
        report["class_weight_formula"] = "none"
    pooling = getattr(args, "pooling", "mean")
    input_mode = getattr(args, "input_mode", "legacy")
    patience = getattr(args, "early_stopping_patience", 2)
    grad_accum = getattr(args, "grad_accum_steps", 1)
    grad_ckpt = getattr(args, "gradient_checkpointing", False)
    resume_flag = not args.no_resume
    trainers = {
        "codebert": lambda: train_codebert(
            examples, train_idx, val_idx, test_idx, classes, args.output_dir,
            device, args.epochs, args.batch_size, args.max_length, args.codebert_model,
            lr=args.codebert_lr, use_class_weights=use_cw,
            use_static_features=args.use_static_features, pooling=pooling,
            input_mode=input_mode, early_stopping_patience=patience,
            grad_accum_steps=grad_accum, gradient_checkpointing=grad_ckpt,
            extra_metadata=extra_meta,
            disk_dataset=disk_dataset,
            resume=resume_flag,
            force=args.force,
            chunk_size=args.chunk_size,
            time_budget_sec=float(args.time_budget_sec),
        ),
        "astnn": lambda: train_astnn(
            examples, train_idx, val_idx, test_idx, classes, args.output_dir,
            device, args.epochs, args.batch_size,
            use_class_weights=use_cw, use_static_features=args.use_static_features,
            early_stopping_patience=patience, seed=args.seed,
            extra_metadata=extra_meta,
            disk_dataset=disk_dataset,
            resume=resume_flag,
            force=args.force,
            chunk_size=args.chunk_size,
            time_budget_sec=float(args.time_budget_sec),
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
        _release_memory(device)

    if disk_dataset is not None:
        disk_dataset.close()

    report_path = args.output_dir / "comparison.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Comparison report: {report_path}")
    for result in report["results"]:
        print(f'{result["model"]}: accuracy={result["accuracy"]:.4f} '
              f'macro_f1={result["macro_f1"]:.4f}')


if __name__ == "__main__":
    main()
