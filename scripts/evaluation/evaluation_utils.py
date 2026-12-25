"""Shared evaluation metrics, confusion-pair diagnostics, and RNG/checkpoint helpers."""
from __future__ import annotations

import random
from collections import Counter
from typing import Any

import numpy as np

KEY_CONFUSION_PAIRS: tuple[tuple[str, str], ...] = (
    ("wrong_answer", "presentation_error"),
    ("wrong_answer", "runtime_error"),
    ("runtime_error", "time_limit_exceeded"),
    ("time_limit_exceeded", "memory_limit_exceeded"),
    ("memory_limit_exceeded", "output_limit_exceeded"),
)


def compute_inv_sqrt_class_weights(
    labels: list[str] | np.ndarray,
    classes: list[str],
) -> dict[str, float]:
    """
    Compute inverse square root frequency class weights:
        w_i = (1 / sqrt(f_i)) / mean_j(1 / sqrt(f_j))
    Normalized so that the arithmetic mean of the returned weights equals 1.0.
    """
    counts = Counter(str(x) for x in labels)
    total = sum(counts.get(c, 0) for c in classes)
    if total <= 0:
        return {c: 1.0 for c in classes}
    raw: dict[str, float] = {}
    for c in classes:
        cnt = counts.get(c, 0)
        if cnt <= 0:
            raise ValueError(f"Class '{c}' has zero samples in training split; cannot compute inv_sqrt weight.")
        freq = cnt / total
        raw[c] = 1.0 / float(np.sqrt(freq))
    mean_w = sum(raw.values()) / max(1, len(raw))
    return {c: float(raw[c] / mean_w) for c in classes}


def compute_prediction_distribution(
    predicted_labels: list[str],
    classes: list[str],
) -> dict[str, dict[str, float | int]]:
    """Return count and ratio of predicted labels per class."""
    total = max(1, len(predicted_labels))
    counts = Counter(predicted_labels)
    return {
        c: {
            "count": int(counts.get(c, 0)),
            "ratio": round(counts.get(c, 0) / total, 4),
        }
        for c in classes
    }


def check_low_recall_warnings(
    cls_report_dict: dict[str, Any],
    classes: list[str],
    threshold: float = 0.05,
) -> list[str]:
    """Warn if any class collapses to near-zero recall."""
    warnings: list[str] = []
    for c in classes:
        metrics = cls_report_dict.get(c) or {}
        recall = float(metrics.get("recall", 0.0))
        if recall < threshold:
            warnings.append(
                f"LOW_RECALL_WARNING: class '{c}' recall={recall:.4f} < {threshold:.2f}"
            )
    return warnings


def calibrate_class_multipliers(
    val_probs: np.ndarray,
    val_true_ids: np.ndarray,
    classes: list[str],
    *,
    grid: tuple[float, ...] = (0.7, 0.85, 1.0, 1.15, 1.3, 1.5),
    min_improvement: float = 0.005,
) -> dict[str, Any]:
    """
    Search per-class probability multipliers strictly on the validation set.
    Only returns calibrated multipliers if Macro-F1 improves by at least min_improvement.
    """
    from sklearn.metrics import f1_score

    probs = np.asarray(val_probs, dtype=np.float64)
    y_true = np.asarray(val_true_ids, dtype=int)
    num_classes = len(classes)

    base_preds = probs.argmax(axis=1)
    base_f1 = float(f1_score(y_true, base_preds, labels=list(range(num_classes)), average="macro", zero_division=0))

    best_mult = np.ones(num_classes, dtype=np.float64)
    best_f1 = base_f1

    # Coordinate ascent over validation set (fast, deterministic, avoids overfitting)
    for _ in range(2):
        for c_idx in range(num_classes):
            cur_best_val = best_mult[c_idx]
            for cand in grid:
                trial = best_mult.copy()
                trial[c_idx] = cand
                preds = (probs * trial).argmax(axis=1)
                score = float(f1_score(y_true, preds, labels=list(range(num_classes)), average="macro", zero_division=0))
                if score > best_f1:
                    best_f1 = score
                    cur_best_val = cand
            best_mult[c_idx] = cur_best_val

    applied = (best_f1 - base_f1) >= min_improvement
    chosen = best_mult if applied else np.ones(num_classes, dtype=np.float64)
    return {
        "applied": bool(applied),
        "val_macro_f1_before": round(base_f1, 4),
        "val_macro_f1_after": round(best_f1 if applied else base_f1, 4),
        "improvement": round(best_f1 - base_f1, 4),
        "multipliers": {classes[i]: round(float(chosen[i]), 4) for i in range(num_classes)},
    }


def build_confused_pair_report(
    cm: np.ndarray | list[list[int]],
    classes: list[str],
) -> dict[str, Any]:
    """Summarize both target confusion pairs and the top observed off-diagonal errors."""
    matrix = np.asarray(cm, dtype=int)
    idx_map = {label: i for i, label in enumerate(classes)}

    target_pairs: dict[str, Any] = {}
    for a, b in KEY_CONFUSION_PAIRS:
        key = f"{a}__vs__{b}"
        if a not in idx_map or b not in idx_map:
            missing = [x for x in (a, b) if x not in idx_map]
            target_pairs[key] = {
                "available": False,
                "reason": f"Label(s) not present in this dataset/config: {missing}",
            }
            continue
        ia, ib = idx_map[a], idx_map[b]
        a_as_b = int(matrix[ia, ib])
        b_as_a = int(matrix[ib, ia])
        a_total = int(matrix[ia].sum())
        b_total = int(matrix[ib].sum())
        target_pairs[key] = {
            "available": True,
            f"{a}_predicted_as_{b}": a_as_b,
            f"{a}_confusion_rate": round(a_as_b / max(1, a_total), 4),
            f"{b}_predicted_as_{a}": b_as_a,
            f"{b}_confusion_rate": round(b_as_a / max(1, b_total), 4),
            "combined_errors": a_as_b + b_as_a,
        }

    off_diag: list[dict[str, Any]] = []
    for i, true_lbl in enumerate(classes):
        row_sum = int(matrix[i].sum())
        for j, pred_lbl in enumerate(classes):
            if i == j:
                continue
            count = int(matrix[i, j])
            if count > 0:
                off_diag.append(
                    {
                        "true_label": true_lbl,
                        "predicted_label": pred_lbl,
                        "count": count,
                        "row_rate": round(count / max(1, row_sum), 4),
                    }
                )
    off_diag.sort(key=lambda item: item["count"], reverse=True)

    return {
        "target_pairs": target_pairs,
        "top_confusion_pairs": off_diag[:10],
    }


def capture_random_state() -> dict[str, Any]:
    """Capture Python, NumPy, and PyTorch RNG states for deterministic resume."""
    state: dict[str, Any] = {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
    }
    try:
        import torch

        state["torch_cpu"] = torch.get_rng_state()
        if torch.cuda.is_available():
            state["torch_cuda"] = torch.cuda.get_rng_state_all()
    except Exception:
        pass
    return state


def restore_random_state(state: dict[str, Any] | None) -> None:
    """Restore RNG states captured by capture_random_state()."""
    if not state:
        return
    if "python" in state:
        try:
            random.setstate(state["python"])
        except Exception:
            pass
    if "numpy" in state:
        try:
            np.random.set_state(state["numpy"])
        except Exception:
            pass
    try:
        import torch

        if "torch_cpu" in state:
            torch.set_rng_state(state["torch_cpu"])
        if "torch_cuda" in state and torch.cuda.is_available():
            torch.cuda.set_rng_state_all(state["torch_cuda"])
    except Exception:
        pass


def validate_checkpoint_compatibility(
    ckpt: dict[str, Any],
    *,
    expected_classes: list[str],
    expected_label_config: str,
    expected_model_version: str = "",
) -> tuple[bool, str]:
    """Check whether a saved checkpoint matches the active label mapping and config."""
    ckpt_classes = ckpt.get("classes") or ckpt.get("labels")
    if ckpt_classes is not None and list(ckpt_classes) != list(expected_classes):
        return False, f"Label mismatch: checkpoint has {list(ckpt_classes)}, expected {list(expected_classes)}"
    ckpt_cfg = ckpt.get("label_config")
    if ckpt_cfg is not None:
        from scripts.data_prep.codenet_dataset import resolve_label_config_name

        norm_ckpt = resolve_label_config_name(str(ckpt_cfg)) or str(ckpt_cfg)
        norm_exp = resolve_label_config_name(str(expected_label_config)) or str(expected_label_config)
        if norm_ckpt != norm_exp:
            return False, f"label_config mismatch: checkpoint has '{ckpt_cfg}', expected '{expected_label_config}'"
    ckpt_ver = ckpt.get("model_version")
    if expected_model_version and ckpt_ver is not None and str(ckpt_ver) != str(expected_model_version):
        return False, f"model_version mismatch: checkpoint has '{ckpt_ver}', expected '{expected_model_version}'"
    return True, "ok"
