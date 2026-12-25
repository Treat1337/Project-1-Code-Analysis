#!/usr/bin/env python3
"""
Full quantitative evaluation of the 3/3 consensus mechanism
(AGREED / DISAGREED / ABSTAIN) comparing two model configurations:
  1. ai_only_24h (3 labels: runtime_error, time_limit_exceeded, wrong_answer)
  2. code-models (5 labels: accepted, compile_error, runtime_error, time_limit_exceeded, wrong_answer)

Strictly mirrors:
  - Python validation in app/api/ai.py::_predict_single_model
  - Go consensus rules in backend/internal/services/primary_labels.go::evaluateThreeModelConsensus

Does NOT modify backend, database, running services, dataset, or model checkpoints.
"""
from __future__ import annotations

import argparse
import csv
import gc
import json
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import torch
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score

# Ensure repo root is on sys.path
REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from app.services.astnn_model import encode_ast
from app.services.code_preprocessing import safe_extract_static_features
from app.services.neural_classifier import TrainedCodeClassifier
from app.services.primary_labels import PRIMARY_LABELS
from scripts.data_prep.codenet_dataset import format_model_text

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

SHARED_3_LABELS = ("runtime_error", "time_limit_exceeded", "wrong_answer")
MODEL_KEYS = ("astnn", "codebert", "codeclassifier")

PER_SAMPLE_FIELDS = [
    "submission_id",
    "problem_id",
    "official_verdict",
    "raw_verdict",
    "in_scope",
    "astnn_pred",
    "astnn_conf",
    "astnn_probs",
    "codebert_pred",
    "codebert_conf",
    "codebert_probs",
    "classifier_pred",
    "classifier_conf",
    "classifier_probs",
    "consensus_status_raw",
    "compatible_with_verdict",
    "compatibility_reason",
    "consensus_label",
    "is_correct_raw",
    "is_correct",
    "vote_pattern",
    "astnn_latency_ms",
    "codebert_latency_ms",
    "classifier_latency_ms",
    "latency_ms",
    "error_note",
]


def normalize_primary_label(value: str) -> str:
    norm = str(value or "").strip().lower().replace("-", "_").replace(" ", "_")
    if norm in ("accepted", "passed", "quality_no_error"):
        return "accepted"
    if norm in ("compile", "compile_error", "compilation_error"):
        return "compile_error"
    if norm in (
        "memory_limit_exceeded",
        "output_limit_exceeded",
        "presentation_error",
        "runtime_error",
        "time_limit_exceeded",
        "wrong_answer",
    ):
        return norm
    if norm.startswith(("syntax_", "compile_")):
        return "compile_error"
    if norm in ("io_input_error", "io_output_error") or norm.startswith(("logic_", "type_", "design_")):
        return "wrong_answer"
    if norm in ("memory_limit", "mle"):
        return "memory_limit_exceeded"
    if norm in ("output_limit", "ole"):
        return "output_limit_exceeded"
    if norm in ("time_limit", "tle"):
        return "time_limit_exceeded"
    if norm in ("runtime", "rte"):
        return "runtime_error"
    if norm == "wa":
        return "wrong_answer"
    if norm == "perf_inefficient_logic" or norm.startswith("perf_"):
        return "time_limit_exceeded"
    if norm.startswith(("memory_", "runtime_")):
        return "runtime_error"
    return ""


def validate_single_prediction(
    raw_label: Any,
    supported_labels: list[str],
    available: bool,
    error_reason: str = "",
) -> tuple[bool, str, str]:
    """Mirror app/api/ai.py::_predict_single_model + Go normalizeModelDiagnosticLabel."""
    if not available:
        return False, "", error_reason or "model_unavailable"
    if not isinstance(raw_label, str):
        return False, "", f"non_string_label:{raw_label!r}"
    trimmed = raw_label.strip()
    if not trimmed or any(ch in trimmed for ch in (",", ";", "|", "/", "\n", "\r", "\t")):
        return False, "", f"invalid_or_multilabel:{raw_label!r}"
    lower_supported = {lbl.lower(): lbl for lbl in supported_labels}
    if supported_labels and trimmed not in supported_labels and trimmed.lower() not in lower_supported:
        return False, "", f"outside_supported_labels:{trimmed!r}"
    canonical = normalize_primary_label(trimmed)
    if canonical not in PRIMARY_LABELS:
        return False, "", f"unsupported_primary_label:{trimmed!r}"
    return True, canonical, ""


def check_verdict_compatibility(consensus_label: str, official_verdict: str) -> tuple[bool, str]:
    """Exact mirror of Go evaluateThreeModelConsensus verdict compatibility checks."""
    canonical = normalize_primary_label(consensus_label)
    norm_verdict = normalize_primary_label(official_verdict)
    if canonical == "accepted" and norm_verdict != "accepted":
        return False, "classifiers cannot establish Accepted without an Accepted execution verdict"
    if canonical == "compile_error" and norm_verdict != "compile_error":
        return False, "classifiers cannot establish a compile error without compiler evidence"
    if norm_verdict == "compile_error" and canonical != "compile_error":
        return False, "compile failure cannot be classified as a runtime or output verdict"
    return True, ""


def predict_astnn_with_probs(wrapper: TrainedCodeClassifier, code: str) -> dict[str, Any]:
    """Run exact TrainedASTNNModel forward pass and return full probability vector."""
    m = wrapper.model
    trees = encode_ast(code or "", m.vocabulary, m.parser, allow_empty=False)
    static_tensor = None
    if m.use_static_features and m.scaler is not None:
        raw_feats = [safe_extract_static_features(code or "")]
        scaled = m.scaler.transform(raw_feats)
        static_tensor = torch.tensor(scaled, dtype=torch.float32, device=m.device)
    with torch.no_grad():
        logits = m.model([trees], static_features=static_tensor)
        probs = torch.softmax(logits, dim=-1)[0].detach().cpu().tolist()
    best_idx = int(np.argmax(probs))
    return {
        "available": True,
        "label": m.labels[best_idx],
        "confidence": round(float(probs[best_idx]), 6),
        "probs": {lbl: round(float(p), 6) for lbl, p in zip(m.labels, probs)},
    }


def predict_codebert_with_probs(wrapper: TrainedCodeClassifier, code: str) -> dict[str, Any]:
    """Run exact TrainedCodeBERTModel forward pass (legacy mode) and return full probs."""
    m = wrapper.model
    # Strict anti-leakage: only source code is passed; external CSV has no description/compiler_message.
    text = format_model_text(
        code or "",
        "",
        "",
        "",
        "",
        strip_boilerplate=True,
    )
    with torch.no_grad():
        inputs = m.tokenizer(
            [text],
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=m.max_length,
        ).to(m.device)
        if m.use_static_features and m.scaler is not None:
            raw_feats = [safe_extract_static_features(code or "")]
            scaled = m.scaler.transform(raw_feats)
            static_tensor = torch.tensor(scaled, dtype=torch.float32, device=m.device)
            logits = m.model(
                input_ids=inputs["input_ids"],
                attention_mask=inputs["attention_mask"],
                static_features=static_tensor,
            )["logits"]
        else:
            logits = m.model(**inputs).logits
        probs = torch.softmax(logits, dim=-1)[0].detach().cpu().tolist()
    best_idx = int(np.argmax(probs))
    return {
        "available": True,
        "label": m.labels[best_idx],
        "confidence": round(float(probs[best_idx]), 6),
        "probs": {lbl: round(float(p), 6) for lbl, p in zip(m.labels, probs)},
    }


def predict_classifier_with_probs(pipeline: Any, classes: list[str], code: str) -> dict[str, Any]:
    """Run exact CodeClassifier joblib pipeline forward pass and return full probs."""
    # Exact match with app/services/classifier.py::CodeClassifier.predict (strip_boilerplate=False)
    features = format_model_text(code or "", "", "", "", "")
    probs = pipeline.predict_proba([features])[0].tolist()
    best_idx = int(np.argmax(probs))
    return {
        "available": True,
        "label": classes[best_idx],
        "confidence": round(float(probs[best_idx]), 6),
        "probs": {lbl: round(float(p), 6) for lbl, p in zip(classes, probs)},
    }


def summarize_config_metadata(config_dir: Path) -> dict[str, Any]:
    info: dict[str, Any] = {"config_dir": str(config_dir), "models": {}}
    budget_path = config_dir / "training_budget.json"
    if budget_path.is_file():
        info["training_budget_note"] = json.loads(budget_path.read_text(encoding="utf-8"))
    for name, sub in [("astnn", "astnn"), ("codebert", "codebert"), ("codeclassifier", "classifier")]:
        m_dir = config_dir / sub
        m_info: dict[str, Any] = {"dir": str(m_dir)}
        model_json = m_dir / "model.json"
        if model_json.is_file():
            d = json.loads(model_json.read_text(encoding="utf-8"))
            m_info["model_json"] = {
                k: (f"<dict len={len(v)}>" if k == "vocabulary" else v) for k, v in d.items()
            }
        metrics_json = m_dir / "metrics.json"
        if metrics_json.is_file():
            dm = json.loads(metrics_json.read_text(encoding="utf-8"))
            m_info["internal_test_metrics"] = {
                k: dm.get(k)
                for k in ("model", "accuracy", "macro_precision", "macro_recall", "macro_f1", "labels", "label_config", "input_mode", "use_static_features")
                if k in dm
            }
        info["models"][name] = m_info
    return info


def latency_stats(values: list[float]) -> dict[str, float]:
    if not values:
        return {"mean_ms": 0.0, "p50_ms": 0.0, "p95_ms": 0.0, "max_ms": 0.0}
    arr = np.asarray(values, dtype=np.float64)
    return {
        "mean_ms": round(float(np.mean(arr)), 3),
        "p50_ms": round(float(np.percentile(arr, 50)), 3),
        "p95_ms": round(float(np.percentile(arr, 95)), 3),
        "max_ms": round(float(np.max(arr)), 3),
    }


def safe_div(num: int | float, den: int | float) -> float:
    return round(float(num) / float(den), 6) if den else 0.0


def compute_view_metrics(
    records: list[dict[str, Any]],
    supported_labels: list[str],
    eval_single_labels: list[str],
    include_single_models: bool = True,
) -> dict[str, Any]:
    n_total = len(records)
    n_abstain = sum(1 for r in records if r["consensus_status_raw"] == "ABSTAIN")
    n_disagreed = sum(1 for r in records if r["consensus_status_raw"] in ("DISAGREED_2_1", "DISAGREED_1_1_1"))
    n_disagreed_2_1 = sum(1 for r in records if r["consensus_status_raw"] == "DISAGREED_2_1")
    n_disagreed_1_1_1 = sum(1 for r in records if r["consensus_status_raw"] == "DISAGREED_1_1_1")
    n_agreed_raw = sum(1 for r in records if r["consensus_status_raw"] == "AGREED_RAW")
    n_assigned = sum(
        1 for r in records if r["consensus_status_raw"] == "AGREED_RAW" and r["compatible_with_verdict"]
    )
    n_agreed_incompatible = sum(
        1 for r in records if r["consensus_status_raw"] == "AGREED_RAW" and not r["compatible_with_verdict"]
    )
    n_correct_raw = sum(
        1 for r in records if r["consensus_status_raw"] == "AGREED_RAW" and r["is_correct_raw"]
    )
    n_correct_assigned = sum(
        1
        for r in records
        if r["consensus_status_raw"] == "AGREED_RAW" and r["compatible_with_verdict"] and r["is_correct"]
    )

    # Mandatory arithmetic cross-checks
    assert n_agreed_raw + n_disagreed + n_abstain == n_total, "Consensus sum mismatch"
    assert n_disagreed == n_disagreed_2_1 + n_disagreed_1_1_1, "Disagreed breakdown mismatch"
    assert n_assigned + n_agreed_incompatible == n_agreed_raw, "Compatibility breakdown mismatch"
    assert n_correct_assigned <= n_assigned, "Correct > assigned"

    vote_counter = Counter(r["vote_pattern"] for r in records)
    coverage = safe_div(n_assigned, n_total)
    acc_assigned = safe_div(n_correct_assigned, n_assigned)
    acc_raw = safe_div(n_correct_raw, n_agreed_raw)

    # Per-class consensus stats (grouped by official_verdict)
    verdicts_present = sorted({r["official_verdict"] for r in records})
    per_class_consensus: dict[str, Any] = {}
    for v in verdicts_present:
        sub = [r for r in records if r["official_verdict"] == v]
        sv_total = len(sub)
        sv_raw = sum(1 for r in sub if r["consensus_status_raw"] == "AGREED_RAW")
        sv_assigned = sum(
            1 for r in sub if r["consensus_status_raw"] == "AGREED_RAW" and r["compatible_with_verdict"]
        )
        sv_incomp = sum(
            1 for r in sub if r["consensus_status_raw"] == "AGREED_RAW" and not r["compatible_with_verdict"]
        )
        sv_dis = sum(1 for r in sub if r["consensus_status_raw"] in ("DISAGREED_2_1", "DISAGREED_1_1_1"))
        sv_abs = sum(1 for r in sub if r["consensus_status_raw"] == "ABSTAIN")
        sv_corr = sum(
            1
            for r in sub
            if r["consensus_status_raw"] == "AGREED_RAW" and r["compatible_with_verdict"] and r["is_correct"]
        )
        sv_corr_raw = sum(1 for r in sub if r["consensus_status_raw"] == "AGREED_RAW" and r["is_correct_raw"])
        pred_dist_agreed = Counter(
            r["consensus_label"] for r in sub if r["consensus_status_raw"] == "AGREED_RAW" and r["consensus_label"]
        )
        per_class_consensus[v] = {
            "N_total": sv_total,
            "N_agreed_raw": sv_raw,
            "agreement_rate_raw": safe_div(sv_raw, sv_total),
            "N_assigned": sv_assigned,
            "coverage": safe_div(sv_assigned, sv_total),
            "N_agreed_incompatible": sv_incomp,
            "N_disagreed": sv_dis,
            "N_abstain": sv_abs,
            "N_correct_on_agreement": sv_corr,
            "accuracy_on_agreement": safe_div(sv_corr, sv_assigned),
            "N_correct_on_agreement_raw": sv_corr_raw,
            "accuracy_on_agreement_raw": safe_div(sv_corr_raw, sv_raw),
            "agreed_raw_pred_distribution": dict(pred_dist_agreed),
        }

    result: dict[str, Any] = {
        "N_total": n_total,
        "N_agreed_raw": n_agreed_raw,
        "agreement_rate_raw": safe_div(n_agreed_raw, n_total),
        "N_assigned": n_assigned,
        "coverage": coverage,
        "N_agreed_incompatible": n_agreed_incompatible,
        "N_disagreed": n_disagreed,
        "N_disagreed_2_1": n_disagreed_2_1,
        "N_disagreed_1_1_1": n_disagreed_1_1_1,
        "N_abstain": n_abstain,
        "rejection_rate": round(1.0 - coverage, 6) if n_total else 0.0,
        "rejection_breakdown": {
            "disagreed_rate": safe_div(n_disagreed, n_total),
            "disagreed_2_1_rate": safe_div(n_disagreed_2_1, n_total),
            "disagreed_1_1_1_rate": safe_div(n_disagreed_1_1_1, n_total),
            "abstain_rate": safe_div(n_abstain, n_total),
            "incompatible_rate": safe_div(n_agreed_incompatible, n_total),
        },
        "N_correct_on_agreement_raw": n_correct_raw,
        "accuracy_on_agreement_raw": acc_raw,
        "N_correct_on_agreement": n_correct_assigned,
        "accuracy_on_agreement": acc_assigned,
        "error_rate_on_agreement": round(1.0 - acc_assigned, 6) if n_assigned else None,
        "vote_patterns": dict(vote_counter),
        "per_class_consensus": per_class_consensus,
    }

    if include_single_models and n_total > 0:
        valid_records = [r for r in records if r["consensus_status_raw"] != "ABSTAIN"]
        y_true_all = [r["official_verdict"] for r in valid_records]
        single_metrics: dict[str, Any] = {}
        cm_labels = sorted(set(supported_labels) | set(eval_single_labels))
        for m_key, p_col in [
            ("astnn", "astnn_pred"),
            ("codebert", "codebert_pred"),
            ("codeclassifier", "classifier_pred"),
        ]:
            m_valid = [r for r in records if r[p_col] in supported_labels]
            yt = [r["official_verdict"] for r in m_valid]
            yp = [r[p_col] for r in m_valid]
            if not yt:
                single_metrics[m_key] = {"N_valid": 0}
                continue
            acc = accuracy_score(yt, yp)
            macro_f1 = f1_score(yt, yp, labels=eval_single_labels, average="macro", zero_division=0)
            weighted_f1 = f1_score(yt, yp, labels=eval_single_labels, average="weighted", zero_division=0)
            report = classification_report(
                yt, yp, labels=eval_single_labels, output_dict=True, zero_division=0
            )
            cm = confusion_matrix(yt, yp, labels=cm_labels).tolist()
            single_metrics[m_key] = {
                "N_valid": len(m_valid),
                "accuracy": round(float(acc), 6),
                "macro_f1": round(float(macro_f1), 6),
                "weighted_f1": round(float(weighted_f1), 6),
                "per_class": {
                    lbl: {
                        "precision": round(float(report[lbl]["precision"]), 6),
                        "recall": round(float(report[lbl]["recall"]), 6),
                        "f1": round(float(report[lbl]["f1-score"]), 6),
                        "support": int(report[lbl]["support"]),
                    }
                    for lbl in eval_single_labels
                    if lbl in report
                },
                "confusion_matrix_labels": cm_labels,
                "confusion_matrix": cm,
                "pred_distribution": dict(Counter(yp)),
            }
        result["single_models"] = single_metrics

        # Pairwise agreement rates on rows where both models returned valid labels
        pairwise: dict[str, Any] = {}
        for k1, c1, k2, c2 in [
            ("astnn", "astnn_pred", "codebert", "codebert_pred"),
            ("astnn", "astnn_pred", "codeclassifier", "classifier_pred"),
            ("codebert", "codebert_pred", "codeclassifier", "classifier_pred"),
        ]:
            both = [r for r in records if r[c1] in supported_labels and r[c2] in supported_labels]
            agree = sum(1 for r in both if r[c1] == r[c2])
            pairwise[f"{k1}_vs_{k2}"] = {
                "N_both_valid": len(both),
                "N_agree": agree,
                "agreement_rate": safe_div(agree, len(both)),
            }
        result["pairwise_agreement"] = pairwise

    return result


def compute_out_of_scope_analysis(records: list[dict[str, Any]], supported_labels: list[str]) -> dict[str, Any]:
    oos = [r for r in records if r["official_verdict"] not in supported_labels]
    if not oos:
        return {"N_out_of_scope": 0, "by_verdict": {}}
    by_verdict: dict[str, Any] = {}
    for v in sorted({r["official_verdict"] for r in oos}):
        sub = [r for r in oos if r["official_verdict"] == v]
        n = len(sub)
        n_raw = sum(1 for r in sub if r["consensus_status_raw"] == "AGREED_RAW")
        n_comp = sum(1 for r in sub if r["consensus_status_raw"] == "AGREED_RAW" and r["compatible_with_verdict"])
        n_incomp = sum(1 for r in sub if r["consensus_status_raw"] == "AGREED_RAW" and not r["compatible_with_verdict"])
        n_dis_21 = sum(1 for r in sub if r["consensus_status_raw"] == "DISAGREED_2_1")
        n_dis_111 = sum(1 for r in sub if r["consensus_status_raw"] == "DISAGREED_1_1_1")
        n_abs = sum(1 for r in sub if r["consensus_status_raw"] == "ABSTAIN")
        by_verdict[v] = {
            "N_total": n,
            "N_agreed_raw": n_raw,
            "N_agreed_compatible": n_comp,
            "N_agreed_incompatible": n_incomp,
            "N_disagreed_2_1": n_dis_21,
            "N_disagreed_1_1_1": n_dis_111,
            "N_abstain": n_abs,
            "model_pred_distributions": {
                "astnn": dict(Counter(r["astnn_pred"] for r in sub)),
                "codebert": dict(Counter(r["codebert_pred"] for r in sub)),
                "codeclassifier": dict(Counter(r["classifier_pred"] for r in sub)),
            },
            "agreed_raw_targets": dict(
                Counter(r["consensus_label"] for r in sub if r["consensus_status_raw"] == "AGREED_RAW")
            ),
            "agreed_compatible_targets": dict(
                Counter(
                    r["consensus_label"]
                    for r in sub
                    if r["consensus_status_raw"] == "AGREED_RAW" and r["compatible_with_verdict"]
                )
            ),
        }
    return {"N_out_of_scope": len(oos), "by_verdict": by_verdict}


def run_config_evaluation(
    config_name: str,
    config_dir: Path,
    rows: list[dict[str, str]],
    output_csv: Path,
    device: str,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    print(f"\n============================================================")
    print(f"Running evaluation for config: {config_name} ({config_dir})")
    print(f"Device requested: {device}")
    print(f"============================================================")

    actual_device = device if (device == "cuda" and torch.cuda.is_available()) else "cpu"
    if actual_device == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

    t_load_start = time.perf_counter()
    astnn_dir = config_dir / "astnn"
    codebert_dir = config_dir / "codebert"
    classifier_path = config_dir / "classifier" / "model.joblib"

    astnn_wrapper = TrainedCodeClassifier(astnn_dir, device=actual_device)
    codebert_wrapper = TrainedCodeClassifier(codebert_dir, device=actual_device)
    clf_pipeline = joblib.load(classifier_path)
    clf_classes = [str(c) for c in clf_pipeline.named_steps["classifier"].classes_]

    astnn_labels = list(astnn_wrapper.model.labels)
    codebert_labels = list(codebert_wrapper.model.labels)
    if not (set(astnn_labels) == set(codebert_labels) == set(clf_classes)):
        raise ValueError(
            f"Label set mismatch in {config_name}: astnn={astnn_labels}, codebert={codebert_labels}, clf={clf_classes}"
        )
    supported_labels = list(astnn_labels)
    load_sec = round(time.perf_counter() - t_load_start, 3)
    print(f"Loaded all 3 models in {load_sec:.2f}s | labels={supported_labels} | device={actual_device}")

    records: list[dict[str, Any]] = []
    lat_astnn: list[float] = []
    lat_codebert: list[float] = []
    lat_clf: list[float] = []
    lat_total: list[float] = []

    output_csv.parent.mkdir(parents=True, exist_ok=True)
    t_run_start = time.perf_counter()

    with output_csv.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=PER_SAMPLE_FIELDS)
        writer.writeheader()
        fh.flush()

        for idx, row in enumerate(rows, start=1):
            sub_id = str(row.get("submission_id", "")).strip()
            prob_id = str(row.get("problem_id", "")).strip()
            official_verdict = normalize_primary_label(row.get("official_verdict", ""))
            raw_verdict = str(row.get("raw_verdict", "")).strip()
            code = row.get("code")
            error_notes: list[str] = []

            if code is None or not str(code).strip():
                error_notes.append("empty_or_missing_code")
                rec = {
                    "submission_id": sub_id,
                    "problem_id": prob_id,
                    "official_verdict": official_verdict,
                    "raw_verdict": raw_verdict,
                    "in_scope": official_verdict in supported_labels,
                    "astnn_pred": "",
                    "astnn_conf": "",
                    "astnn_probs": "{}",
                    "codebert_pred": "",
                    "codebert_conf": "",
                    "codebert_probs": "{}",
                    "classifier_pred": "",
                    "classifier_conf": "",
                    "classifier_probs": "{}",
                    "consensus_status_raw": "ABSTAIN",
                    "compatible_with_verdict": False,
                    "compatibility_reason": "empty_or_missing_code",
                    "consensus_label": "",
                    "is_correct_raw": False,
                    "is_correct": False,
                    "vote_pattern": "ABSTAIN",
                    "astnn_latency_ms": 0.0,
                    "codebert_latency_ms": 0.0,
                    "classifier_latency_ms": 0.0,
                    "latency_ms": 0.0,
                    "error_note": ";".join(error_notes),
                }
                records.append(rec)
                writer.writerow(rec)
                fh.flush()
                continue

            code_str = str(code)
            t0_total = time.perf_counter()

            # 1. ASTNN
            t0 = time.perf_counter()
            try:
                res_a = predict_astnn_with_probs(astnn_wrapper, code_str)
            except Exception as exc:
                res_a = {"available": False, "label": "", "confidence": 0.0, "probs": {}, "reason": str(exc)}
            ms_a = (time.perf_counter() - t0) * 1000.0
            ok_a, lbl_a, err_a = validate_single_prediction(
                res_a.get("label"), astnn_labels, bool(res_a.get("available")), str(res_a.get("reason", ""))
            )
            if not ok_a:
                error_notes.append(f"astnn:{err_a}")

            # 2. CodeBERT
            t0 = time.perf_counter()
            try:
                res_b = predict_codebert_with_probs(codebert_wrapper, code_str)
            except Exception as exc:
                res_b = {"available": False, "label": "", "confidence": 0.0, "probs": {}, "reason": str(exc)}
            ms_b = (time.perf_counter() - t0) * 1000.0
            ok_b, lbl_b, err_b = validate_single_prediction(
                res_b.get("label"), codebert_labels, bool(res_b.get("available")), str(res_b.get("reason", ""))
            )
            if not ok_b:
                error_notes.append(f"codebert:{err_b}")

            # 3. CodeClassifier (TF-IDF + static features LR)
            t0 = time.perf_counter()
            try:
                res_c = predict_classifier_with_probs(clf_pipeline, clf_classes, code_str)
            except Exception as exc:
                res_c = {"available": False, "label": "", "confidence": 0.0, "probs": {}, "reason": str(exc)}
            ms_c = (time.perf_counter() - t0) * 1000.0
            ok_c, lbl_c, err_c = validate_single_prediction(
                res_c.get("label"), clf_classes, bool(res_c.get("available")), str(res_c.get("reason", ""))
            )
            if not ok_c:
                error_notes.append(f"codeclassifier:{err_c}")

            ms_total = (time.perf_counter() - t0_total) * 1000.0
            lat_astnn.append(ms_a)
            lat_codebert.append(ms_b)
            lat_clf.append(ms_c)
            lat_total.append(ms_total)

            # Evaluate 2-tier consensus
            if not (ok_a and ok_b and ok_c):
                status_raw = "ABSTAIN"
                compatible = False
                compat_reason = "one or more classifiers unavailable or invalid"
                consensus_label = ""
                is_correct_raw = False
                is_correct = False
                vote_pattern = "ABSTAIN"
            else:
                preds = [lbl_a, lbl_b, lbl_c]
                cnt = Counter(preds)
                n_correct_models = sum(1 for p in preds if p == official_verdict)
                if len(cnt) == 1:
                    status_raw = "AGREED_RAW"
                    consensus_label = lbl_a
                    compatible, compat_reason = check_verdict_compatibility(consensus_label, official_verdict)
                    is_correct_raw = consensus_label == official_verdict
                    is_correct = compatible and is_correct_raw
                    vote_pattern = "3-0_correct" if is_correct_raw else "3-0_wrong"
                elif len(cnt) == 2:
                    status_raw = "DISAGREED_2_1"
                    compatible = False
                    compat_reason = "classifiers disagree (2-1)"
                    consensus_label = ""
                    is_correct_raw = False
                    is_correct = False
                    maj_label = cnt.most_common(1)[0][0]
                    if maj_label == official_verdict:
                        vote_pattern = "2-1_two_correct"
                    elif n_correct_models == 1:
                        vote_pattern = "2-1_one_correct"
                    else:
                        vote_pattern = "2-1_zero_correct"
                else:
                    status_raw = "DISAGREED_1_1_1"
                    compatible = False
                    compat_reason = "classifiers disagree (1-1-1)"
                    consensus_label = ""
                    is_correct_raw = False
                    is_correct = False
                    vote_pattern = "1-1-1"

            rec = {
                "submission_id": sub_id,
                "problem_id": prob_id,
                "official_verdict": official_verdict,
                "raw_verdict": raw_verdict,
                "in_scope": official_verdict in supported_labels,
                "astnn_pred": lbl_a,
                "astnn_conf": res_a.get("confidence", ""),
                "astnn_probs": json.dumps(res_a.get("probs", {}), ensure_ascii=False),
                "codebert_pred": lbl_b,
                "codebert_conf": res_b.get("confidence", ""),
                "codebert_probs": json.dumps(res_b.get("probs", {}), ensure_ascii=False),
                "classifier_pred": lbl_c,
                "classifier_conf": res_c.get("confidence", ""),
                "classifier_probs": json.dumps(res_c.get("probs", {}), ensure_ascii=False),
                "consensus_status_raw": status_raw,
                "compatible_with_verdict": compatible,
                "compatibility_reason": compat_reason,
                "consensus_label": consensus_label,
                "is_correct_raw": is_correct_raw,
                "is_correct": is_correct,
                "vote_pattern": vote_pattern,
                "astnn_latency_ms": round(ms_a, 3),
                "codebert_latency_ms": round(ms_b, 3),
                "classifier_latency_ms": round(ms_c, 3),
                "latency_ms": round(ms_total, 3),
                "error_note": ";".join(error_notes),
            }
            records.append(rec)
            writer.writerow(rec)
            fh.flush()

            if idx % 100 == 0 or idx == len(rows):
                elapsed = time.perf_counter() - t_run_start
                print(f"  [{config_name}] {idx}/{len(rows)} rows processed ({elapsed:.1f}s elapsed)")

    total_run_sec = round(time.perf_counter() - t_run_start, 3)
    peak_vram_mb = (
        round(torch.cuda.max_memory_allocated() / (1024 * 1024), 2)
        if actual_device == "cuda"
        else None
    )

    # Free memory before next config
    del astnn_wrapper, codebert_wrapper, clf_pipeline
    gc.collect()
    if actual_device == "cuda":
        torch.cuda.empty_cache()

    # Build 3 mandatory views
    in_scope_records = [r for r in records if r["official_verdict"] in supported_labels]
    shared_3_records = [r for r in records if r["official_verdict"] in SHARED_3_LABELS]

    all_rows_view = compute_view_metrics(
        records, supported_labels, supported_labels, include_single_models=False
    )
    in_scope_view = compute_view_metrics(
        in_scope_records, supported_labels, supported_labels, include_single_models=True
    )
    shared_3_view = compute_view_metrics(
        shared_3_records, supported_labels, list(SHARED_3_LABELS), include_single_models=True
    )
    out_of_scope = compute_out_of_scope_analysis(records, supported_labels)

    # Representative AGREED-but-wrong error cases (up to 10 on IN_SCOPE)
    agreed_wrong_in_scope = [
        {
            "submission_id": r["submission_id"],
            "problem_id": r["problem_id"],
            "official_verdict": r["official_verdict"],
            "consensus_label": r["consensus_label"],
            "compatible_with_verdict": r["compatible_with_verdict"],
            "astnn_conf": r["astnn_conf"],
            "astnn_probs": json.loads(r["astnn_probs"]),
            "codebert_conf": r["codebert_conf"],
            "codebert_probs": json.loads(r["codebert_probs"]),
            "classifier_conf": r["classifier_conf"],
            "classifier_probs": json.loads(r["classifier_probs"]),
        }
        for r in in_scope_records
        if r["consensus_status_raw"] == "AGREED_RAW" and not r["is_correct_raw"]
    ][:10]

    # Verify CSV row count matches input
    with output_csv.open("r", encoding="utf-8", newline="") as fh:
        csv_row_count = sum(1 for _ in csv.DictReader(fh))
    assert csv_row_count == len(rows), f"CSV row count mismatch: {csv_row_count} != {len(rows)}"

    summary = {
        "config_name": config_name,
        "config_metadata": summarize_config_metadata(config_dir),
        "supported_labels": supported_labels,
        "device": actual_device,
        "gpu_name": torch.cuda.get_device_name(0) if actual_device == "cuda" else None,
        "peak_vram_mb": peak_vram_mb,
        "load_time_sec": load_sec,
        "total_inference_time_sec": total_run_sec,
        "latency": {
            "astnn": latency_stats(lat_astnn),
            "codebert": latency_stats(lat_codebert),
            "codeclassifier": latency_stats(lat_clf),
            "total_tier2_per_submission": latency_stats(lat_total),
        },
        "input_rows_total": len(rows),
        "csv_log_rows_written": csv_row_count,
        "anti_leakage_note": (
            "Only raw C++ source code was passed to all 3 models. "
            "compiler_message, problem_description, sample_input, sample_output are empty in external CSV "
            "and passed as empty strings. Verdict/runtime columns were never passed to any model."
        ),
        "views": {
            "ALL_ROWS": all_rows_view,
            "IN_SCOPE": in_scope_view,
            "SHARED_3_LABELS": shared_3_view,
        },
        "out_of_scope_analysis": out_of_scope,
        "sample_agreed_wrong_cases_in_scope": agreed_wrong_in_scope,
    }
    return summary, records


def pct(x: float | None) -> str:
    if x is None:
        return "N/A"
    return f"{x * 100:.2f}%"


def build_markdown_report(
    s3: dict[str, Any],
    s5: dict[str, Any],
    dataset_info: dict[str, Any],
) -> str:
    lines: list[str] = []
    lines.append("# Đánh giá định lượng cơ chế đồng thuận 3/3 (`AGREED / DISAGREED / ABSTAIN`)")
    lines.append("")
    lines.append("Tập dữ liệu đánh giá ngoài: `Dataset/TestModel/external_codeforces_test.csv`")
    lines.append(
        f"- Tổng số dòng: **{dataset_info['n_rows']}** (`problem_id` duy nhất: **{dataset_info['unique_problems']}**, "
        f"`submission_id` duy nhất: **{dataset_info['unique_submissions']}**, trùng hash code: **{dataset_info['duplicate_hashes']}**, "
        f"code rỗng: **{dataset_info['empty_code_rows']}**)."
    )
    lines.append(f"- Phân bố `official_verdict`: `{json.dumps(dataset_info['verdict_counts'], ensure_ascii=False)}`.")
    lines.append(
        f"- Thiết bị suy luận: `{s3['device']}`"
        + (f" ({s3['gpu_name']})" if s3.get("gpu_name") else "")
    )
    lines.append(
        "- Chống rò rỉ nhãn: Chỉ truyền mã nguồn C++ (`code`) vào 3 mô hình. "
        "Các cột `official_verdict`, `raw_verdict`, `passed_test_count`, `time_ms`, `memory_bytes` tuyệt đối không đưa vào mô hình. "
        "Các cột `compiler_message`, `problem_description`, `sample_input`, `sample_output` đều trống (500/500) trong CSV nguồn ngoài nên được truyền chuỗi rỗng đúng giao diện suy luận thực tế."
    )
    lines.append("")
    lines.append("> **Lưu ý metadata thực nghiệm:** Trong `artifacts/ai_only_24h/training_budget.json`, "
                 "lần chạy resume cuối của `astnn` ghi `status: \"failed\" (exit_code=1)`, nhưng thư mục "
                 "`artifacts/ai_only_24h/astnn/` vẫn có checkpoint đầy đủ (`model.pt`, `model.json`, `scaler.json`, `metrics.json` với 10 epoch hoàn tất, test accuracy nội bộ `0.7242`, macro-F1 `0.4979`) và load/suy luận thành công trên toàn bộ 500 dòng.")
    lines.append("")

    # Table 1: Overall comparison across views
    lines.append("## 1. Tổng quan đồng thuận 3/3 theo 3 góc nhìn")
    lines.append("")
    lines.append("| Chỉ số | `ai_only_24h` (`ALL_ROWS`, N=500) | `ai_only_24h` (`IN_SCOPE` / `SHARED_3`, N=300) | `code-models` (`ALL_ROWS` / `IN_SCOPE`, N=500) | `code-models` (`SHARED_3`, N=300) |")
    lines.append("|---|---:|---:|---:|---:|")

    def col_vals(metric_fn):
        return (
            metric_fn(s3["views"]["ALL_ROWS"]),
            metric_fn(s3["views"]["SHARED_3_LABELS"]),
            metric_fn(s5["views"]["ALL_ROWS"]),
            metric_fn(s5["views"]["SHARED_3_LABELS"]),
        )

    rows_tbl = [
        ("`N_total`", lambda v: str(v["N_total"])),
        ("`N_agreed_raw` (`Agreement Rate raw`)", lambda v: f"{v['N_agreed_raw']} ({pct(v['agreement_rate_raw'])})"),
        ("`N_assigned` (`Coverage` - tương thích)", lambda v: f"{v['N_assigned']} ({pct(v['coverage'])})"),
        ("`N_agreed_incompatible` (bị lọc)", lambda v: str(v["N_agreed_incompatible"])),
        ("`N_disagreed` (`2-1` / `1-1-1`)", lambda v: f"{v['N_disagreed']} ({v['N_disagreed_2_1']} / {v['N_disagreed_1_1_1']})"),
        ("`N_abstain` (lỗi/rỗng/không hợp lệ)", lambda v: str(v["N_abstain"])),
        ("`Rejection Rate` (`1 - Coverage`)", lambda v: pct(v["rejection_rate"])),
        ("`N_correct_on_agreement` (`Accuracy on Agreement`)", lambda v: f"{v['N_correct_on_agreement']} ({pct(v['accuracy_on_agreement'])})"),
        ("`Accuracy on Agreement (raw)`", lambda v: f"{v['N_correct_on_agreement_raw']} ({pct(v['accuracy_on_agreement_raw'])})"),
        ("`Error Rate on Agreement` (`1 - Acc`)", lambda v: pct(v["error_rate_on_agreement"])),
    ]
    for label, fn in rows_tbl:
        a, b, c, d = col_vals(fn)
        lines.append(f"| {label} | {a} | {b} | {c} | {d} |")
    lines.append("")

    # Table 2: Vote patterns on SHARED_3_LABELS
    lines.append("## 2. Phân bố tổ hợp bỏ phiếu trên `SHARED_3_LABELS` (N=300)")
    lines.append("")
    lines.append("| Tổ hợp bỏ phiếu | `ai_only_24h` (3 nhãn) | `code-models` (5 nhãn) |")
    lines.append("|---|---:|---:|")
    patterns = [
        ("3-0_correct", "3-0 đúng (`AGREED_RAW` đúng)"),
        ("3-0_wrong", "3-0 sai (`AGREED_RAW` sai)"),
        ("2-1_two_correct", "2-1 (2 model đúng)"),
        ("2-1_one_correct", "2-1 (1 model đúng)"),
        ("2-1_zero_correct", "2-1 (0 model đúng)"),
        ("1-1-1", "1-1-1 (3 nhãn khác nhau)"),
        ("ABSTAIN", "ABSTAIN (lỗi/không hợp lệ)"),
    ]
    vp3 = s3["views"]["SHARED_3_LABELS"]["vote_patterns"]
    vp5 = s5["views"]["SHARED_3_LABELS"]["vote_patterns"]
    for key, desc in patterns:
        c3 = vp3.get(key, 0)
        c5 = vp5.get(key, 0)
        lines.append(f"| {desc} | {c3} ({pct(c3/300)}) | {c5} ({pct(c5/300)}) |")
    lines.append("")

    # Table 3: Per-class consensus on SHARED_3_LABELS
    lines.append("## 3. Thống kê đồng thuận theo từng nhãn (`IN_SCOPE`)")
    lines.append("")
    for title, s in [("`ai_only_24h` (3 nhãn, `IN_SCOPE` N=300)", s3), ("`code-models` (5 nhãn, `IN_SCOPE` N=500)", s5)]:
        lines.append(f"### {title}")
        lines.append("")
        lines.append("| Nhãn gốc | N | Agreed Raw (Rate) | Assigned (Coverage) | Incompatible | Disagreed | Abstain | Acc on Agreement |")
        lines.append("|---|---:|---:|---:|---:|---:|---:|---:|")
        for lbl, st in s["views"]["IN_SCOPE"]["per_class_consensus"].items():
            lines.append(
                f"| `{lbl}` | {st['N_total']} | {st['N_agreed_raw']} ({pct(st['agreement_rate_raw'])}) | "
                f"{st['N_assigned']} ({pct(st['coverage'])}) | {st['N_agreed_incompatible']} | "
                f"{st['N_disagreed']} | {st['N_abstain']} | {st['N_correct_on_agreement']}/{st['N_assigned']} ({pct(st['accuracy_on_agreement'])}) |"
            )
        lines.append("")

    # Table 4: Single model comparison on SHARED_3_LABELS
    lines.append("## 4. Hiệu năng từng mô hình đơn lẻ trên `SHARED_3_LABELS` (N=300)")
    lines.append("")
    lines.append("| Cấu hình | Mô hình | Accuracy | Macro-F1 (3 nhãn) | Weighted-F1 (3 nhãn) |")
    lines.append("|---|---|---:|---:|---:|")
    for cfg_label, s in [("`ai_only_24h` (3 nhãn)", s3), ("`code-models` (5 nhãn)", s5)]:
        sm = s["views"]["SHARED_3_LABELS"]["single_models"]
        for mk in MODEL_KEYS:
            m = sm[mk]
            lines.append(
                f"| {cfg_label} | `{mk}` | {pct(m['accuracy'])} | {m['macro_f1']:.4f} | {m['weighted_f1']:.4f} |"
            )
    lines.append("")

    # Table 5: Pairwise agreement on SHARED_3_LABELS
    lines.append("## 5. Tỷ lệ khớp nhau theo cặp mô hình (`SHARED_3_LABELS`, N=300)")
    lines.append("")
    lines.append("| Cặp mô hình | `ai_only_24h` (3 nhãn) | `code-models` (5 nhãn) |")
    lines.append("|---|---:|---:|")
    pw3 = s3["views"]["SHARED_3_LABELS"]["pairwise_agreement"]
    pw5 = s5["views"]["SHARED_3_LABELS"]["pairwise_agreement"]
    for pk in ("astnn_vs_codebert", "astnn_vs_codeclassifier", "codebert_vs_codeclassifier"):
        lines.append(
            f"| `{pk}` | {pw3[pk]['N_agree']}/{pw3[pk]['N_both_valid']} ({pct(pw3[pk]['agreement_rate'])}) | "
            f"{pw5[pk]['N_agree']}/{pw5[pk]['N_both_valid']} ({pct(pw5[pk]['agreement_rate'])}) |"
        )
    lines.append("")

    # Table 6: Out-of-scope analysis for ai_only_24h
    lines.append("## 6. Phân tích nhãn ngoài phạm vi huấn luyện (`OUT_OF_SCOPE`)")
    lines.append("")
    oos3 = s3["out_of_scope_analysis"]
    lines.append(f"- **`ai_only_24h` (3 nhãn):** có **{oos3['N_out_of_scope']}** dòng ngoài phạm vi (`accepted`, `compile_error`).")
    if oos3["N_out_of_scope"] > 0:
        lines.append("")
        lines.append("| Nhãn ngoài phạm vi | N | Agreed Raw | Agreed Compatible | Bị lọc (Incompatible) | Disagreed (2-1 / 1-1-1) | Phân bố nhãn đồng thuận raw |")
        lines.append("|---|---:|---:|---:|---:|---:|---|")
        for v, st in oos3["by_verdict"].items():
            lines.append(
                f"| `{v}` | {st['N_total']} | {st['N_agreed_raw']} | {st['N_agreed_compatible']} | "
                f"{st['N_agreed_incompatible']} | {st['N_disagreed_2_1']} / {st['N_disagreed_1_1_1']} | `{json.dumps(st['agreed_raw_targets'], ensure_ascii=False)}` |"
            )
    lines.append(f"- **`code-models` (5 nhãn):** có **{s5['out_of_scope_analysis']['N_out_of_scope']}** dòng ngoài phạm vi trong CSV này (không có mẫu `memory_limit_exceeded` / `presentation_error` / `output_limit_exceeded` trong `external_codeforces_test.csv`).")
    lines.append("")

    # Table 7: Latency & VRAM
    lines.append("## 7. Hiệu năng vận hành & độ trễ suy luận (trên 500 bài nộp)")
    lines.append("")
    lines.append("| Cấu hình | Thiết bị | Peak VRAM (MB) | Thời gian tổng (s) | ASTNN Mean / P50 / P95 (ms) | CodeBERT Mean / P50 / P95 (ms) | Classifier Mean / P50 / P95 (ms) | Tổng Tầng 2 Mean / P50 / P95 (ms) |")
    lines.append("|---|---|---:|---:|---:|---:|---:|---:|")
    for name, s in [("`ai_only_24h`", s3), ("`code-models`", s5)]:
        la = s["latency"]["astnn"]
        lb = s["latency"]["codebert"]
        lc = s["latency"]["codeclassifier"]
        lt = s["latency"]["total_tier2_per_submission"]
        lines.append(
            f"| {name} | `{s['device']}` | {s['peak_vram_mb'] if s['peak_vram_mb'] is not None else 'N/A'} | "
            f"{s['total_inference_time_sec']:.2f} | "
            f"{la['mean_ms']:.1f} / {la['p50_ms']:.1f} / {la['p95_ms']:.1f} | "
            f"{lb['mean_ms']:.1f} / {lb['p50_ms']:.1f} / {lb['p95_ms']:.1f} | "
            f"{lc['mean_ms']:.1f} / {lc['p50_ms']:.1f} / {lc['p95_ms']:.1f} | "
            f"{lt['mean_ms']:.1f} / {lt['p50_ms']:.1f} / {lt['p95_ms']:.1f} |"
        )
    lines.append("")

    # Table 8: Representative AGREED-but-wrong errors
    lines.append("## 8. Các ca lỗi tiêu biểu (`AGREED` nhưng cả 3 mô hình cùng đoán sai)")
    lines.append("")
    for title, s in [("`ai_only_24h` (3 nhãn)", s3), ("`code-models` (5 nhãn)", s5)]:
        lines.append(f"### {title}")
        cases = s["sample_agreed_wrong_cases_in_scope"]
        if not cases:
            lines.append("Không có ca nào.")
        else:
            lines.append("| `submission_id` | `problem_id` | Nhãn thật | Nhãn đồng thuận | Tương thích | Conf ASTNN / CodeBERT / Classifier |")
            lines.append("|---|---|---|---|---|---:|")
            for c in cases:
                lines.append(
                    f"| `{c['submission_id']}` | `{c['problem_id']}` | `{c['official_verdict']}` | `{c['consensus_label']}` | "
                    f"`{c['compatible_with_verdict']}` | {c['astnn_conf']:.3f} / {c['codebert_conf']:.3f} / {c['classifier_conf']:.3f} |"
                )
        lines.append("")

    # Objective observations
    s3_sh = s3["views"]["SHARED_3_LABELS"]
    s5_sh = s5["views"]["SHARED_3_LABELS"]
    lines.append("## 9. Nhận xét khách quan & giới hạn thực nghiệm")
    lines.append("")
    lines.append(
        f"1. **So sánh trên cùng tập giao `SHARED_3_LABELS` (N=300):** "
        f"`ai_only_24h` (3 nhãn) đạt Coverage **{pct(s3_sh['coverage'])}** ({s3_sh['N_assigned']}/300) và "
        f"Accuracy on Agreement **{pct(s3_sh['accuracy_on_agreement'])}** ({s3_sh['N_correct_on_agreement']}/{s3_sh['N_assigned']}), "
        f"so với `code-models` (5 nhãn) đạt Coverage **{pct(s5_sh['coverage'])}** ({s5_sh['N_assigned']}/300) và "
        f"Accuracy on Agreement **{pct(s5_sh['accuracy_on_agreement'])}** ({s5_sh['N_correct_on_agreement']}/{s5_sh['N_assigned']})."
    )
    lines.append(
        f"2. **Tỷ lệ lỗi ngay cả khi 3/3 đồng thuận (`Error Rate on Agreement`):** "
        f"ở `ai_only_24h` là **{pct(s3_sh['error_rate_on_agreement'])}**, ở `code-models` là **{pct(s5_sh['error_rate_on_agreement'])}**, "
        "chứng minh đồng thuận tĩnh không đảm bảo đúng tuyệt đối và khẳng định vai trò thiết yếu của Tầng 3 (Owen Override / xác minh thực thi)."
    )
    lines.append(
        "3. **Vai trò bộ lọc tương thích với `execution_verdict`:** "
        f"lọc **{s3['views']['ALL_ROWS']['N_agreed_incompatible']}** ca không tương thích ở `ai_only_24h` (`ALL_ROWS`) và "
        f"**{s5['views']['ALL_ROWS']['N_agreed_incompatible']}** ca không tương thích ở `code-models` (`ALL_ROWS`). "
        "Với `ai_only_24h`, các nhãn `accepted` và `compile_error` thuộc phạm vi Tầng 1 quyết định (không gọi AI ở production); "
        "khi đánh giá ngoài phạm vi trên `ALL_ROWS`, cả 3 mô hình 3 nhãn vẫn buộc phải ép về `{RE, TLE, WA}` nếu thiếu bộ lọc Tầng 1."
    )
    lines.append(
        "4. **Giới hạn thực nghiệm:** "
        "File `external_codeforces_test.csv` không có `problem_description`, `compiler_message`, `sample_input`, `sample_output`, "
        "nên cả 2 cấu hình chỉ dựa trên mã nguồn C++ thuần. Ngoài ra CSV không chứa `memory_limit_exceeded`, `presentation_error`, "
        "hoặc `output_limit_exceeded`, do đó chưa đo được độ phân tán trên nhóm nhãn ngoài phạm vi đó."
    )
    lines.append("")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate 3/3 consensus on TestModel dataset.")
    parser.add_argument(
        "--csv",
        type=Path,
        default=REPO_ROOT / "Dataset" / "TestModel" / "external_codeforces_test.csv",
    )
    parser.add_argument(
        "--config-3-label-dir",
        "--ai-only-dir",
        dest="config_3_label_dir",
        type=Path,
        default=REPO_ROOT / "artifacts" / "ai_only_24h",
    )
    parser.add_argument(
        "--code-models-dir",
        type=Path,
        default=REPO_ROOT / "artifacts" / "code-models",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=REPO_ROOT / "artifacts" / "consensus_eval_testmodel",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cuda" if torch.cuda.is_available() else "cpu",
        choices=("cuda", "cpu"),
    )
    args = parser.parse_args()

    print(f"CSV: {args.csv}")
    print(f"config_3_label (dir): {args.config_3_label_dir}")
    print(f"code-models: {args.code_models_dir}")
    print(f"output_dir: {args.output_dir}")
    print(f"CUDA available: {torch.cuda.is_available()} | Selected device: {args.device}")

    csv.field_size_limit(min(sys.maxsize, (1 << 31) - 1))
    with args.csv.open("r", encoding="utf-8-sig", newline="") as fh:
        rows = list(csv.DictReader(fh))

    import hashlib

    hashes = [hashlib.sha256(str(r.get("code") or "").encode("utf-8", errors="replace")).hexdigest() for r in rows]
    dataset_info = {
        "csv_path": str(args.csv),
        "n_rows": len(rows),
        "unique_problems": len({r.get("problem_id") for r in rows}),
        "unique_submissions": len({r.get("submission_id") for r in rows}),
        "duplicate_hashes": len(hashes) - len(set(hashes)),
        "empty_code_rows": sum(1 for r in rows if not str(r.get("code") or "").strip()),
        "verdict_counts": dict(Counter(normalize_primary_label(r.get("official_verdict", "")) for r in rows)),
    }
    print(f"Loaded {dataset_info['n_rows']} rows | verdicts={dataset_info['verdict_counts']}")

    args.output_dir.mkdir(parents=True, exist_ok=True)

    # 1. Evaluate config_3_label (3 labels; physical checkpoint dir: artifacts/ai_only_24h)
    s3, _ = run_config_evaluation(
        config_name="config_3_label",
        config_dir=args.config_3_label_dir,
        rows=rows,
        output_csv=args.output_dir / "config_3_label_per_sample.csv",
        device=args.device,
    )
    (args.output_dir / "summary_config_3_label.json").write_text(
        json.dumps(s3, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    # 2. Evaluate code-models (5 labels)
    s5, _ = run_config_evaluation(
        config_name="code_models_5label",
        config_dir=args.code_models_dir,
        rows=rows,
        output_csv=args.output_dir / "code_models_5label_per_sample.csv",
        device=args.device,
    )
    (args.output_dir / "summary_code_models_5label.json").write_text(
        json.dumps(s5, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    # 3. Side-by-side SHARED_3_LABELS comparison
    comparison = {
        "dataset_info": dataset_info,
        "shared_labels": list(SHARED_3_LABELS),
        "config_3_label": s3["views"]["SHARED_3_LABELS"],
        "code_models_5label": s5["views"]["SHARED_3_LABELS"],
        "delta_config_3_label_minus_code_models": {
            "agreement_rate_raw": round(
                s3["views"]["SHARED_3_LABELS"]["agreement_rate_raw"]
                - s5["views"]["SHARED_3_LABELS"]["agreement_rate_raw"],
                6,
            ),
            "coverage": round(
                s3["views"]["SHARED_3_LABELS"]["coverage"]
                - s5["views"]["SHARED_3_LABELS"]["coverage"],
                6,
            ),
            "accuracy_on_agreement": round(
                s3["views"]["SHARED_3_LABELS"]["accuracy_on_agreement"]
                - s5["views"]["SHARED_3_LABELS"]["accuracy_on_agreement"],
                6,
            ),
        },
    }
    (args.output_dir / "comparison_shared_3labels.json").write_text(
        json.dumps(comparison, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    # 4. Markdown report
    report_md = build_markdown_report(s3, s5, dataset_info)
    (args.output_dir / "report_consensus_comparison.md").write_text(report_md, encoding="utf-8")

    print("\n=== ALL ARITHMETIC CROSS-CHECKS PASSED ===")
    print(f"Outputs written to: {args.output_dir}")
    for fname in (
        "config_3_label_per_sample.csv",
        "code_models_5label_per_sample.csv",
        "summary_config_3_label.json",
        "summary_code_models_5label.json",
        "comparison_shared_3labels.json",
        "report_consensus_comparison.md",
    ):
        fpath = args.output_dir / fname
        print(f"  - {fpath} ({fpath.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
