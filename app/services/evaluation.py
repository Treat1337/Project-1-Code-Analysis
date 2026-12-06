"""
app/services/evaluation.py — Independent evaluation metrics for Owen Annotation
and Label-based RAG quality.

Ground truth labels must be independently curated (never Owen's own output).
"""
from __future__ import annotations

from typing import Any


def evaluate_owen_annotations(
    samples: list[dict[str, Any]],
) -> dict[str, Any]:
    """
    Each sample has:
      - gold_labels: list[str]
      - predicted_labels: list[str]
    """
    if not samples:
        return {"sample_count": 0, "error": "No evaluation samples provided"}

    all_labels: set[str] = set()
    for s in samples:
        all_labels.update(s.get("gold_labels", []))
        all_labels.update(s.get("predicted_labels", []))

    tp_total = 0
    fp_total = 0
    fn_total = 0
    exact_matches = 0
    unknown_gold_total = 0
    unknown_correct = 0

    per_label_stats: dict[str, dict[str, int]] = {
        lbl: {"tp": 0, "fp": 0, "fn": 0} for lbl in sorted(all_labels)
    }

    for s in samples:
        gold = set(s.get("gold_labels", []))
        pred = set(s.get("predicted_labels", []))

        if gold == pred:
            exact_matches += 1

        if "UNKNOWN_OR_INSUFFICIENT_INFO" in gold:
            unknown_gold_total += 1
            if "UNKNOWN_OR_INSUFFICIENT_INFO" in pred:
                unknown_correct += 1

        for lbl in all_labels:
            in_g = lbl in gold
            in_p = lbl in pred
            if in_g and in_p:
                per_label_stats[lbl]["tp"] += 1
                tp_total += 1
            elif in_p and not in_g:
                per_label_stats[lbl]["fp"] += 1
                fp_total += 1
            elif in_g and not in_p:
                per_label_stats[lbl]["fn"] += 1
                fn_total += 1

    per_label_metrics: dict[str, dict[str, float | int]] = {}
    f1_sum = 0.0
    for lbl, st in per_label_stats.items():
        tp, fp, fn = st["tp"], st["fp"], st["fn"]
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        f1_sum += f1
        per_label_metrics[lbl] = {
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "precision": round(prec, 4),
            "recall": round(rec, 4),
            "f1": round(f1, 4),
        }

    micro_p = tp_total / (tp_total + fp_total) if (tp_total + fp_total) > 0 else 0.0
    micro_r = tp_total / (tp_total + fn_total) if (tp_total + fn_total) > 0 else 0.0
    micro_f1 = (2 * micro_p * micro_r / (micro_p + micro_r)) if (micro_p + micro_r) > 0 else 0.0
    macro_f1 = f1_sum / len(all_labels) if all_labels else 0.0

    low_f1_labels = [
        lbl for lbl, m in per_label_metrics.items() if m["f1"] < 0.5
    ]

    return {
        "sample_count": len(samples),
        "label_precision": round(micro_p, 4),
        "label_recall": round(micro_r, 4),
        "micro_f1": round(micro_f1, 4),
        "macro_f1": round(macro_f1, 4),
        "multi_label_accuracy": round(exact_matches / len(samples), 4),
        "unknown_detection_accuracy": (
            round(unknown_correct / unknown_gold_total, 4)
            if unknown_gold_total > 0
            else None
        ),
        "per_label_metrics": per_label_metrics,
        "low_f1_labels": low_f1_labels,
    }


def evaluate_rag_quality(rag_cases: list[dict[str, Any]]) -> dict[str, Any]:
    """
    Evaluate Label-based RAG retrieval and explanation grounding.
    Each case has:
      - target_label: str
      - expected_doc_ids: list[str] (relevant docs for this case)
      - retrieved_chunks: list[dict] (from retrieve_for_label)
      - explanation: str
      - evidence: str
    """
    if not rag_cases:
        return {"case_count": 0, "error": "No RAG evaluation cases provided"}

    prec_scores: list[float] = []
    rec_scores: list[float] = []
    relevance_scores: list[float] = []
    grounded_count = 0
    quality_scores: list[float] = []

    for case in rag_cases:
        target = case["target_label"]
        expected_docs = set(case.get("expected_doc_ids", []))
        chunks = case.get("retrieved_chunks", [])

        # Check strict label isolation + expected doc match
        relevant_hits = [
            c for c in chunks
            if c.get("label_id") == target and (not expected_docs or c.get("document_id") in expected_docs)
        ]
        prec = len(relevant_hits) / len(chunks) if chunks else 0.0
        rec = (
            len({c.get("document_id") for c in relevant_hits}) / len(expected_docs)
            if expected_docs
            else (1.0 if relevant_hits else 0.0)
        )
        prec_scores.append(prec)
        rec_scores.append(min(1.0, rec))

        avg_rel = (
            sum(float(c.get("score", 0.0)) for c in chunks) / len(chunks)
            if chunks
            else 0.0
        )
        relevance_scores.append(avg_rel)

        has_evidence = bool(str(case.get("evidence", "")).strip())
        has_explanation = len(str(case.get("explanation", "")).strip()) >= 15
        if has_evidence and relevant_hits:
            grounded_count += 1
        quality_scores.append(1.0 if (has_evidence and has_explanation and relevant_hits) else 0.5 if has_explanation else 0.0)

    n = len(rag_cases)
    return {
        "case_count": n,
        "retrieval_precision": round(sum(prec_scores) / n, 4),
        "retrieval_recall": round(sum(rec_scores) / n, 4),
        "context_relevance": round(sum(relevance_scores) / n, 4),
        "answer_groundedness": round(grounded_count / n, 4),
        "explanation_quality": round(sum(quality_scores) / n, 4),
    }
