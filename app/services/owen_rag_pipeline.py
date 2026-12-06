"""
app/services/owen_rag_pipeline.py — End-to-end Owen + Label-based RAG analysis pipeline.

Flow:
  CODE PREPROCESSING
    -> OWEN CODE ANALYSIS
    -> ERROR CLASSIFICATION (fixed taxonomy)
    -> LABEL SELECTION
    -> LABEL-BASED RAG RETRIEVAL (strictly isolated per label_id)
    -> EVIDENCE-BASED RESPONSE GENERATION
    -> FINAL ANALYSIS REPORT
"""
from __future__ import annotations

import time
from pathlib import Path
from typing import Any

from app.config import TAXONOMY_VERSION
from app.services.label_rag import retrieve_for_labels, seed_default_rag_docs
from app.services.owen_annotator import (
    OwenAPIError,
    _extract_json_object,
    annotate_submission,
    call_owen_llm,
    check_owen_quota,
)
from app.services.taxonomy import get_label, seed_default_taxonomy


def preprocess_code(source_code: str) -> dict[str, Any]:
    """Basic preprocessing: normalize newlines, count lines, extract key tokens."""
    normalized = source_code.replace("\r\n", "\n").replace("\r", "\n")
    lines = normalized.splitlines()
    return {
        "normalized_code": normalized,
        "line_count": len(lines),
        "char_count": len(normalized),
        "is_empty": not normalized.strip(),
    }


def _categorize_certainty(
    label_item: dict[str, Any],
    classification_status: str,
) -> str:
    """
    Distinguish certainty levels clearly without treating Owen predictions
    as verified ground truth.
    """
    lbl_id = label_item.get("label_id", "")
    conf = float(label_item.get("confidence", 0.0))
    has_lines = bool(label_item.get("suspected_lines"))

    if lbl_id == "UNKNOWN_OR_INSUFFICIENT_INFO" or classification_status == "unknown":
        return "insufficient_evidence"
    if lbl_id == "QUALITY_POTENTIAL_ISSUE":
        return "potential_issue"
    if classification_status == "uncertain" or conf < 0.6:
        return "probable_error"
    if conf >= 0.75 and has_lines:
        return "confirmed_by_owen"
    return "probable_error"


def run_owen_rag_analysis(
    *,
    code: str,
    problem_id: str = "",
    submission_id: str = "live_analysis",
    original_verdict: str = "",
    compiler_diagnostics: str = "",
    problem_description: str = "",
    llm_caller: Any = None,
    db_path: Path | None = None,
    output_language: str = "vi",
) -> dict[str, Any]:
    """
    Execute the full Owen + Label-based RAG pipeline and return a structured report.
    """
    started = time.monotonic()
    seed_default_taxonomy(db_path=db_path)
    seed_default_rag_docs(db_path=db_path)

    # 1. Code Preprocessing
    prep = preprocess_code(code)
    if prep["is_empty"]:
        return {
            "pipeline_version": "owen-rag-v1",
            "taxonomy_version": TAXONOMY_VERSION,
            "analysis_status": "unknown",
            "is_verified_ground_truth": False,
            "prediction_source": "owen_unverified",
            "overall_assessment": "Không thể phân tích vì mã nguồn trống.",
            "detected_groups": [],
            "labels": [],
            "certainty_breakdown": {
                "confirmed_errors": [],
                "probable_errors": [],
                "potential_issues": [],
                "insufficient_evidence": ["Source code is empty."],
            },
            "rag_references": {},
            "analysis_time_ms": round((time.monotonic() - started) * 1000),
        }

    # 2. Owen Code Analysis & Error Classification
    try:
        annotation = annotate_submission(
            submission_id=submission_id,
            source_code=prep["normalized_code"],
            problem_id=problem_id,
            original_verdict=original_verdict,
            compiler_diagnostics=compiler_diagnostics,
            problem_description=problem_description,
            llm_caller=llm_caller,
            db_path=db_path,
            save_to_db=False,
            output_language=output_language,
        )
    except OwenAPIError as exc:
        quota = check_owen_quota()
        return {
            "pipeline_version": "owen-rag-v1",
            "taxonomy_version": TAXONOMY_VERSION,
            "analysis_status": "error",
            "is_verified_ground_truth": False,
            "prediction_source": "owen_unavailable",
            "overall_assessment": f"Không thể hoàn tất phân tích Owen: {exc}",
            "error": str(exc),
            "owen_status": quota,
            "detected_groups": [],
            "labels": [],
            "certainty_breakdown": {
                "confirmed_errors": [],
                "probable_errors": [],
                "potential_issues": [],
                "insufficient_evidence": [str(exc)],
            },
            "rag_references": {},
            "analysis_time_ms": round((time.monotonic() - started) * 1000),
        }

    # 3. Label Selection & Enrichment
    raw_labels: list[dict[str, Any]] = annotation.get("labels", [])
    classification_status = annotation.get("classification_status", "uncertain")

    selected_label_ids: list[str] = []
    enriched_labels: list[dict[str, Any]] = []
    detected_groups: list[str] = []

    confirmed_errors: list[dict[str, Any]] = []
    probable_errors: list[dict[str, Any]] = []
    potential_issues: list[dict[str, Any]] = []
    insufficient_evidence_items: list[dict[str, Any]] = []

    for item in raw_labels:
        lbl_id = item["label_id"]
        spec = get_label(lbl_id, db_path=db_path)
        group_name = spec["group_name"] if spec else "Unknown"
        if group_name not in detected_groups:
            detected_groups.append(group_name)

        certainty = _categorize_certainty(item, classification_status)
        enriched = {
            **item,
            "name_en": spec["name_en"] if spec else lbl_id,
            "name_vi": spec["name_vi"] if spec else lbl_id,
            "group_name": group_name,
            "certainty_level": certainty,
            "is_verified_ground_truth": False,
        }
        enriched_labels.append(enriched)

        if lbl_id not in {"UNKNOWN_OR_INSUFFICIENT_INFO", "QUALITY_NO_ERROR"}:
            selected_label_ids.append(lbl_id)

        if certainty == "confirmed_by_owen":
            confirmed_errors.append(enriched)
        elif certainty == "probable_error":
            probable_errors.append(enriched)
        elif certainty == "potential_issue":
            potential_issues.append(enriched)
        else:
            insufficient_evidence_items.append(enriched)

    # 4. Label-based RAG Retrieval (strictly isolated per label_id)
    rag_query = "\n".join(
        [compiler_diagnostics[:400]]
        + [f"{x.get('evidence', '')} {x.get('explanation', '')}" for x in enriched_labels]
    ).strip() or prep["normalized_code"][:500]

    rag_references = retrieve_for_labels(
        label_ids=selected_label_ids,
        query=rag_query,
        top_k_per_label=2,
        db_path=db_path,
    )

    # 5. Evidence-based Response Generation (strictly grounded in retrieved docs & code evidence)
    for lbl in enriched_labels:
        lbl_id = lbl["label_id"]
        refs = rag_references.get(lbl_id, [])
        lbl["rag_references"] = refs
        if not lbl.get("suggested_fix") and refs:
            spec = get_label(lbl_id, db_path=db_path)
            if spec:
                lbl["suggested_fix"] = spec["fix_guide"]

    if classification_status == "no_error" or (
        len(enriched_labels) == 1 and enriched_labels[0]["label_id"] == "QUALITY_NO_ERROR"
    ):
        overall = "Chưa phát hiện lỗi rõ ràng trong mã nguồn dựa trên bằng chứng hiện có (dự đoán của Owen, chưa phải ground truth đã xác minh)."
    elif classification_status == "unknown" or (
        len(enriched_labels) == 1 and enriched_labels[0]["label_id"] == "UNKNOWN_OR_INSUFFICIENT_INFO"
    ):
        overall = "Chưa đủ bằng chứng để kết luận nguyên nhân lỗi cụ thể. Cần bổ sung ngữ cảnh đề bài hoặc log thực thi."
    else:
        names = ", ".join(f"{x['name_vi']} ({x['label_id']})" for x in enriched_labels)
        overall = f"Owen phát hiện {len(enriched_labels)} nhóm vấn đề: {names}. (Kết quả phân tích tự động, chưa qua quản trị viên xác minh)."

    return {
        "pipeline_version": "owen-rag-v1",
        "taxonomy_version": TAXONOMY_VERSION,
        "model_name": annotation.get("model_name", ""),
        "analysis_mode": "error_analysis",
        "analysis_status": classification_status,
        "is_verified_ground_truth": False,
        "prediction_source": "owen_unverified",
        "needs_review": annotation.get("needs_review", False),
        "overall_assessment": overall,
        "detected_groups": detected_groups,
        "labels": enriched_labels,
        "certainty_breakdown": {
            "confirmed_errors": confirmed_errors,
            "probable_errors": probable_errors,
            "potential_issues": potential_issues,
            "insufficient_evidence": insufficient_evidence_items,
        },
        "rag_references": rag_references,
        "validation_warnings": annotation.get("validation_warnings", []),
        "analysis_time_ms": round((time.monotonic() - started) * 1000),
    }


def analyze_accepted_potential_issues(
    *,
    code: str,
    problem_id: str = "",
    problem_description: str = "",
    llm_caller: Any = None,
    db_path: Path | None = None,
    output_language: str = "vi",
) -> dict[str, Any]:
    """Analyze edge cases and potential risks for code that passed current test cases."""
    started = time.monotonic()
    seed_default_taxonomy(db_path=db_path)
    seed_default_rag_docs(db_path=db_path)

    prep = preprocess_code(code)
    if prep["is_empty"]:
        return {
            "pipeline_version": "owen-rag-v1",
            "analysis_mode": "potential_issues",
            "analysis_status": "unknown",
            "overall_assessment": "Mã nguồn trống.",
            "potential_issues": [],
            "rag_references": {},
            "analysis_time_ms": 0,
        }

    rag_refs = retrieve_for_labels(
        label_ids=[
            "LOGIC_MISSING_EDGE_CASE",
            "QUALITY_POTENTIAL_ISSUE",
            "TYPE_MISMATCH_OR_OVERFLOW",
            "MEMORY_INVALID_ACCESS_OR_BOUNDS",
        ],
        query=f"{problem_description[:400]}\n{prep['normalized_code'][:800]}",
        top_k_per_label=1,
        db_path=db_path,
    )

    target_lang = "English" if (output_language or "").strip().lower() == "en" else "Vietnamese"
    prompt = (
        "You are an expert C/C++ code reviewer analyzing an ACCEPTED solution for hidden edge cases and potential risks.\n"
        f"Output language: {target_lang}. Explain the code analysis in {target_lang}. Keep technical identifiers, variable/function names, C++ code, and error labels unchanged.\n"
        "Check strictly for: empty/minimal inputs (N=0, N=1), maximum constraints, negative/zero values, integer overflow (32-bit vs 64-bit), "
        "array/vector bounds, uninitialized variables, and I/O edge cases.\n"
        "If the code already handles all constraints safely, set `has_potential_issues` to false and state that clearly. Do NOT invent fake issues.\n"
        f"Problem ID: {problem_id or 'unknown'}\n"
        f"Problem Description: {problem_description.strip()[:1200] or '(not provided)'}\n\n"
        f"Source Code:\n```cpp\n{prep['normalized_code'][:5000]}\n```\n\n"
        "Return ONLY raw JSON with this schema:\n"
        "{\n"
        '  "has_potential_issues": true,\n'
        f'  "overall_assessment": "Summary in {target_lang}",\n'
        '  "potential_issues": [\n'
        "    {\n"
        '      "title": "Short issue title",\n'
        '      "category": "LOGIC_MISSING_EDGE_CASE | TYPE_MISMATCH_OR_OVERFLOW | MEMORY_INVALID_ACCESS_OR_BOUNDS | QUALITY_POTENTIAL_ISSUE",\n'
        '      "risk_level": "low | medium | high",\n'
        '      "suspected_lines": [1],\n'
        '      "trigger_case": "Concrete input/condition that could trigger a failure",\n'
        '      "explanation": "Why this is a risk",\n'
        '      "mitigation": "How to guard against it"\n'
        "    }\n"
        "  ]\n"
        "}\n"
    )

    caller = llm_caller or call_owen_llm
    try:
        raw_text, model_name = caller(prompt)
        parsed = _extract_json_object(raw_text)
    except OwenAPIError as exc:
        return {
            "pipeline_version": "owen-rag-v1",
            "analysis_mode": "potential_issues",
            "analysis_status": "error",
            "error": str(exc),
            "owen_status": check_owen_quota(),
            "overall_assessment": f"Không thể hoàn tất phân tích trường hợp biên: {exc}",
            "potential_issues": [],
            "rag_references": rag_refs,
            "analysis_time_ms": round((time.monotonic() - started) * 1000),
        }

    issues = parsed.get("potential_issues")
    if not isinstance(issues, list):
        issues = []

    return {
        "pipeline_version": "owen-rag-v1",
        "taxonomy_version": TAXONOMY_VERSION,
        "model_name": model_name,
        "analysis_mode": "potential_issues",
        "analysis_status": "classified",
        "is_verified_ground_truth": False,
        "has_potential_issues": bool(parsed.get("has_potential_issues", bool(issues))),
        "overall_assessment": str(parsed.get("overall_assessment", "")).strip()
        or "Đã hoàn tất phân tích các trường hợp đặc biệt cho code Accepted.",
        "potential_issues": issues,
        "rag_references": rag_refs,
        "analysis_time_ms": round((time.monotonic() - started) * 1000),
    }


def analyze_accepted_optimization(
    *,
    code: str,
    problem_id: str = "",
    problem_description: str = "",
    llm_caller: Any = None,
    db_path: Path | None = None,
    output_language: str = "vi",
) -> dict[str, Any]:
    """
    Analyze an ACCEPTED solution for Time/Space complexity, C++ Best Practices,
    and Algorithm Optimization. Returns the 8 required output sections.
    """
    started = time.monotonic()
    seed_default_taxonomy(db_path=db_path)
    seed_default_rag_docs(db_path=db_path)

    prep = preprocess_code(code)
    if prep["is_empty"]:
        return {
            "pipeline_version": "owen-rag-v1",
            "analysis_mode": "optimize",
            "analysis_status": "unknown",
            "current_assessment": "Mã nguồn trống.",
            "rag_references": {},
            "analysis_time_ms": 0,
        }

    rag_refs = retrieve_for_labels(
        label_ids=["PERF_INEFFICIENT_LOGIC", "DESIGN_STRUCTURE_ISSUE"],
        query=f"{problem_description[:400]}\n{prep['normalized_code'][:800]}",
        top_k_per_label=2,
        db_path=db_path,
    )

    target_lang = "English" if (output_language or "").strip().lower() == "en" else "Vietnamese"
    prompt = (
        "You are an expert C++ competitive programming & performance engineer reviewing an ACCEPTED solution.\n"
        f"Output language: {target_lang}. Explain the code analysis in {target_lang}. Keep technical identifiers, variable/function names, C++ code, and error labels unchanged.\n"
        "Analyze optimization potential across:\n"
        "A. Time Complexity (Big-O, unnecessary nested loops, repeated computations, better algorithm)\n"
        "B. Space Complexity (memory usage, unnecessary allocations/copies)\n"
        "C. C++ Best Practices (const/reference, STL usage, fast I/O if needed, readability)\n"
        "D. Algorithm Optimization (compare current vs improved complexity & trade-offs)\n\n"
        "STRICT RULES:\n"
        "1. Do NOT rewrite code just for cosmetic style changes.\n"
        "2. Do NOT sacrifice correctness for speed.\n"
        "3. Do NOT suggest a theoretically faster algorithm that is impractical for the problem constraints.\n"
        "4. If the current code is ALREADY well-optimized and appropriate, set `already_optimal: true`, say so clearly, and leave `optimized_code` empty.\n\n"
        f"Problem ID: {problem_id or 'unknown'}\n"
        f"Problem Description: {problem_description.strip()[:1200] or '(not provided)'}\n\n"
        f"Source Code:\n```cpp\n{prep['normalized_code'][:5000]}\n```\n\n"
        f"Return ONLY raw JSON matching this exact schema (use {target_lang} for explanations):\n"
        "{\n"
        '  "already_optimal": false,\n'
        '  "current_assessment": "1. Đánh giá code hiện tại",\n'
        '  "current_time_complexity": "2. Time Complexity hiện tại (Big-O + giải thích)",\n'
        '  "current_space_complexity": "3. Space Complexity hiện tại (Big-O + giải thích)",\n'
        '  "optimization_opportunities": ["4. Điểm có thể tối ưu (Time/Space/Best Practices/Algorithm)"],\n'
        '  "proposed_solution": "5. Giải pháp đề xuất & so sánh ưu nhược điểm",\n'
        '  "optimized_time_complexity": "6. Time Complexity sau tối ưu",\n'
        '  "optimized_space_complexity": "7. Space Complexity sau tối ưu",\n'
        '  "optimized_code": "8. Code C++ sau tối ưu (để chuỗi rỗng nếu already_optimal=true hoặc không có cải thiện thực sự)"\n'
        "}\n"
    )

    caller = llm_caller or call_owen_llm
    try:
        raw_text, model_name = caller(prompt)
        parsed = _extract_json_object(raw_text)
    except OwenAPIError as exc:
        return {
            "pipeline_version": "owen-rag-v1",
            "analysis_mode": "optimize",
            "analysis_status": "error",
            "error": str(exc),
            "owen_status": check_owen_quota(),
            "current_assessment": f"Không thể hoàn tất phân tích tối ưu: {exc}",
            "rag_references": rag_refs,
            "analysis_time_ms": round((time.monotonic() - started) * 1000),
        }

    opps = parsed.get("optimization_opportunities")
    if not isinstance(opps, list):
        opps = [str(opps)] if opps else []

    already_opt = bool(parsed.get("already_optimal", False))
    opt_code = "" if already_opt else str(parsed.get("optimized_code", "")).strip()

    return {
        "pipeline_version": "owen-rag-v1",
        "taxonomy_version": TAXONOMY_VERSION,
        "model_name": model_name,
        "analysis_mode": "optimize",
        "analysis_status": "classified",
        "is_verified_ground_truth": False,
        "already_optimal": already_opt,
        "current_assessment": str(parsed.get("current_assessment", "")).strip(),
        "current_time_complexity": str(parsed.get("current_time_complexity", "")).strip(),
        "current_space_complexity": str(parsed.get("current_space_complexity", "")).strip(),
        "optimization_opportunities": [str(x) for x in opps],
        "proposed_solution": str(parsed.get("proposed_solution", "")).strip(),
        "optimized_time_complexity": str(parsed.get("optimized_time_complexity", "")).strip(),
        "optimized_space_complexity": str(parsed.get("optimized_space_complexity", "")).strip(),
        "optimized_code": opt_code,
        "rag_references": rag_refs,
        "analysis_time_ms": round((time.monotonic() - started) * 1000),
    }

