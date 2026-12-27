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

import logging
import re
import time
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

from app.config import TAXONOMY_VERSION
from app.services.label_rag import retrieve_for_labels, seed_default_rag_docs
from app.services.owen_annotator import (
    OwenAPIError,
    annotate_submission,
    call_owen_for_json,
    check_owen_quota,
)
from app.services.taxonomy import get_label, seed_default_taxonomy


SEVEN_ERROR_LABELS = {
    "accepted",
    "wrong_answer",
    "presentation_error",
    "runtime_error",
    "time_limit_exceeded",
    "memory_limit_exceeded",
    "output_limit_exceeded",
}

_UNDECLARED_IDENTIFIER_PATTERNS = (
    re.compile(
        r"""(?:['"`‘“](?P<gcc>[A-Za-z_]\w*)['"`’”]\s+was not declared in this scope|use of undeclared identifier\s+['"`‘“](?P<clang>[A-Za-z_]\w*)['"`’”]|['"`‘“](?P<msvc>[A-Za-z_]\w*)['"`’”]\s*:\s*undeclared identifier)""",
        re.IGNORECASE,
    ),
)
_DIAGNOSTIC_LINE_PATTERNS = (
    re.compile(r"(?m)^.*?:(\d+):\d+:\s*(?:fatal )?error:"),
    re.compile(r"(?m)^.*?\((\d+),\d+\):\s*(?:fatal )?error\b"),
)
_COMPILER_ERROR_PATTERNS = (
    re.compile(r"\b(?:fatal\s+)?error\s*:", re.IGNORECASE),
    re.compile(r"\berror\s+[A-Z]+\d+\s*:", re.IGNORECASE),
)
_SYNTAX_DIAGNOSTIC_PATTERNS = (
    re.compile(r"\bsyntax error\b", re.IGNORECASE),
    re.compile(r"\bexpected\b.{0,100}(?:['`‘“]?[;{}()]|primary-expression|unqualified-id|declaration|identifier|expression)", re.IGNORECASE),
    re.compile(r"\bmissing terminating\b|\bstray\b|\binvalid declarator\b|\binvalid syntax\b", re.IGNORECASE),
)


def _undeclared_identifier(text: str) -> str:
    for pattern in _UNDECLARED_IDENTIFIER_PATTERNS:
        match = pattern.search(text)
        if match:
            return next((value for value in match.groupdict().values() if value), "").lower()
    return ""


def _merge_report_label(existing: dict[str, Any], incoming: dict[str, Any]) -> dict[str, Any]:
    existing_is_compiler = existing.get("evidence_source") == "compiler_diagnostic"
    incoming_is_compiler = incoming.get("evidence_source") == "compiler_diagnostic"
    merged = {**existing, **incoming}
    merged["evidence"] = (
        incoming.get("evidence") if incoming_is_compiler else existing.get("evidence")
    ) or incoming.get("evidence", "")
    merged["explanation"] = existing.get("explanation") or incoming.get("explanation", "")
    merged["suggested_fix"] = existing.get("suggested_fix") or incoming.get("suggested_fix", "")
    merged["suspected_lines"] = sorted(
        set(existing.get("suspected_lines") or []) | set(incoming.get("suspected_lines") or [])
    )
    merged["rag_references"] = list({
        ref.get("filename", str(ref)): ref
        for ref in (existing.get("rag_references") or []) + (incoming.get("rag_references") or [])
    }.values())
    if existing_is_compiler or incoming_is_compiler:
        merged["evidence_source"] = "compiler_diagnostic"
        merged["certainty_level"] = "confirmed_by_compiler"
        merged["confidence"] = 1.0
    return merged


def _deduplicate_report_labels(labels: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Merge repeated reports for the same taxonomy label and source location."""
    deduplicated: list[dict[str, Any]] = []
    for label in labels:
        label_id = label.get("label_id")
        lines = set(label.get("suspected_lines") or [])
        identifier = _undeclared_identifier(
            " ".join(str(label.get(field) or "") for field in ("evidence", "explanation"))
        )
        duplicate_index = None
        for index, current in enumerate(deduplicated):
            if current.get("label_id") != label_id:
                continue
            current_lines = set(current.get("suspected_lines") or [])
            if lines and current_lines and not lines.intersection(current_lines):
                continue
            current_identifier = _undeclared_identifier(
                " ".join(str(current.get(field) or "") for field in ("evidence", "explanation"))
            )
            if identifier and current_identifier and identifier != current_identifier:
                continue
            if not (lines or current_lines or (identifier and current_identifier)):
                continue
            duplicate_index = index
            break
        if duplicate_index is None:
            deduplicated.append(label)
        else:
            deduplicated[duplicate_index] = _merge_report_label(
                deduplicated[duplicate_index],
                label,
            )
    return deduplicated


def _apply_compiler_failure_diagnostic(
    annotation: dict[str, Any],
    *,
    source_code: str,
    compiler_diagnostics: str,
    original_verdict: str,
    output_language: str,
) -> dict[str, Any]:
    """Make compiler failures explicit and prevent them from falling into unknown."""
    diagnostics = compiler_diagnostics.strip()
    if not diagnostics:
        return annotation

    compiler_error_lines = [
        line.strip()
        for line in diagnostics.splitlines()
        if any(pattern.search(line) for pattern in _COMPILER_ERROR_PATTERNS)
    ]
    is_compile_failure = (
        normalize_submission_verdict(original_verdict) == "compile_error"
        or bool(compiler_error_lines)
    )
    if not is_compile_failure:
        return annotation

    evidence = "\n".join(compiler_error_lines[:3]) or diagnostics[:1200]
    identifier = _undeclared_identifier(diagnostics)
    diagnostic_text = diagnostics.lower()
    is_syntax_error = any(
        pattern.search(diagnostic_text) for pattern in _SYNTAX_DIAGNOSTIC_PATTERNS
    )
    label_id = "SYNTAX_ERROR" if is_syntax_error else "COMPILE_LINK_OR_TYPE_ERROR"

    normalized_code = source_code.replace("\r\n", "\n").replace("\r", "\n")
    source_lines = normalized_code.splitlines()
    line_number = None
    for pattern in _DIAGNOSTIC_LINE_PATTERNS:
        match = pattern.search(evidence)
        if match:
            candidate = int(match.group(1))
            if 1 <= candidate <= len(source_lines):
                line_number = candidate
            break

    is_english = (output_language or "").strip().lower() == "en"
    if identifier:
        explanation = (
            f"The compiler reports that `{identifier}` is used but has not been declared in this scope."
            if is_english
            else f"Trình biên dịch báo `{identifier}` được sử dụng nhưng chưa được khai báo trong phạm vi này."
        )
        fix = (
            f"Declare `{identifier}` before this use, or correct the identifier name."
            if is_english
            else f"Khai báo `{identifier}` trước khi dùng hoặc sửa lại tên định danh."
        )
    else:
        explanation = (
            "The compiler rejected the source code. Review the diagnostic and the reported source location."
            if is_english
            else "Trình biên dịch từ chối mã nguồn. Hãy kiểm tra thông báo lỗi và vị trí dòng được nêu."
        )
        fix = (
            "Correct the compiler error shown in the diagnostic."
            if is_english
            else "Sửa lỗi biên dịch được nêu trong thông báo."
        )
    existing_compiler_label = next(
        (
            item for item in annotation.get("labels", [])
            if item.get("label_id") == label_id
        ),
        {},
    )
    compiler_label = {
        "label_id": label_id,
        "confidence": 1.0,
        "severity": "high",
        "evidence": evidence,
        "suspected_lines": [line_number] if line_number is not None else [],
        "explanation": existing_compiler_label.get("explanation") or explanation,
        "suggested_fix": existing_compiler_label.get("suggested_fix") or fix,
        "evidence_source": "compiler_diagnostic",
    }
    primary_explanation = (
        f"The compiler rejected the source code: {evidence}"
        if is_english
        else f"Trình biên dịch từ chối mã nguồn: {evidence}"
    )
    return {
        **annotation,
        "classification_status": "classified",
        "primary_label": "compile_error",
        "primary_label_evidence": primary_explanation,
        "insufficient_evidence": False,
        "needs_review": False,
        "labels": [compiler_label],
    }


def normalize_submission_verdict(verdict: str) -> str:
    normalized = (verdict or "").strip().lower().replace("-", "_").replace(" ", "_")
    aliases = {
        "compile": "compile_error",
        "compile_error": "compile_error",
        "compilation_error": "compile_error",
        "accepted": "accepted",
        "passed": "accepted",
        "wrong_answer": "wrong_answer",
        "wa": "wrong_answer",
        "runtime_error": "runtime_error",
        "runtime": "runtime_error",
        "rte": "runtime_error",
        "time_limit_exceeded": "time_limit_exceeded",
        "time_limit": "time_limit_exceeded",
        "tle": "time_limit_exceeded",
        "memory_limit_exceeded": "memory_limit_exceeded",
        "memory_limit": "memory_limit_exceeded",
        "mle": "memory_limit_exceeded",
        "output_limit_exceeded": "output_limit_exceeded",
        "presentation_error": "presentation_error",
        "pe": "presentation_error",
    }
    return aliases.get(normalized, "")


def build_error_annotations(
    *,
    report_labels: list[dict[str, Any]],
    source_code: str,
    verdict: str,
    compiler_diagnostics: str = "",
) -> list[dict[str, Any]]:
    normalized_verdict = normalize_submission_verdict(verdict)
    if normalized_verdict in {"", "accepted", "compile_error"}:
        return []

    label_by_verdict = {
        "wrong_answer": "wrong_answer",
        "runtime_error": "runtime_error",
        "time_limit_exceeded": "time_limit_exceeded",
        "memory_limit_exceeded": "memory_limit_exceeded",
        "output_limit_exceeded": "output_limit_exceeded",
    }
    verdict_label = label_by_verdict.get(normalized_verdict)
    if normalized_verdict == "presentation_error":
        verdict_label = "presentation_error"
    if not verdict_label:
        return []

    total_lines = max(1, len(source_code.replace("\r\n", "\n").splitlines()))
    annotations: list[dict[str, Any]] = []
    seen_labels: set[str] = set()

    for item in report_labels:
        label_id = str(item.get("label_id") or "")
        if label_id in {"UNKNOWN_OR_INSUFFICIENT_INFO", "QUALITY_NO_ERROR"}:
            continue

        mapped_label = verdict_label
        evidence_text = f"{item.get('evidence', '')} {item.get('explanation', '')}".lower()
        if normalized_verdict == "wrong_answer" and label_id == "IO_OUTPUT_ERROR":
            presentation_terms = (
                "format", "newline", "whitespace", "spaces", "spacing",
                "precision", "setprecision", "trailing", "indent",
                "định dạng", "khoảng trắng", "xuống dòng", "precision",
            )
            if any(term in evidence_text for term in presentation_terms):
                mapped_label = "presentation_error"

        if mapped_label in seen_labels:
            continue
        seen_labels.add(mapped_label)

        suspected = item.get("suspected_lines") or []
        valid_lines = [
            int(line) for line in suspected
            if isinstance(line, int) and 1 <= line <= total_lines
        ]
        line_start = min(valid_lines) if valid_lines else None
        line_end = max(valid_lines) if valid_lines else None

        evidence_source = "llm_explanation"
        if normalized_verdict in {"runtime_error", "time_limit_exceeded", "memory_limit_exceeded", "output_limit_exceeded"}:
            evidence_source = "runtime_test"
        if line_start is not None:
            evidence_source = "llm_explanation"

        reason = str(item.get("explanation") or item.get("evidence") or "").strip()
        if len(reason) > 500:
            reason = reason[:497].rstrip() + "..."
        if not reason:
            continue

        confidence = item.get("confidence")
        if evidence_source == "llm_explanation":
            confidence_note = "Nhận định suy luận từ LLM; vị trí cần kiểm tra khi có dòng cụ thể."
            if line_start is None:
                confidence_note = "Nhận định suy luận từ LLM; chưa xác định được dòng cụ thể."
        else:
            confidence_note = "Kết luận dựa trên kết quả thực thi/test case đã xác nhận."

        annotations.append({
            "label_id": mapped_label,
            "line_start": line_start,
            "line_end": line_end,
            "evidence_source": evidence_source,
            "confidence_note": confidence_note,
            "reason": reason,
        })

    if not annotations:
        return []
    return annotations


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
    if label_item.get("evidence_source") == "compiler_diagnostic":
        return "confirmed_by_compiler"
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
    stdout: str = "",
    expected_stdout: str = "",
    output_diff: str = "",
    exit_code: int | None = None,
    model_predictions: dict[str, Any] | None = None,
    consensus_label: str = "",
    consensus_status: str = "",
    problem_description: str = "",
    llm_caller: Any = None,
    db_path: Path | None = None,
    output_language: str = "vi",
) -> dict[str, Any]:
    """
    Execute the full Owen + Label-based RAG pipeline and return a structured report.
    """
    started = time.monotonic()
    rag_status = "ok"
    rag_warning = ""
    try:
        seed_default_taxonomy(db_path=db_path)
        seed_default_rag_docs(db_path=db_path)
    except Exception as exc:
        logger.warning("event=owen_rag_seed_warning submission_id=%s err=%s", submission_id, exc)
        rag_status = "unavailable"
        rag_warning = f"RAG initialization warning: {exc}"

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
            stdout=stdout,
            expected_stdout=expected_stdout,
            output_diff=output_diff,
            exit_code=exit_code,
            model_predictions=model_predictions,
            consensus_label=consensus_label,
            consensus_status=consensus_status,
            problem_description=problem_description,
            llm_caller=llm_caller,
            db_path=db_path,
            save_to_db=False,
            output_language=output_language,
        )
        annotation = _apply_compiler_failure_diagnostic(
            annotation,
            source_code=prep["normalized_code"],
            compiler_diagnostics=compiler_diagnostics,
            original_verdict=original_verdict,
            output_language=output_language,
        )
    except OwenAPIError as exc:
        quota = check_owen_quota()
        duration_ms = round((time.monotonic() - started) * 1000)
        logger.warning(
            "event=owen_rag_failed submission_id=%s duration_ms=%d ollama_status=unavailable rag_status=%s err=%s",
            submission_id, duration_ms, rag_status, exc,
        )
        return {
            "pipeline_version": "owen-rag-v1",
            "taxonomy_version": TAXONOMY_VERSION,
            "analysis_status": "error",
            "ollama_status": "unavailable",
            "rag_status": rag_status,
            "rag_warning": rag_warning,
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
            "analysis_time_ms": duration_ms,
        }

    # 3. Label Selection & Enrichment
    raw_labels = _deduplicate_report_labels(annotation.get("labels", []))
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
        spec = None
        try:
            spec = get_label(lbl_id, db_path=db_path)
        except Exception as exc:
            logger.warning("event=owen_get_label_warning submission_id=%s label_id=%s err=%s", submission_id, lbl_id, exc)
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
        elif certainty == "confirmed_by_compiler":
            confirmed_errors.append(enriched)
        elif certainty == "probable_error":
            probable_errors.append(enriched)
        elif certainty == "potential_issue":
            potential_issues.append(enriched)
        else:
            insufficient_evidence_items.append(enriched)

    # 4. Label-based RAG Retrieval (strictly isolated per label_id; non-fatal on failure)
    rag_query = "\n".join(
        [compiler_diagnostics[:400]]
        + [f"{x.get('evidence', '')} {x.get('explanation', '')}" for x in enriched_labels]
    ).strip() or prep["normalized_code"][:500]

    rag_references: dict[str, list[dict[str, Any]]] = {}
    if selected_label_ids:
        try:
            rag_references = retrieve_for_labels(
                label_ids=selected_label_ids,
                query=rag_query,
                top_k_per_label=2,
                db_path=db_path,
            )
            has_any_refs = any(bool(v) for v in rag_references.values())
            rag_status = "ok" if has_any_refs else "empty"
        except Exception as exc:
            logger.warning(
                "event=owen_rag_retrieval_failed submission_id=%s labels=%s err=%s",
                submission_id, selected_label_ids, exc,
            )
            rag_references = {}
            rag_status = "unavailable"
            rag_warning = "Knowledge base retrieval unavailable; analysis proceeded without RAG references."
    else:
        rag_status = "empty"

    # 5. Evidence-based Response Generation (strictly grounded in retrieved docs & code evidence)
    for lbl in enriched_labels:
        lbl_id = lbl["label_id"]
        refs = rag_references.get(lbl_id, [])
        lbl["rag_references"] = refs
        if not lbl.get("suggested_fix") and refs:
            try:
                spec = get_label(lbl_id, db_path=db_path)
                if spec:
                    lbl["suggested_fix"] = spec["fix_guide"]
            except Exception:
                pass

    compiler_confirmed = any(
        item.get("evidence_source") == "compiler_diagnostic"
        for item in enriched_labels
    )
    is_en = (output_language or "").strip().lower() == "en"
    if compiler_confirmed:
        if is_en:
            overall = "The compiler confirmed an undeclared identifier. See the diagnostic evidence and source line below."
        else:
            overall = "Trình biên dịch xác nhận có định danh chưa được khai báo. Xem bằng chứng chẩn đoán và dòng nguồn bên dưới."
    elif classification_status == "no_error" or (
        len(enriched_labels) == 1 and enriched_labels[0]["label_id"] == "QUALITY_NO_ERROR"
    ):
        if is_en:
            overall = "No clear error was detected in the source code from the available evidence (Owen prediction, not yet verified ground truth)."
        else:
            overall = "Chưa phát hiện lỗi rõ ràng trong mã nguồn dựa trên bằng chứng hiện có (dự đoán của Owen, chưa phải ground truth đã xác minh)."
    elif classification_status == "unknown" or (
        len(enriched_labels) == 1 and enriched_labels[0]["label_id"] == "UNKNOWN_OR_INSUFFICIENT_INFO"
    ):
        if is_en:
            overall = "Insufficient evidence to conclude a specific root cause. Please provide more problem context or execution logs."
        else:
            overall = "Chưa đủ bằng chứng để kết luận nguyên nhân lỗi cụ thể. Cần bổ sung ngữ cảnh đề bài hoặc log thực thi."
    else:
        if is_en:
            names = ", ".join(f"{x.get('name_en') or x['name_vi']} ({x['label_id']})" for x in enriched_labels)
            overall = f"Owen detected {len(enriched_labels)} issue group(s): {names}. (Automated analysis, not yet verified by an admin)."
        else:
            names = ", ".join(f"{x['name_vi']} ({x['label_id']})" for x in enriched_labels)
            overall = f"Owen phát hiện {len(enriched_labels)} nhóm vấn đề: {names}. (Kết quả phân tích tự động, chưa qua quản trị viên xác minh)."

    duration_ms = round((time.monotonic() - started) * 1000)
    logger.info(
        "event=owen_rag_completed submission_id=%s duration_ms=%d analysis_status=%s primary_label=%s rag_status=%s ollama_status=ok",
        submission_id,
        duration_ms,
        classification_status,
        annotation.get("primary_label") or "",
        rag_status,
    )

    return {
        "pipeline_version": "owen-rag-v1",
        "taxonomy_version": TAXONOMY_VERSION,
        "model_name": annotation.get("model_name", ""),
        "analysis_mode": "error_analysis",
        "analysis_status": classification_status,
        "ollama_status": "ok",
        "rag_status": rag_status,
        "rag_warning": rag_warning,
        "primary_label": annotation.get("primary_label"),
        "primary_label_evidence": annotation.get("primary_label_evidence", ""),
        "insufficient_evidence": annotation.get("insufficient_evidence", True),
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
        "error_annotations": build_error_annotations(
            report_labels=enriched_labels,
            source_code=code,
            verdict=original_verdict,
            compiler_diagnostics=compiler_diagnostics,
        ),
        "analysis_time_ms": duration_ms,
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
    rag_status = "ok"
    rag_warning = ""
    try:
        seed_default_taxonomy(db_path=db_path)
        seed_default_rag_docs(db_path=db_path)
    except Exception as exc:
        logger.warning("event=owen_potential_seed_warning problem_id=%s err=%s", problem_id, exc)
        rag_status = "unavailable"
        rag_warning = f"RAG initialization warning: {exc}"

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

    rag_refs: dict[str, list[dict[str, Any]]] = {}
    try:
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
    except Exception as exc:
        logger.warning("event=owen_potential_rag_failed problem_id=%s err=%s", problem_id, exc)
        rag_status = "unavailable"
        rag_warning = "Knowledge base retrieval unavailable; analysis proceeded without RAG references."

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
        "Keep text fields concise and on one line; escape quotes and backslashes inside strings. "
        "Never use raw line breaks inside a JSON string or markdown fences.\n"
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

    try:
        parsed, model_name, _ = call_owen_for_json(prompt, caller=llm_caller)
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
    rag_status = "ok"
    rag_warning = ""
    try:
        seed_default_taxonomy(db_path=db_path)
        seed_default_rag_docs(db_path=db_path)
    except Exception as exc:
        logger.warning("event=owen_optimize_seed_warning problem_id=%s err=%s", problem_id, exc)
        rag_status = "unavailable"
        rag_warning = f"RAG initialization warning: {exc}"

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

    rag_refs: dict[str, list[dict[str, Any]]] = {}
    try:
        rag_refs = retrieve_for_labels(
            label_ids=["PERF_INEFFICIENT_LOGIC", "DESIGN_STRUCTURE_ISSUE"],
            query=f"{problem_description[:400]}\n{prep['normalized_code'][:800]}",
            top_k_per_label=2,
            db_path=db_path,
        )
    except Exception as exc:
        logger.warning("event=owen_optimize_rag_failed problem_id=%s err=%s", problem_id, exc)
        rag_status = "unavailable"
        rag_warning = "Knowledge base retrieval unavailable; analysis proceeded without RAG references."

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
        "Keep text fields concise and on one line; escape quotes and backslashes inside strings. "
        "Never use raw line breaks inside a JSON string or markdown fences.\n"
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

    try:
        parsed, model_name, _ = call_owen_for_json(prompt, caller=llm_caller)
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

