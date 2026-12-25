"""
app/services/owen_annotator.py — Owen-based C/C++ error analysis, annotation,
JSON schema validation, and batch dataset pipeline with retry/resume.
"""
from __future__ import annotations

import csv
import hashlib
import json
import logging
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field, ValidationError

from app.config import (
    AI_API_KEY,
    AI_BASE_URL,
    AI_MODEL,
    OWEN_PIPELINE_DIR,
    QWEN_BASE_URL,
    QWEN_ENABLED,
    QWEN_MODEL,
    QWEN_NUM_PREDICT,
    QWEN_TIMEOUT_SECONDS,
    TAXONOMY_VERSION,
)
from app.services.db_store import db_session, ensure_schema
from app.services.primary_labels import PRIMARY_LABELS
from app.services.taxonomy import get_taxonomy_summary_for_prompt, get_valid_label_ids

logger = logging.getLogger(__name__)
_OLLAMA_SEMAPHORE = threading.Semaphore(2)

OWEN_ALLOWED_LABELS = frozenset({
    "wrong_answer",
    "runtime_error",
    "time_limit_exceeded",
    "unknown",
})


class OwenAPIError(RuntimeError):
    """Raised when Owen LLM provider fails or returns invalid output."""


class OwenLabelItem(BaseModel):
    label_id: str = Field(min_length=1)
    confidence: float = Field(ge=0.0, le=1.0)
    severity: Literal["low", "medium", "high", "critical"] = "medium"
    evidence: str = Field(min_length=3)
    suspected_lines: list[int] = Field(default_factory=list)
    explanation: str = Field(min_length=3)
    suggested_fix: str = ""


class OwenAnnotationOutput(BaseModel):
    submission_id: str = Field(min_length=1)
    problem_id: str = ""
    classification_status: Literal["classified", "uncertain", "unknown", "no_error"]
    labels: list[OwenLabelItem] = Field(default_factory=list)
    primary_label: str | None = None
    primary_label_evidence: str = ""
    insufficient_evidence: bool = False
    needs_review: bool = False


def check_owen_quota(timeout: float = 3.0) -> dict[str, Any]:
    """
    Check Owen/LLM provider availability and quota status before running a batch.
    Local Ollama (qwen3.5:4b) has no external token quota limit when reachable.
    """
    if QWEN_ENABLED:
        try:
            req = urllib.request.Request(f"{QWEN_BASE_URL}/api/tags")
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                data = json.loads(resp.read().decode("utf-8", errors="replace"))
            models = [m.get("name", "") for m in data.get("models", [])]
            has_model = any(QWEN_MODEL in m for m in models)
            return {
                "available": has_model,
                "provider": "ollama_local",
                "model": QWEN_MODEL,
                "quota_unlimited_local": True,
                "available_models": models,
                "reason": "" if has_model else f"Model {QWEN_MODEL} not found in Ollama",
            }
        except Exception as exc:
            if not AI_API_KEY:
                return {
                    "available": False,
                    "provider": "ollama_local",
                    "model": QWEN_MODEL,
                    "quota_unlimited_local": True,
                    "reason": f"Ollama unreachable at {QWEN_BASE_URL}: {exc}",
                }

    if AI_API_KEY:
        return {
            "available": True,
            "provider": "openai_compatible",
            "model": AI_MODEL,
            "quota_unlimited_local": False,
            "reason": "External API key configured",
        }

    return {
        "available": False,
        "provider": "none",
        "model": "",
        "quota_unlimited_local": False,
        "reason": "Neither local Ollama nor AI_API_KEY is configured",
    }


def _numbered_code(source_code: str) -> str:
    lines = source_code.splitlines()
    return "\n".join(f"{idx}: {line}" for idx, line in enumerate(lines, start=1))


def build_owen_annotation_prompt(
    *,
    submission_id: str,
    source_code: str,
    problem_id: str = "",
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
    db_path: Path | None = None,
    output_language: str = "vi",
) -> str:
    taxonomy_text = get_taxonomy_summary_for_prompt(db_path=db_path)
    numbered = _numbered_code(source_code[:6000])
    diag_block = compiler_diagnostics.strip()[:1500] or "(none)"
    desc_block = problem_description.strip()[:1500] or "(not provided)"
    predictions_block = json.dumps(model_predictions or {}, ensure_ascii=False)[:2000]
    target_lang = "English" if (output_language or "").strip().lower() == "en" else "Vietnamese"

    return (
        "You are Owen, a strict static and semantic C/C++ code error analyzer.\n"
        "Analyze the submission below and return ONLY valid JSON matching the required schema.\n"
        f"Output language: {target_lang}.\n"
        f"Write `explanation` and `suggested_fix` in {target_lang}. Keep all `label_id` values, technical identifiers, variable/function names, and C++ code snippets unchanged.\n\n"
        "JSON RULES: Keep string values concise and on one line. Escape any quotation mark or backslash inside strings. "
        "Never put raw line breaks inside a JSON string; do not add markdown fences or comments.\n"
        "MANDATORY RULES:\n"
        "1. Only assign a label when there is concrete evidence in the source code or compiler diagnostics.\n"
        "2. Do NOT infer errors solely from variable names.\n"
        "3. Do NOT assume every Wrong Answer is a logic error; check I/O, types, overflow, bounds.\n"
        "4. Do NOT assume every Runtime Error is a memory error; check division by zero, infinite recursion, etc.\n"
        "5. Distinguish confirmed errors from uncertain/potential issues (set needs_review=true if unsure).\n"
        "6. You may assign multiple labels if multiple distinct bugs exist.\n"
        "7. If evidence is insufficient or problem context is missing to decide logic bugs, use "
        "`UNKNOWN_OR_INSUFFICIENT_INFO` and set `insufficient_evidence: true`.\n"
        "8. NEVER invent fake evidence or line numbers. Every line in `suspected_lines` must exist in the numbered code.\n"
        "9. When compiler_diagnostics reports an undeclared identifier (for example "
        "'was not declared in this scope', 'use of undeclared identifier', or 'undeclared identifier'), "
        "classify it as `COMPILE_LINK_OR_TYPE_ERROR`; quote the identifier and diagnostic in evidence, "
        "and use the compiler-reported source line when it is present. Compiler diagnostics are direct evidence "
        "and must not be discarded just because the code did not execute.\n"
        "10. For other compiler errors, classify the specific syntax/compilation issue supported by the diagnostic; "
        "do not relabel a compile failure as a runtime or output error.\n"
        "10a. Normalize detailed taxonomy labels to the canonical primary verdict: SYNTAX_*/COMPILE_* -> compile_error; "
        "LOGIC_*, IO_INPUT_ERROR, IO_OUTPUT_ERROR, TYPE_*, DESIGN_* -> wrong_answer unless evidence proves a pure formatting mismatch; "
        "RUNTIME_*/MEMORY_* -> runtime_error, PERF_* -> time_limit_exceeded. "
        "Use presentation_error only for a whitespace/format-only output mismatch.\n"
        "11. Separately classify the submission's diagnostic label using ONLY one of these 4 allowed values: "
        "`wrong_answer`, `runtime_error`, `time_limit_exceeded`, `unknown`. "
        "Return it as `primary_label` with concrete `primary_label_evidence`. "
        "Use `unknown` and an empty evidence string whenever evidence is insufficient, ambiguous, or outside those 3 concrete verdicts. "
        "Never copy taxonomy `label_id` values or other verdicts (such as `accepted`, `compile_error`, `memory_limit_exceeded`, `presentation_error`, `output_limit_exceeded`) into `primary_label`.\n"
        "12. ONLY use exact `label_id` values from the Approved Error Taxonomy below.\n\n"
        f"{taxonomy_text}\n\n"
        "INPUT CONTEXT:\n"
        f"- submission_id: {submission_id}\n"
        f"- problem_id: {problem_id or 'unknown'}\n"
        f"- original_verdict: {original_verdict or 'unknown'}\n"
        f"- compiler_diagnostics: {diag_block}\n"
        f"- compiler_stderr: {compiler_diagnostics.strip()[:1500] or '(none)'}\n"
        f"- exit_code: {exit_code if exit_code is not None else '(not provided)'}\n"
        f"- actual_stdout: {stdout.strip()[:1500] or '(none)'}\n"
        f"- expected_stdout: {expected_stdout.strip()[:1500] or '(none)'}\n"
        f"- output_diff: {output_diff.strip()[:1500] or '(none)'}\n"
        f"- model_predictions: {predictions_block}\n"
        f"- consensus_status: {consensus_status or 'unknown'}\n"
        f"- consensus_label: {consensus_label or '(none)'}\n"
        f"- problem_description: {desc_block}\n\n"
        "NUMBERED SOURCE CODE:\n"
        f"```cpp\n{numbered}\n```\n\n"
        "OUTPUT JSON SCHEMA (return ONLY raw JSON, no markdown fences):\n"
        "{\n"
        f'  "submission_id": "{submission_id}",\n'
        f'  "problem_id": "{problem_id}",\n'
        '  "classification_status": "classified | uncertain | unknown | no_error",\n'
        '  "labels": [\n'
        "    {\n"
        '      "label_id": "EXACT_LABEL_ID_FROM_TAXONOMY",\n'
        '      "confidence": 0.0,\n'
        '      "severity": "low | medium | high | critical",\n'
        '      "evidence": "Direct quote or concrete observation from the code/diagnostic",\n'
        '      "suspected_lines": [1],\n'
        '      "explanation": "Why this causes the bug",\n'
        '      "suggested_fix": "Actionable fix"\n'
        "    }\n"
        "  ],\n"
        '  "primary_label": "one canonical ID above or null",\n'
        '  "primary_label_evidence": "Direct evidence for the primary verdict, or empty when uncertain",\n'
        '  "insufficient_evidence": false,\n'
        '  "needs_review": false\n'
        "}\n"
    )


def _extract_json_object(raw_text: str) -> dict[str, Any]:
    text = raw_text.strip()
    start = text.find("{")
    end = text.rfind("}")
    if start == -1 or end == -1 or end <= start:
        raise OwenAPIError("Owen response did not contain a complete JSON object")
    text = text[start : end + 1]
    try:
        parsed = json.loads(text)
    except json.JSONDecodeError:
        try:
            parsed = json.loads(_repair_json_syntax(text))
        except json.JSONDecodeError as exc:
            raise OwenAPIError("Owen returned malformed JSON") from exc
    if not isinstance(parsed, dict):
        raise OwenAPIError("Owen response JSON must be an object")
    return parsed


def _is_json_value_start(text: str, position: int) -> bool:
    if position >= len(text):
        return False
    char = text[position]
    if char in '"{[]}-0123456789':
        return True
    return any(
        text.startswith(token, position)
        and (position + len(token) == len(text) or text[position + len(token)] in " \t\r\n,}]")
        for token in ("true", "false", "null")
    )


def _repair_json_syntax(text: str) -> str:
    """Repair common formatting mistakes without changing valid JSON string content."""
    normalized: list[str] = []
    in_string = False
    escaped = False
    index = 0

    while index < len(text):
        char = text[index]
        if not in_string:
            if char == '"':
                in_string = True
            normalized.append(char)
            index += 1
            continue

        if char in "\r\n\t":
            if char == "\r" and index + 1 < len(text) and text[index + 1] == "\n":
                index += 1
            normalized.append("\\n" if char != "\t" else "\\t")
            index += 1
            escaped = False
            continue

        if escaped:
            normalized.append(char)
            escaped = False
            index += 1
            continue

        if char == "\\":
            if index + 1 < len(text) and text[index + 1] in '"\\/bfnrtu':
                normalized.append(char)
                escaped = True
            else:
                normalized.append("\\\\")
            index += 1
            continue

        if char == '"':
            lookahead = index + 1
            while lookahead < len(text) and text[lookahead].isspace():
                lookahead += 1
            next_char = text[lookahead] if lookahead < len(text) else ""
            closes_string = not next_char or next_char in "}]"
            if next_char == ":":
                closes_string = True
            if next_char == ",":
                value_start = lookahead + 1
                while value_start < len(text) and text[value_start].isspace():
                    value_start += 1
                closes_string = _is_json_value_start(text, value_start)
            elif next_char == '"':
                key_end = lookahead + 1
                while key_end < len(text) and text[key_end] != '"':
                    if text[key_end] == "\\":
                        key_end += 1
                    key_end += 1
                key_end += 1
                while key_end < len(text) and text[key_end].isspace():
                    key_end += 1
                closes_string = key_end < len(text) and text[key_end] == ":"

            if closes_string:
                in_string = False
            else:
                normalized.append("\\")
            normalized.append(char)
            index += 1
            continue

        normalized.append(char)
        index += 1

    text = "".join(normalized)

    # Insert commas omitted between object properties on separate lines.
    repaired: list[str] = []
    stack: list[str] = []
    in_string = False
    escaped = False
    index = 0
    while index < len(text):
        char = text[index]
        if in_string:
            repaired.append(char)
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == '"':
                in_string = False
            index += 1
            continue
        if char == '"':
            in_string = True
        elif char in "{[":
            stack.append(char)
        elif char in "}]":
            if stack:
                stack.pop()
        elif char in "\r\n" and stack and stack[-1] == "{":
            previous = next(
                (item for item in reversed(repaired) if not item.isspace()),
                "",
            )
            key_start = index + 1
            while key_start < len(text) and text[key_start].isspace():
                key_start += 1
            if (
                previous not in {"", "{", ",", ":"}
                and key_start < len(text)
                and text[key_start] == '"'
            ):
                key_end = key_start + 1
                while key_end < len(text) and text[key_end] != '"':
                    if text[key_end] == "\\":
                        key_end += 1
                    key_end += 1
                key_end += 1
                while key_end < len(text) and text[key_end].isspace():
                    key_end += 1
                if key_end < len(text) and text[key_end] == ":":
                    repaired.append(",")
        repaired.append(char)
        index += 1

    text = "".join(repaired)

    # Drop trailing commas before an object or array close, outside strings.
    repaired = []
    in_string = False
    escaped = False
    index = 0
    while index < len(text):
        char = text[index]
        if in_string:
            repaired.append(char)
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == '"':
                in_string = False
            index += 1
            continue
        if char == '"':
            in_string = True
        if char == ",":
            lookahead = index + 1
            while lookahead < len(text) and text[lookahead].isspace():
                lookahead += 1
            if lookahead < len(text) and text[lookahead] in "}]":
                index += 1
                continue
        repaired.append(char)
        index += 1
    return "".join(repaired)


def call_owen_for_json(
    prompt: str,
    *,
    caller: Any = None,
) -> tuple[dict[str, Any], str, str]:
    """Call Owen and make one syntax-repair attempt if its response is invalid JSON."""
    llm_caller = caller or call_owen_llm
    raw_text, model_name = llm_caller(prompt)
    try:
        return _extract_json_object(raw_text), model_name, raw_text
    except OwenAPIError:
        repair_prompt = (
            f"{prompt}\n\n"
            "JSON SYNTAX CORRECTION REQUIRED:\n"
            "Your previous response was not valid JSON. Return the same analysis as one valid JSON object, "
            "with no markdown fences, no raw line breaks inside strings, and all quotation marks escaped. "
            "Keep string values concise and do not add comments.\n"
            "Previous response to repair:\n"
            f"{raw_text[:12000]}"
        )
        raw_text, model_name = llm_caller(repair_prompt)
        try:
            return _extract_json_object(raw_text), model_name, raw_text
        except OwenAPIError as exc:
            logger.warning("event=owen_json_repair_failed model=%s", model_name)
            raise OwenAPIError("Owen returned invalid JSON after one repair attempt") from exc


def call_owen_llm(
    prompt: str,
    *,
    model: str | None = None,
    timeout: int = QWEN_TIMEOUT_SECONDS,
    max_retries: int = 1,
) -> tuple[str, str]:
    """Call Owen (local Ollama or OpenAI-compatible API) with bounded retry and concurrency limit."""
    last_err: Exception | None = None
    target_model = model or QWEN_MODEL

    for attempt in range(1, max_retries + 1):
        started = time.monotonic()
        try:
            if QWEN_ENABLED:
                payload = json.dumps({
                    "model": target_model,
                    "prompt": prompt,
                    "stream": False,
                    "think": False,
                    "format": "json",
                    "options": {"temperature": 0.1, "num_predict": QWEN_NUM_PREDICT},
                }).encode("utf-8")
                req = urllib.request.Request(
                    f"{QWEN_BASE_URL}/api/generate",
                    data=payload,
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with _OLLAMA_SEMAPHORE:
                    with urllib.request.urlopen(req, timeout=timeout) as resp:
                        http_status = getattr(resp, "status", 200)
                        data = json.loads(resp.read().decode("utf-8", errors="replace"))
                text = str(data.get("response", "")).strip()
                if not text:
                    raise OwenAPIError("Owen returned empty response")
                logger.info(
                    "event=ollama_call_ok model=%s attempt=%d http_status=%s duration_ms=%d",
                    target_model, attempt, http_status, round((time.monotonic() - started) * 1000),
                )
                return text, target_model

            if AI_API_KEY:
                payload = json.dumps({
                    "model": AI_MODEL,
                    "messages": [{"role": "user", "content": prompt}],
                    "temperature": 0.1,
                }).encode("utf-8")
                req = urllib.request.Request(
                    f"{AI_BASE_URL}/chat/completions",
                    data=payload,
                    headers={
                        "Content-Type": "application/json",
                        "Authorization": f"Bearer {AI_API_KEY}",
                    },
                    method="POST",
                )
                with urllib.request.urlopen(req, timeout=timeout) as resp:
                    http_status = getattr(resp, "status", 200)
                    data = json.loads(resp.read().decode("utf-8", errors="replace"))
                text = data["choices"][0]["message"]["content"]
                logger.info(
                    "event=openai_call_ok model=%s attempt=%d http_status=%s duration_ms=%d",
                    AI_MODEL, attempt, http_status, round((time.monotonic() - started) * 1000),
                )
                return str(text).strip(), AI_MODEL

            raise OwenAPIError("No Owen LLM provider is enabled")
        except urllib.error.HTTPError as exc:
            duration_ms = round((time.monotonic() - started) * 1000)
            logger.warning(
                "event=owen_http_error model=%s attempt=%d/%d http_status=%d duration_ms=%d err=%s",
                target_model, attempt, max_retries, exc.code, duration_ms, exc.reason,
            )
            if 400 <= exc.code < 500 and exc.code != 429:
                raise OwenAPIError(f"Owen HTTP {exc.code}: {exc.reason}") from exc
            last_err = exc
        except (urllib.error.URLError, TimeoutError, OwenAPIError, KeyError, json.JSONDecodeError) as exc:
            last_err = exc
            logger.warning(
                "event=owen_call_retry model=%s attempt=%d/%d duration_ms=%d err=%s",
                target_model, attempt, max_retries, round((time.monotonic() - started) * 1000), exc,
            )
        if attempt < max_retries:
            time.sleep(min(2.0 ** (attempt - 1), 4.0))

    raise OwenAPIError(f"Owen failed after {max_retries} attempts: {last_err}")


def validate_owen_output(
    raw_json_or_text: str | dict[str, Any],
    *,
    submission_id: str,
    problem_id: str,
    source_code: str,
    original_verdict: str = "",
    stdout: str = "",
    expected_stdout: str = "",
    output_diff: str = "",
    db_path: Path | None = None,
) -> tuple[OwenAnnotationOutput, list[str]]:
    """
    Validate Owen output against Pydantic schema AND approved taxonomy.
    Returns (validated_output, validation_warnings).
    """
    parsed = (
        _extract_json_object(raw_json_or_text)
        if isinstance(raw_json_or_text, str)
        else dict(raw_json_or_text)
    )
    parsed["submission_id"] = submission_id
    if problem_id and not parsed.get("problem_id"):
        parsed["problem_id"] = problem_id
    if parsed.get("problem_id") is None:
        parsed["problem_id"] = ""
    if parsed.get("primary_label_evidence") is None:
        parsed["primary_label_evidence"] = ""
    if parsed.get("classification_status") not in {"classified", "uncertain", "unknown", "no_error"}:
        parsed["classification_status"] = "uncertain"

    raw_labels_list = parsed.get("labels")
    if not isinstance(raw_labels_list, list):
        raw_labels_list = []
    sanitized_labels: list[dict[str, Any]] = []
    for raw_item in raw_labels_list:
        if not isinstance(raw_item, dict):
            continue
        item_copy = dict(raw_item)
        lbl = str(item_copy.get("label_id") or "").strip()
        if not lbl:
            continue
        item_copy["label_id"] = lbl
        try:
            conf = float(item_copy.get("confidence", 0.5))
        except (TypeError, ValueError):
            conf = 0.5
        item_copy["confidence"] = max(0.0, min(1.0, conf))
        sev = str(item_copy.get("severity") or "medium").strip().lower()
        item_copy["severity"] = sev if sev in {"low", "medium", "high", "critical"} else "medium"
        ev = str(item_copy.get("evidence") or "").strip()
        item_copy["evidence"] = ev if len(ev) >= 3 else (ev or "See diagnostic").ljust(3)
        exp = str(item_copy.get("explanation") or "").strip()
        item_copy["explanation"] = exp if len(exp) >= 3 else (exp or "No explanation provided").ljust(3)
        lines_raw = item_copy.get("suspected_lines")
        clean_lines: list[int] = []
        if isinstance(lines_raw, list):
            for ln in lines_raw:
                try:
                    clean_lines.append(int(ln))
                except (TypeError, ValueError):
                    continue
        item_copy["suspected_lines"] = clean_lines
        item_copy["suggested_fix"] = str(item_copy.get("suggested_fix") or "")
        sanitized_labels.append(item_copy)
    parsed["labels"] = sanitized_labels

    try:
        output = OwenAnnotationOutput.model_validate(parsed)
    except ValidationError as exc:
        raise OwenAPIError(f"Owen JSON failed schema validation: {exc}") from exc

    valid_ids = get_valid_label_ids(active_only=True, db_path=db_path)
    total_lines = max(1, len(source_code.splitlines()))
    warnings: list[str] = []
    primary_label = normalize_primary_label(
        output.primary_label or "",
        original_verdict=original_verdict,
        stdout=stdout,
        expected_stdout=expected_stdout,
        output_diff=output_diff,
    )
    primary_label_evidence = output.primary_label_evidence.strip()
    if output.primary_label and not primary_label:
        warnings.append(f"Rejected unknown primary_label '{output.primary_label}'")
        primary_label = "unknown"
        primary_label_evidence = ""
    elif primary_label and primary_label not in OWEN_ALLOWED_LABELS:
        warnings.append(f"Restricted Owen primary_label '{primary_label}' to 'unknown' (only 4 allowed labels)")
        primary_label = "unknown"
        primary_label_evidence = ""
    elif primary_label in {"wrong_answer", "runtime_error", "time_limit_exceeded"} and not primary_label_evidence:
        warnings.append("Rejected primary_label without concrete evidence; defaulting to 'unknown'")
        primary_label = "unknown"
    elif not primary_label:
        primary_label = "unknown"
        primary_label_evidence = ""
    output = output.model_copy(update={
        "primary_label": primary_label,
        "primary_label_evidence": primary_label_evidence,
    })
    filtered_labels: list[OwenLabelItem] = []

    for item in output.labels:
        normalized_label_id = normalize_taxonomy_label_id(item.label_id)
        if normalized_label_id not in valid_ids:
            warnings.append(f"Rejected unknown label_id '{item.label_id}' outside approved taxonomy")
            continue
        valid_lines = [ln for ln in item.suspected_lines if 1 <= ln <= total_lines]
        if len(valid_lines) != len(item.suspected_lines):
            warnings.append(
                f"Clamped out-of-range suspected_lines for {item.label_id} (code has {total_lines} lines)"
            )
        filtered_labels.append(item.model_copy(update={
            "label_id": normalized_label_id,
            "suspected_lines": valid_lines,
        }))

    if not filtered_labels:
        warnings.append("No valid taxonomy labels remained; marking as unknown/needs_review")
        output = output.model_copy(
            update={
                "classification_status": "unknown",
                "insufficient_evidence": True,
                "needs_review": True,
                "labels": [
                    OwenLabelItem(
                        label_id="UNKNOWN_OR_INSUFFICIENT_INFO",
                        confidence=0.3,
                        severity="low",
                        evidence="No valid taxonomy label could be verified from Owen output.",
                        suspected_lines=[],
                        explanation="Insufficient or unvalidated classification evidence.",
                        suggested_fix="Manual review required.",
                    )
                ],
            }
        )
    else:
        output = output.model_copy(update={"labels": filtered_labels})
        if warnings:
            output = output.model_copy(update={"needs_review": True})

    return output, warnings


def normalize_taxonomy_label_id(label_id: str) -> str:
    """Map detailed compiler labels onto the approved taxonomy's compile labels."""
    normalized = (label_id or "").strip().upper().replace("-", "_").replace(" ", "_")
    if normalized.startswith("SYNTAX_"):
        return "SYNTAX_ERROR"
    if normalized in {"COMPILE_ERROR", "COMPILATION_ERROR"}:
        return "COMPILE_LINK_OR_TYPE_ERROR"
    return normalized


def normalize_primary_label(
    label: str,
    *,
    original_verdict: str = "",
    stdout: str = "",
    expected_stdout: str = "",
    output_diff: str = "",
) -> str:
    """Map canonical and approved taxonomy labels to the current verdict labels."""
    normalized = (label or "").strip().lower().replace("-", "_").replace(" ", "_")
    verdict = (original_verdict or "").strip().lower().replace("-", "_").replace(" ", "_")
    if normalized in PRIMARY_LABELS:
        if normalized == "accepted" and verdict not in {"accepted", "passed"}:
            return ""
        return normalized

    if normalized in {"compile", "compile_error", "compilation_error"}:
        return "compile_error"
    if normalized.startswith(("syntax_", "compile_")):
        return "compile_error"
    if normalized == "memory_limit_exceeded":
        return "memory_limit_exceeded"
    if normalized == "output_limit_exceeded":
        return "output_limit_exceeded"
    if normalized == "presentation_error":
        return "presentation_error"
    if normalized == "time_limit_exceeded":
        return "time_limit_exceeded"
    if normalized in {"accepted", "quality_no_error"}:
        return "accepted" if verdict in {"accepted", "passed"} else ""
    if normalized == "unknown_or_insufficient_info" or normalized.startswith("unknown_"):
        return ""
    if normalized == "io_output_error" and stdout != expected_stdout and stdout and expected_stdout:
        if "".join(stdout.split()) == "".join(expected_stdout.split()):
            return "presentation_error"
    if normalized.startswith(("logic_", "type_", "design_")) or normalized in {
        "wrong_answer", "io_input_error", "io_output_error",
    }:
        return "wrong_answer"
    if normalized.startswith(("runtime_", "memory_")):
        return "runtime_error"
    if normalized.startswith("perf_"):
        return "time_limit_exceeded"
    if output_diff and "whitespace" in output_diff.lower() and verdict in {"wrong_answer", "wa"}:
        return "presentation_error"
    return ""


def annotate_submission(
    *,
    submission_id: str,
    source_code: str,
    problem_id: str = "",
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
    save_to_db: bool = True,
    output_language: str = "vi",
) -> dict[str, Any]:
    """Analyze a single submission with Owen, validate against taxonomy, and persist."""
    ensure_schema(db_path)
    prompt = build_owen_annotation_prompt(
        submission_id=submission_id,
        source_code=source_code,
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
        db_path=db_path,
        output_language=output_language,
    )
    parsed, model_name, raw_text = call_owen_for_json(prompt, caller=llm_caller)
    validated, warnings = validate_owen_output(
        parsed,
        submission_id=submission_id,
        problem_id=problem_id,
        source_code=source_code,
        original_verdict=original_verdict,
        stdout=stdout,
        expected_stdout=expected_stdout,
        output_diff=output_diff,
        db_path=db_path,
    )

    from app.services.label_verifier import auto_verify_annotation

    verification = auto_verify_annotation(
        validated=validated,
        source_code=source_code,
        warnings=warnings,
    )

    has_blocking_issue = any(
        "Contradictory" in issue or "out of bounds" in issue
        for issue in verification["issues"]
    )
    can_override_primary = (
        validated.classification_status == "classified"
        and not validated.insufficient_evidence
        and not validated.needs_review
        and not has_blocking_issue
        and bool(validated.primary_label)
    )
    record = {
        "submission_id": submission_id,
        "problem_id": problem_id,
        "original_verdict": original_verdict,
        "classification_status": validated.classification_status,
        "labels": [lbl.model_dump() for lbl in validated.labels],
        "primary_label": validated.primary_label if can_override_primary else None,
        "primary_label_evidence": validated.primary_label_evidence,
        "insufficient_evidence": validated.insufficient_evidence,
        "needs_review": validated.needs_review or verification["needs_review"],
        "verification_status": verification["status"],
        "validation_warnings": warnings + verification["issues"],
        "model_name": model_name,
        "taxonomy_version": TAXONOMY_VERSION,
    }

    if save_to_db:
        labels_json = json.dumps(record["labels"], ensure_ascii=False)
        verified_json = (
            labels_json if verification["status"] == "VERIFIED" else "[]"
        )
        with db_session(db_path) as conn:
            conn.execute(
                """
                INSERT INTO owen_annotations (
                    submission_id, problem_id, original_verdict, source_code,
                    compiler_diagnostics, classification_status, raw_owen_json,
                    labels_json, insufficient_evidence, needs_review,
                    verification_status, verified_labels_json,
                    review_notes, taxonomy_version, model_name, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, CURRENT_TIMESTAMP)
                ON CONFLICT(submission_id) DO UPDATE SET
                    problem_id = excluded.problem_id,
                    original_verdict = excluded.original_verdict,
                    source_code = excluded.source_code,
                    compiler_diagnostics = excluded.compiler_diagnostics,
                    classification_status = excluded.classification_status,
                    raw_owen_json = excluded.raw_owen_json,
                    labels_json = excluded.labels_json,
                    insufficient_evidence = excluded.insufficient_evidence,
                    needs_review = excluded.needs_review,
                    verification_status = excluded.verification_status,
                    verified_labels_json = excluded.verified_labels_json,
                    review_notes = excluded.review_notes,
                    taxonomy_version = excluded.taxonomy_version,
                    model_name = excluded.model_name,
                    updated_at = CURRENT_TIMESTAMP
                """,
                (
                    submission_id,
                    problem_id,
                    original_verdict,
                    source_code,
                    compiler_diagnostics,
                    validated.classification_status,
                    raw_text,
                    labels_json,
                    1 if record["insufficient_evidence"] else 0,
                    1 if record["needs_review"] else 0,
                    verification["status"],
                    verified_json,
                    "; ".join(record["validation_warnings"]),
                    TAXONOMY_VERSION,
                    model_name,
                ),
            )
    return record


def inspect_dataset_records(records: list[dict[str, Any]]) -> dict[str, Any]:
    """Pre-annotation dataset quality & verdict distribution inspection."""
    verdict_counts: dict[str, int] = {}
    empty_code = 0
    seen_hashes: set[str] = set()
    duplicates = 0
    malformed = 0

    for rec in records:
        code = str(rec.get("source_code") or rec.get("code") or "")
        sub_id = str(rec.get("submission_id") or "").strip()
        verdict = str(rec.get("verdict") or rec.get("status") or "Unknown").strip()
        verdict_counts[verdict] = verdict_counts.get(verdict, 0) + 1
        if not sub_id or not code.strip():
            empty_code += 1
            if not sub_id:
                malformed += 1
            continue
        h = hashlib.sha256(code.encode("utf-8", errors="replace")).hexdigest()
        if h in seen_hashes:
            duplicates += 1
        seen_hashes.add(h)

    return {
        "total_records": len(records),
        "empty_or_missing_code": empty_code,
        "duplicate_code_count": duplicates,
        "malformed_records": malformed,
        "verdict_distribution": verdict_counts,
    }


def load_sample_codenet_records(
    csv_path: Path,
    *,
    limit: int = 20,
) -> list[dict[str, Any]]:
    """Read representative records from a CodeNet verdicts CSV without modifying it."""
    if not csv_path.is_file():
        return []
    records: list[dict[str, Any]] = []
    with csv_path.open("r", encoding="utf-8", errors="replace", newline="") as f:
        reader = csv.DictReader(f)
        for idx, row in enumerate(reader, start=1):
            code = str(row.get("code") or row.get("source_code") or "")
            if not code.strip():
                continue
            sub_id = str(row.get("submission_id") or "").strip() or f"CODENET_{idx:05d}"
            records.append({
                "submission_id": sub_id,
                "problem_id": str(row.get("problem_id") or "").strip(),
                "verdict": str(row.get("status") or row.get("verdict") or row.get("label") or "").strip(),
                "source_code": code,
                "compiler_diagnostics": str(row.get("compiler_message") or row.get("diagnostic") or ""),
            })
            if len(records) >= limit:
                break
    return records


def run_batch_annotation(
    records: list[dict[str, Any]],
    *,
    output_dir: Path | None = None,
    batch_size: int = 5,
    resume: bool = True,
    llm_caller: Any = None,
    db_path: Path | None = None,
) -> dict[str, Any]:
    """
    Run batch Owen annotation with resume, per-batch persistence, and separate
    output files (raw_dataset.jsonl, owen_annotations.jsonl).
    """
    ensure_schema(db_path)
    out_dir = output_dir or OWEN_PIPELINE_DIR
    out_dir.mkdir(parents=True, exist_ok=True)

    raw_file = out_dir / "raw_dataset.jsonl"
    ann_file = out_dir / "owen_annotations.jsonl"

    with raw_file.open("w", encoding="utf-8") as rf:
        for rec in records:
            rf.write(json.dumps(rec, ensure_ascii=False) + "\n")

    done_ids: set[str] = set()
    if resume and ann_file.is_file():
        for line in ann_file.read_text(encoding="utf-8", errors="replace").splitlines():
            if not line.strip():
                continue
            try:
                done_ids.add(str(json.loads(line)["submission_id"]))
            except Exception:
                continue

    processed = 0
    skipped = 0
    failed = 0
    results: list[dict[str, Any]] = []

    pending = [r for r in records if str(r.get("submission_id", "")).strip() not in done_ids]
    skipped = len(records) - len(pending)

    for start in range(0, len(pending), batch_size):
        batch = pending[start : start + batch_size]
        batch_outputs: list[dict[str, Any]] = []
        for rec in batch:
            sub_id = str(rec.get("submission_id", "")).strip()
            code = str(rec.get("source_code") or rec.get("code") or "")
            if not sub_id or not code.strip():
                failed += 1
                continue
            try:
                res = annotate_submission(
                    submission_id=sub_id,
                    source_code=code,
                    problem_id=str(rec.get("problem_id") or ""),
                    original_verdict=str(rec.get("verdict") or ""),
                    compiler_diagnostics=str(rec.get("compiler_diagnostics") or ""),
                    llm_caller=llm_caller,
                    db_path=db_path,
                    save_to_db=True,
                )
                batch_outputs.append(res)
                results.append(res)
                processed += 1
            except Exception as exc:
                logger.error("Failed annotating %s: %s", sub_id, exc)
                failed += 1

        if batch_outputs:
            with ann_file.open("a", encoding="utf-8") as af:
                for item in batch_outputs:
                    af.write(json.dumps(item, ensure_ascii=False) + "\n")

    return {
        "total_input": len(records),
        "skipped_already_annotated": skipped,
        "processed": processed,
        "failed": failed,
        "raw_dataset_path": str(raw_file),
        "owen_annotations_path": str(ann_file),
        "results": results,
    }
