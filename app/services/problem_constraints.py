from __future__ import annotations

import csv
import html as html_stdlib
import re
from pathlib import Path
from typing import Any

from app.services.code_preprocessing import (
    preprocess_cpp_preserving_semantics,
    summarize_problem_context,
)

VALID_INPUT_MODES = (
    "code_only",
    "code_constraints",
    "code_constraints_compiler",
    "code_summary",
)

_PROBLEM_ID_RE = re.compile(r"^p\d{5}$")
_LANG_EN_RE = re.compile(r'<span[^>]*class=["\'][^"\']*\blang-en\b[^"\']*["\'][^>]*>([\s\S]*?)</span>', re.IGNORECASE)
_SECTION_RE = re.compile(
    r"<h([1-6])\b[^>]*>([\s\S]*?)</h\1>",
    re.IGNORECASE,
)

# Inequality / range expression patterns (after math normalization)
_BOUND_LINE_RE = re.compile(
    r"(?:"
    r"[\dA-Za-z_(){}\[\],+\-*/^ ]+\s*(?:<=|>=|<|>|=)\s*[\dA-Za-z_(){}\[\],+\-*/^ ]+"
    r"|\b(?:Time|Memory)\s+Limit\b[^.\n]*"
    r"|\bmodulo\s+\d[\d^+\s]*"
    r"|\bAll\s+(?:values|numbers|inputs)\b[^.\n]*"
    r")",
    re.IGNORECASE,
)
_LARGE_INT_RE = re.compile(r"10\s*\^\s*\{?\s*(1[0-8]|9)\s*\}?|2\s*\^\s*\{?\s*(3[1-9]|[4-6]\d)\s*\}?")


DEFAULT_TIME_LIMIT_MS = 2000
DEFAULT_MEMORY_LIMIT_KB = 262144
_META_CACHE_BY_DIR: dict[str, dict[str, dict[str, Any]]] = {}


def load_problem_metadata_map(metadata_dir: Path) -> dict[str, dict[str, Any]]:
    """Load time_limit (ms) and memory_limit (KB) from Project_CodeNet/metadata/problem_list.csv."""
    problem_list = metadata_dir / "problem_list.csv"
    if not problem_list.is_file():
        return {}
    mapping: dict[str, dict[str, Any]] = {}
    with problem_list.open("r", encoding="utf-8-sig", errors="replace", newline="") as f:
        for row in csv.DictReader(f):
            pid = (row.get("id") or "").strip()
            if not _PROBLEM_ID_RE.match(pid):
                continue
            tl_raw = (row.get("time_limit") or "").strip()
            ml_raw = (row.get("memory_limit") or "").strip()
            tl_val = int(tl_raw) if tl_raw.isdigit() and int(tl_raw) > 0 else None
            ml_val = int(ml_raw) if ml_raw.isdigit() and int(ml_raw) > 0 else None
            mapping[pid] = {
                "name": (row.get("name") or "").strip(),
                "dataset": (row.get("dataset") or "").strip(),
                "time_limit_ms": tl_val,
                "memory_limit_kb": ml_val,
            }
    return mapping


def get_cached_problem_metadata_map(metadata_dir: Path) -> dict[str, dict[str, Any]]:
    """Return cached metadata map for metadata_dir without re-reading CSV per request."""
    key = str(metadata_dir.resolve())
    cached = _META_CACHE_BY_DIR.get(key)
    if cached is None:
        cached = load_problem_metadata_map(metadata_dir)
        _META_CACHE_BY_DIR[key] = cached
    return cached


def clear_problem_metadata_cache() -> None:
    """Clear cached metadata maps (useful for tests or explicit reloads)."""
    _META_CACHE_BY_DIR.clear()


def format_time_limit_ms(time_limit_ms: int) -> str:
    if time_limit_ms % 1000 == 0:
        return f"{time_limit_ms // 1000}s"
    return f"{time_limit_ms / 1000:g}s"


def format_memory_limit_kb(memory_limit_kb: int) -> str:
    if memory_limit_kb % 1024 == 0:
        return f"{memory_limit_kb // 1024}MB"
    return f"{memory_limit_kb}KB"


def resolve_problem_limits(
    problem_id: str | None,
    *,
    metadata_dir: Path | None = None,
    override_time_limit_ms: int | None = None,
    override_memory_limit_kb: int | None = None,
) -> dict[str, Any]:
    """Resolve safe positive time_limit_ms (ms) and memory_limit_kb (KB) for problem_id."""
    pid = (problem_id or "").strip()
    meta: dict[str, Any] = {}
    if metadata_dir is not None and _PROBLEM_ID_RE.match(pid):
        meta = get_cached_problem_metadata_map(metadata_dir).get(pid, {})

    missing: list[str] = []
    if override_time_limit_ms is not None and override_time_limit_ms > 0:
        tl_ms = int(override_time_limit_ms)
        tl_from_meta = True
    elif isinstance(meta.get("time_limit_ms"), int) and meta["time_limit_ms"] > 0:
        tl_ms = int(meta["time_limit_ms"])
        tl_from_meta = True
    else:
        tl_ms = DEFAULT_TIME_LIMIT_MS
        tl_from_meta = False
        missing.append("time_limit")

    if override_memory_limit_kb is not None and override_memory_limit_kb > 0:
        ml_kb = int(override_memory_limit_kb)
        ml_from_meta = True
    elif isinstance(meta.get("memory_limit_kb"), int) and meta["memory_limit_kb"] > 0:
        ml_kb = int(meta["memory_limit_kb"])
        ml_from_meta = True
    else:
        ml_kb = DEFAULT_MEMORY_LIMIT_KB
        ml_from_meta = False
        missing.append("memory_limit")

    if tl_from_meta and ml_from_meta:
        source = "metadata"
    elif tl_from_meta or ml_from_meta:
        source = "partial_fallback"
    else:
        source = "fallback"

    return {
        "problem_id": pid,
        "time_limit_ms": tl_ms,
        "memory_limit_kb": ml_kb,
        "time_limit_unit": "ms",
        "memory_limit_unit": "KB",
        "time_limit_display": format_time_limit_ms(tl_ms),
        "memory_limit_display": format_memory_limit_kb(ml_kb),
        "source": source,
        "missing_fields": missing,
    }


def resolve_problem_context(
    problem_id: str | None,
    *,
    descriptions_dir: Path,
    metadata_map: dict[str, dict[str, Any]] | None = None,
) -> tuple[str, int | None, int | None]:
    """
    Safely look up problem HTML description and limits for a valid problem_id.
    Never substitutes another problem's context when invalid or missing.
    """
    pid = (problem_id or "").strip()
    if not _PROBLEM_ID_RE.match(pid):
        return "", None, None
    desc_path = descriptions_dir / f"{pid}.html"
    html_text = desc_path.read_text(encoding="utf-8", errors="replace") if desc_path.is_file() else ""
    meta = (metadata_map or {}).get(pid, {})
    return html_text, meta.get("time_limit_ms"), meta.get("memory_limit_kb")


def _normalize_math_and_html(raw_html: str) -> str:
    text = raw_html or ""
    if not text:
        return ""
    en_match = _LANG_EN_RE.search(text)
    if en_match:
        text = en_match.group(1)

    text = re.sub(r"<(script|style)[^>]*>[\s\S]*?</\1>", " ", text, flags=re.IGNORECASE)
    text = re.sub(r"<sup[^>]*>\s*([^<]+?)\s*</sup>", r"^\1", text, flags=re.IGNORECASE)
    text = re.sub(r"<sub[^>]*>\s*([^<]+?)\s*</sub>", r"_\1", text, flags=re.IGNORECASE)
    text = re.sub(r"</?(?:li|p|br|tr|div|section)\b[^>]*>", "\n", text, flags=re.IGNORECASE)
    text = re.sub(r"<[^>]+>", " ", text)
    text = html_stdlib.unescape(text)

    # Normalize common LaTeX math expressions
    replacements = (
        (r"\\leq\b|\\le\b", "<="),
        (r"\\geq\b|\\ge\b", ">="),
        (r"\\neq\b|\\ne\b", "!="),
        (r"\\times\b", "*"),
        (r"\\cdot\b", "*"),
        (r"\\dots\b|\\cdots\b|\\ldots\b", "..."),
        (r"\$", ""),
    )
    for pattern, repl in replacements:
        text = re.sub(pattern, repl, text)
    text = re.sub(r"\^\{([^{}]+)\}", r"^\1", text)
    text = re.sub(r"_\{([^{}]+)\}", r"_\1", text)
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{2,}", "\n", text)
    return text.strip()


def _extract_sections(raw_html: str) -> dict[str, str]:
    en_match = _LANG_EN_RE.search(raw_html or "")
    src = en_match.group(1) if en_match else (raw_html or "")
    matches = list(_SECTION_RE.finditer(src))
    if not matches:
        return {"body": _normalize_math_and_html(src)}
    sections: dict[str, str] = {}
    for idx, m in enumerate(matches):
        title = re.sub(r"<[^>]+>", "", html_stdlib.unescape(m.group(2))).strip().lower()
        start = m.end()
        end = matches[idx + 1].start() if idx + 1 < len(matches) else len(src)
        body = _normalize_math_and_html(src[start:end])
        if body:
            sections[title] = body
    return sections


def extract_problem_constraints(
    problem_html: str = "",
    *,
    time_limit_ms: int | float | None = None,
    memory_limit_kb: int | float | None = None,
) -> dict[str, Any]:
    """
    Extract structured, validated problem constraints (limits, variable bounds,
    integer range hints, and concise I/O rules) without inventing missing data.
    """
    parts: list[str] = []
    limits: list[str] = []
    if time_limit_ms is not None and time_limit_ms > 0:
        limits.append(f"Time Limit: {time_limit_ms / 1000:.2g}s ({int(time_limit_ms)}ms)")
    if memory_limit_kb is not None and memory_limit_kb > 0:
        limits.append(f"Memory Limit: {int(memory_limit_kb // 1024)}MB ({int(memory_limit_kb)}KB)")

    sections = _extract_sections(problem_html) if problem_html else {}
    constraint_text = ""
    for key, val in sections.items():
        if "constraint" in key or "制約" in key:
            constraint_text = val
            break

    bounds: list[str] = []
    seen_bounds: set[str] = set()
    search_pool = constraint_text or sections.get("body", "")
    for line in search_pool.splitlines():
        line_clean = line.strip("•-* \t")
        if not line_clean or len(line_clean) > 160:
            continue
        if _BOUND_LINE_RE.search(line_clean) and any(ch.isdigit() for ch in line_clean):
            if line_clean not in seen_bounds:
                seen_bounds.add(line_clean)
                bounds.append(line_clean)
                if len(bounds) >= 10:
                    break

    # Extract concise non-sample I/O rules
    io_notes: list[str] = []
    for sec_key in ("input", "output"):
        for key, val in sections.items():
            if key == sec_key or key.startswith(f"{sec_key} "):
                first_line = next((ln.strip() for ln in val.splitlines() if ln.strip()), "")
                if first_line and len(first_line) <= 140:
                    io_notes.append(f"{sec_key.title()}: {first_line}")
                break

    # Detect 64-bit integer range hint from bounds
    int_hint = ""
    joined_bounds = " ".join(bounds)
    if _LARGE_INT_RE.search(joined_bounds):
        int_hint = "Range exceeds 32-bit int (64-bit long long may be required)"

    if limits:
        parts.append(" | ".join(limits))
    if bounds:
        parts.append("Bounds: " + "; ".join(bounds))
    if int_hint:
        parts.append(int_hint)
    if io_notes and (bounds or limits):
        parts.append(" | ".join(io_notes))

    formatted = "\n".join(parts).strip()
    return {
        "formatted": formatted,
        "has_constraints": bool(formatted),
        "limits": limits,
        "bounds": bounds,
        "integer_range_hint": int_hint,
        "io_notes": io_notes,
    }


def _truncate_code_head_tail(
    code: str,
    tokenizer: Any,
    code_budget: int,
) -> tuple[str, int, bool]:
    """
    Truncate long C++ code preserving both top declarations/macros and bottom main()/loops,
    snapping to line boundaries when possible.
    """
    tokens = tokenizer.encode(code, add_special_tokens=False)
    if len(tokens) <= code_budget:
        return code, len(tokens), False

    if code_budget < 24:
        sliced = tokenizer.decode(tokens[: max(1, code_budget)], skip_special_tokens=True)
        return sliced, min(len(tokens), max(1, code_budget)), True

    marker = "\n/* ... truncated ... */\n"
    marker_tokens = len(tokenizer.encode(marker, add_special_tokens=False))
    usable = max(8, code_budget - marker_tokens)
    head_budget = int(usable * 0.55)
    tail_budget = usable - head_budget

    lines = code.splitlines(keepends=True)
    head_lines: list[str] = []
    head_toks = 0
    for ln in lines:
        ln_toks = len(tokenizer.encode(ln, add_special_tokens=False))
        if head_toks + ln_toks > head_budget:
            break
        head_lines.append(ln)
        head_toks += ln_toks

    tail_lines: list[str] = []
    tail_toks = 0
    for ln in reversed(lines[len(head_lines):]):
        ln_toks = len(tokenizer.encode(ln, add_special_tokens=False))
        if tail_toks + ln_toks > tail_budget:
            break
        tail_lines.append(ln)
        tail_toks += ln_toks
    tail_lines.reverse()

    if head_lines and tail_lines:
        combined = "".join(head_lines).rstrip() + marker + "".join(tail_lines).lstrip()
        comb_toks = tokenizer.encode(combined, add_special_tokens=False)
        if len(comb_toks) <= code_budget:
            return combined, len(comb_toks), True

    # Token-level head+tail fallback for single-line / minified code
    head_text = tokenizer.decode(tokens[:head_budget], skip_special_tokens=True)
    tail_text = tokenizer.decode(tokens[-tail_budget:], skip_special_tokens=True)
    combined = head_text + marker + tail_text
    comb_toks = tokenizer.encode(combined, add_special_tokens=False)
    return combined, len(comb_toks), True


def format_codebert_input(
    code: str,
    *,
    input_mode: str = "code_constraints",
    problem_description: str = "",
    time_limit_ms: int | float | None = None,
    memory_limit_kb: int | float | None = None,
    compiler_message: str = "",
    tokenizer: Any | None = None,
    max_length: int = 512,
) -> tuple[str, dict[str, Any]]:
    """
    Build unified, leakage-free CodeBERT input with controlled token allocation.
    Supports: code_only, code_constraints, code_constraints_compiler, code_summary.
    """
    if input_mode not in VALID_INPUT_MODES:
        raise ValueError(f"input_mode must be one of {VALID_INPUT_MODES}, got '{input_mode}'")

    processed_code, prep_meta = preprocess_cpp_preserving_semantics(code)
    if not processed_code:
        processed_code = (code or "").strip()

    constraints_text = ""
    summary_text = ""
    compiler_text = ""

    if input_mode in {"code_constraints", "code_constraints_compiler"}:
        extracted = extract_problem_constraints(
            problem_description,
            time_limit_ms=time_limit_ms,
            memory_limit_kb=memory_limit_kb,
        )
        constraints_text = extracted["formatted"]
    elif input_mode == "code_summary":
        desc, _, _ = summarize_problem_context(problem_description, "", "", max_desc_chars=360)
        summary_text = desc

    if input_mode == "code_constraints_compiler" and compiler_message and compiler_message.strip():
        compiler_text = compiler_message.strip()

    if tokenizer is None:
        parts: list[str] = []
        if constraints_text:
            parts.extend(("<PROBLEM_CONSTRAINTS>", constraints_text, "</PROBLEM_CONSTRAINTS>"))
        if summary_text:
            parts.extend(("<PROBLEM_SUMMARY>", summary_text, "</PROBLEM_SUMMARY>"))
        if compiler_text:
            parts.extend(("<COMPILER_DIAGNOSTICS>", compiler_text, "</COMPILER_DIAGNOSTICS>"))
        parts.extend(("<CODE>", processed_code, "</CODE>"))
        text = "\n".join(parts)
        return text, {
            "input_mode": input_mode,
            "preprocessing": prep_meta,
            "has_constraints": bool(constraints_text),
            "has_compiler_diagnostics": bool(compiler_text),
            "token_usage": None,
        }

    special_tokens = int(tokenizer.num_special_tokens_to_add(pair=False))
    total_budget = max(32, int(max_length) - special_tokens)

    def _tok_len(s: str) -> int:
        return len(tokenizer.encode(s, add_special_tokens=False))

    def _fit_block(tag: str, content: str, max_cap: int) -> tuple[str, int]:
        if not content:
            return "", 0
        wrapped = f"<{tag}>\n{content}\n</{tag}>"
        t_len = _tok_len(wrapped)
        if t_len <= max_cap:
            return wrapped, t_len
        overhead = _tok_len(f"<{tag}>\n\n</{tag}>")
        content_budget = max(8, max_cap - overhead)
        toks = tokenizer.encode(content, add_special_tokens=False)[:content_budget]
        trimmed = f"<{tag}>\n{tokenizer.decode(toks, skip_special_tokens=True)}\n</{tag}>"
        return trimmed, _tok_len(trimmed)

    c_block, c_toks = _fit_block("PROBLEM_CONSTRAINTS", constraints_text, int(total_budget * 0.25))
    s_block, s_toks = _fit_block("PROBLEM_SUMMARY", summary_text, int(total_budget * 0.25))
    d_block, d_toks = _fit_block("COMPILER_DIAGNOSTICS", compiler_text, int(total_budget * 0.15))

    code_tags_overhead = _tok_len("<CODE>\n\n</CODE>") + 4
    code_budget = max(32, total_budget - c_toks - s_toks - d_toks - code_tags_overhead)
    fitted_code, code_toks, truncated = _truncate_code_head_tail(
        processed_code, tokenizer, code_budget
    )
    code_block = f"<CODE>\n{fitted_code}\n</CODE>"

    blocks = [b for b in (c_block, s_block, d_block, code_block) if b]
    final_text = "\n".join(blocks)
    actual_total = _tok_len(final_text) + special_tokens

    return final_text, {
        "input_mode": input_mode,
        "preprocessing": prep_meta,
        "has_constraints": bool(c_block),
        "has_compiler_diagnostics": bool(d_block),
        "token_usage": {
            "total_tokens": actual_total,
            "max_length": max_length,
            "constraints_tokens": c_toks,
            "summary_tokens": s_toks,
            "compiler_tokens": d_toks,
            "code_tokens": code_toks,
            "code_truncated": truncated,
        },
    }
