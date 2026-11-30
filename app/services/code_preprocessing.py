"""Shared C++ code cleaning, boilerplate stripping, problem context, and static feature extraction."""
from __future__ import annotations

import html as html_stdlib
import math
import re

CPP_TOKEN_PATTERN = (
    r"[A-Za-z_]\w*|\d+|==|!=|<=|>=|&&|\|\||<<|>>|->|::|"
    r"[+\-*/%<>=!&|^~;{}()\[\],.]"
)

STATIC_FEATURE_NAMES: tuple[str, ...] = (
    "lines_of_code",
    "char_count",
    "header_count",
    "macro_count",
    "cyclomatic_complexity",
    "loop_count",
    "max_loop_nesting_depth",
    "max_brace_depth",
    "max_alloc_size_log1p",
    "total_alloc_size_log1p",
    "alloc_count",
    "recursion_present",
    "pointer_mem_ops",
    "fast_io_flag",
    "long_long_flag",
    "syntax_balance_diff",
)

# Matches string literals, char literals, single-line comments, or multi-line comments
_COMMENT_OR_LITERAL_RE = re.compile(
    r'"(?:\\.|[^"\\])*"'
    r"|'(?:\\.|[^'\\])*'"
    r"|//[^\n]*"
    r"|/\*[\s\S]*?\*/",
    re.MULTILINE,
)

_BOILERPLATE_LINE_RE = re.compile(
    r"^\s*(?:"
    r"#\s*include\b.*|"
    r"#\s*pragma\b.*|"
    r"#\s*(?:ifn?def|endif)\s+(?:ONLINE_JUDGE|LOCAL)\b.*|"
    r"using\s+namespace\s+\w+\s*;|"
    r"using\s+std::[\w:]+\s*;|"
    r"typedef\s+[^;]+;|"
    r"using\s+\w+\s*=\s*[^;]+;|"
    r"(?:std::)?ios(?:_base)?::sync_with_stdio\s*\([^)]*\)\s*;|"
    r"(?:std::)?(?:cin|cout)\.tie\s*\([^)]*\)\s*;"
    r")\s*$"
)
_DEFINE_BLOCK_RE = re.compile(r"^\s*#\s*define\b(?:[^\n\\]|\\\r?\n)*", re.MULTILINE)

_FUNC_DEF_RE = re.compile(
    r"\b(?:void|int|long|double|float|bool|char|string|auto|ll|ull|size_t|"
    r"vector\s*<[^>]+>|pair\s*<[^>]+>)\s+([A-Za-z_]\w*)\s*\([^;{}]*\)\s*\{"
)
_ARRAY_ALLOC_RE = re.compile(r"\[\s*(\d+)\s*\]")
_VECTOR_ALLOC_RE = re.compile(
    r"(?:\bvector\s*<[^;{}]+>\s*\w*\s*\(\s*(\d+)|"
    r"\.(?:resize|reserve)\s*\(\s*(\d+))"
)


def is_corrupted_code(code: str) -> bool:
    """Return True if the source appears binary or heavily corrupted."""
    if not code or "\x00" in code:
        return True
    bad_chars = code.count("\ufffd")
    if bad_chars > 0 and (bad_chars / max(1, len(code))) > 0.2:
        return True
    return False


def clean_cpp_code(code: str) -> str:
    """Strip C/C++ comments (preserving string/char literals) and normalize blank lines."""
    if is_corrupted_code(code):
        return ""
    normalized = code.replace("\r\n", "\n").replace("\r", "\n")

    def _replace(match: re.Match[str]) -> str:
        text = match.group(0)
        if text.startswith("//") or text.startswith("/*"):
            return "\n" if "\n" in text else " "
        return text

    stripped = _COMMENT_OR_LITERAL_RE.sub(_replace, normalized)
    lines = [line.rstrip() for line in stripped.split("\n")]
    cleaned = "\n".join(lines)
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned).strip()
    return cleaned


def strip_cpp_boilerplate(code: str) -> str:
    """Remove #include, #define, using namespace, and fast-I/O boilerplate for token-budgeted models."""
    cleaned = clean_cpp_code(code)
    if not cleaned:
        return ""
    without_defines = _DEFINE_BLOCK_RE.sub("", cleaned)
    kept_lines = [
        line
        for line in without_defines.split("\n")
        if not _BOILERPLATE_LINE_RE.match(line)
    ]
    compact = re.sub(r"\n{3,}", "\n\n", "\n".join(kept_lines)).strip()
    return compact if compact else cleaned


def summarize_problem_context(
    problem_description: str = "",
    sample_input: str = "",
    sample_output: str = "",
    max_desc_chars: int = 420,
    max_io_chars: int = 120,
) -> tuple[str, str, str]:
    """Strip HTML from problem descriptions and truncate context concisely."""
    desc = problem_description or ""
    if desc:
        desc = re.sub(r"<(script|style)[^>]*>[\s\S]*?</\1>", " ", desc, flags=re.IGNORECASE)
        desc = re.sub(r"<[^>]+>", " ", desc)
        desc = html_stdlib.unescape(re.sub(r"\s+", " ", desc)).strip()
        if len(desc) > max_desc_chars:
            cut = desc[:max_desc_chars].rsplit(" ", 1)[0]
            desc = (cut if cut else desc[:max_desc_chars]) + "..."

    def _trim_io(raw: str) -> str:
        text = re.sub(r"\s+", " ", (raw or "").strip())
        if len(text) > max_io_chars:
            return text[:max_io_chars] + "..."
        return text

    return desc, _trim_io(sample_input), _trim_io(sample_output)


def extract_cpp_static_features(raw_code: str, cleaned_code: str | None = None) -> list[float]:
    """Extract engineered static C++ metrics for verdict classification."""
    cleaned = cleaned_code if cleaned_code is not None else clean_cpp_code(raw_code)
    raw = raw_code or ""
    if not cleaned:
        return [0.0] * len(STATIC_FEATURE_NAMES)

    non_empty_lines = [line for line in cleaned.split("\n") if line.strip()]
    lines_of_code = float(len(non_empty_lines))
    char_count = float(len(cleaned))
    header_count = float(len(re.findall(r"^\s*#\s*include\b", raw, re.MULTILINE)))
    macro_count = float(len(re.findall(r"^\s*#\s*define\b", raw, re.MULTILINE)))

    branch_tokens = re.findall(r"\b(?:if|for|while|case|catch)\b|&&|\|\||\?", cleaned)
    cyclomatic_complexity = float(1 + len(branch_tokens))
    loop_count = float(len(re.findall(r"\b(?:for|while|do)\b", cleaned)))

    # Estimate max brace depth and max loop nesting depth
    max_brace_depth = 0
    max_loop_depth = 0
    brace_depth = 0
    loop_stack: list[int] = []
    token_iter = re.finditer(r"\b(?:for|while|do)\b|[{}]", cleaned)
    pending_loop = False
    for tok in token_iter:
        word = tok.group(0)
        if word in {"for", "while", "do"}:
            pending_loop = True
        elif word == "{":
            brace_depth += 1
            max_brace_depth = max(max_brace_depth, brace_depth)
            if pending_loop:
                loop_stack.append(brace_depth)
                max_loop_depth = max(max_loop_depth, len(loop_stack))
                pending_loop = False
        elif word == "}":
            if loop_stack and loop_stack[-1] == brace_depth:
                loop_stack.pop()
            brace_depth = max(0, brace_depth - 1)
            pending_loop = False
    if loop_count > 0 and max_loop_depth == 0:
        max_loop_depth = 1

    # Array & vector allocation sizes
    alloc_sizes: list[int] = []
    for m in _ARRAY_ALLOC_RE.finditer(cleaned):
        try:
            alloc_sizes.append(int(m.group(1)))
        except ValueError:
            pass
    for m in _VECTOR_ALLOC_RE.finditer(cleaned):
        val = m.group(1) or m.group(2)
        if val:
            try:
                alloc_sizes.append(int(val))
            except ValueError:
                pass

    alloc_count = float(len(alloc_sizes))
    max_alloc = max(alloc_sizes, default=0)
    total_alloc = sum(alloc_sizes)
    max_alloc_log1p = math.log1p(min(max_alloc, 10**9))
    total_alloc_log1p = math.log1p(min(total_alloc, 10**10))

    # Recursion detection: non-main function name appearing >= 2 times after its definition
    recursion_present = 0.0
    for m in _FUNC_DEF_RE.finditer(cleaned):
        fn_name = m.group(1)
        if fn_name in {"main", "if", "for", "while", "switch"}:
            continue
        after_def = cleaned[m.end() :]
        if re.search(rf"\b{re.escape(fn_name)}\s*\(", after_def):
            recursion_present = 1.0
            break

    pointer_mem_ops = float(
        len(re.findall(r"->|\b(?:new|delete|malloc|calloc|realloc|free)\b", cleaned))
    )
    fast_io_flag = 1.0 if re.search(r"sync_with_stdio|\b(?:scanf|printf)\b", cleaned) else 0.0
    long_long_flag = 1.0 if re.search(r"\blong\s+long\b|\bint64_t\b", cleaned) else 0.0
    syntax_balance_diff = float(
        abs(cleaned.count("{") - cleaned.count("}"))
        + abs(cleaned.count("(") - cleaned.count(")"))
        + abs(cleaned.count("[") - cleaned.count("]"))
    )

    return [
        lines_of_code,
        char_count,
        header_count,
        macro_count,
        cyclomatic_complexity,
        loop_count,
        float(max_loop_depth),
        float(max_brace_depth),
        max_alloc_log1p,
        total_alloc_log1p,
        alloc_count,
        recursion_present,
        pointer_mem_ops,
        fast_io_flag,
        long_long_flag,
        syntax_balance_diff,
    ]
