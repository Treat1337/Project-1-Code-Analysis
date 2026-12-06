"""Shared C++ code cleaning, boilerplate stripping, problem context, and static feature extraction."""
from __future__ import annotations

import html as html_stdlib
import json
import math
import re
from pathlib import Path
from typing import Any, Sequence

import numpy as np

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


def preprocess_cpp_preserving_semantics(code: str) -> tuple[str, dict[str, Any]]:
    """
    Normalize C++ source code for CodeBERT/AST models WITHOUT removing macros,
    headers, type aliases, global declarations, or templates.
    Returns (processed_code, preprocessing_metadata).
    """
    raw = code or ""
    if is_corrupted_code(raw):
        return "", {
            "raw_chars": len(raw),
            "processed_chars": 0,
            "raw_lines": len(raw.splitlines()),
            "processed_lines": 0,
            "corrupted": True,
            "has_macros": False,
            "has_type_aliases": False,
            "has_templates": False,
        }

    cleaned = clean_cpp_code(raw)
    if not cleaned:
        cleaned = raw.replace("\r\n", "\n").replace("\r", "\n").strip()

    meta = {
        "raw_chars": len(raw),
        "processed_chars": len(cleaned),
        "raw_lines": len(raw.splitlines()),
        "processed_lines": len(cleaned.splitlines()),
        "corrupted": False,
        "has_macros": bool(re.search(r"^\s*#\s*define\b", cleaned, re.MULTILINE)),
        "has_type_aliases": bool(re.search(r"\b(?:typedef|using)\b", cleaned)),
        "has_templates": bool(re.search(r"\btemplate\s*<", cleaned)),
    }
    return cleaned, meta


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


STATIC_FEATURE_METADATA: tuple[dict[str, str], ...] = (
    {"name": "lines_of_code", "dtype": "float32", "range": "[0, inf)", "description": "Count of non-empty lines after comment stripping."},
    {"name": "char_count", "dtype": "float32", "range": "[0, inf)", "description": "Total character length of cleaned C++ code."},
    {"name": "header_count", "dtype": "float32", "range": "[0, inf)", "description": "Number of #include directives in raw source."},
    {"name": "macro_count", "dtype": "float32", "range": "[0, inf)", "description": "Number of #define directives in raw source."},
    {"name": "cyclomatic_complexity", "dtype": "float32", "range": "[0, inf)", "description": "1 + count of branching tokens (if, for, while, case, catch, &&, ||, ?)."},
    {"name": "loop_count", "dtype": "float32", "range": "[0, inf)", "description": "Number of loop keywords (for, while, do)."},
    {"name": "max_loop_nesting_depth", "dtype": "float32", "range": "[0, inf)", "description": "Maximum nesting depth of loop blocks."},
    {"name": "max_brace_depth", "dtype": "float32", "range": "[0, inf)", "description": "Maximum curly brace nesting depth."},
    {"name": "max_alloc_size_log1p", "dtype": "float32", "range": "[0, log1p(1e9)]", "description": "log1p of largest static array or vector allocation size."},
    {"name": "total_alloc_size_log1p", "dtype": "float32", "range": "[0, log1p(1e10)]", "description": "log1p of sum of static array and vector allocation sizes."},
    {"name": "alloc_count", "dtype": "float32", "range": "[0, inf)", "description": "Count of static array and vector size declarations."},
    {"name": "recursion_present", "dtype": "float32", "range": "{0.0, 1.0}", "description": "Binary indicator whether a non-main function calls itself."},
    {"name": "pointer_mem_ops", "dtype": "float32", "range": "[0, inf)", "description": "Count of pointer dereference and dynamic memory operations (->, new, delete, malloc, free)."},
    {"name": "fast_io_flag", "dtype": "float32", "range": "{0.0, 1.0}", "description": "Binary indicator for sync_with_stdio, scanf, or printf."},
    {"name": "long_long_flag", "dtype": "float32", "range": "{0.0, 1.0}", "description": "Binary indicator for 64-bit integer usage (long long or int64_t)."},
    {"name": "syntax_balance_diff", "dtype": "float32", "range": "[0, inf)", "description": "Sum of unmatched (), {}, and [] bracket counts."},
)


def sanitize_static_features(
    features: Sequence[float] | np.ndarray | None,
    *,
    max_abs_value: float = 1e6,
) -> list[float]:
    """Validate fixed 16-feature length and replace NaN/Inf/extreme values."""
    expected_len = len(STATIC_FEATURE_NAMES)
    if features is None:
        return [0.0] * expected_len
    out: list[float] = []
    for idx in range(expected_len):
        val = 0.0
        if idx < len(features):
            try:
                num = float(features[idx])
                if math.isfinite(num):
                    val = max(-max_abs_value, min(max_abs_value, num))
            except (TypeError, ValueError):
                val = 0.0
        out.append(val)
    return out


def safe_extract_static_features(
    raw_code: str,
    cleaned_code: str | None = None,
) -> list[float]:
    """Extract and sanitize the 16 static C++ features consistently for training and inference."""
    try:
        feats = extract_cpp_static_features(raw_code or "", cleaned_code=cleaned_code)
    except Exception:
        feats = [0.0] * len(STATIC_FEATURE_NAMES)
    return sanitize_static_features(feats)


class StaticFeatureScaler:
    """JSON-serializable StandardScaler for fixed-order 16 C++ static features."""

    def __init__(
        self,
        mean: Sequence[float] | None = None,
        scale: Sequence[float] | None = None,
        feature_names: Sequence[str] = STATIC_FEATURE_NAMES,
        clip_z: float = 10.0,
    ) -> None:
        self.feature_names = list(feature_names)
        if self.feature_names != list(STATIC_FEATURE_NAMES):
            raise ValueError(
                f"Static feature order mismatch: expected {list(STATIC_FEATURE_NAMES)}, got {self.feature_names}"
            )
        self.clip_z = float(clip_z)
        self.mean = np.asarray(mean if mean is not None else [0.0] * len(self.feature_names), dtype=np.float32)
        self.scale = np.asarray(scale if scale is not None else [1.0] * len(self.feature_names), dtype=np.float32)
        self.fitted = mean is not None and scale is not None

    def fit(self, features_matrix: Sequence[Sequence[float]] | np.ndarray) -> "StaticFeatureScaler":
        arr = np.asarray(
            [sanitize_static_features(row) for row in features_matrix],
            dtype=np.float64,
        )
        if arr.ndim != 2 or arr.shape[0] == 0 or arr.shape[1] != len(self.feature_names):
            raise ValueError(
                f"Expected shape (N, {len(self.feature_names)}) with N >= 1, got {arr.shape}"
            )
        mean = np.mean(arr, axis=0)
        std = np.std(arr, axis=0)
        std = np.where(std < 1e-6, 1.0, std)
        self.mean = mean.astype(np.float32)
        self.scale = std.astype(np.float32)
        self.fitted = True
        return self

    def transform(self, features_matrix: Sequence[Sequence[float]] | np.ndarray) -> np.ndarray:
        if not self.fitted:
            raise RuntimeError("StaticFeatureScaler must be fitted before transform().")
        arr = np.asarray(
            [sanitize_static_features(row) for row in features_matrix],
            dtype=np.float32,
        )
        if arr.size == 0:
            return np.zeros((0, len(self.feature_names)), dtype=np.float32)
        scaled = (arr - self.mean) / self.scale
        scaled = np.nan_to_num(scaled, nan=0.0, posinf=self.clip_z, neginf=-self.clip_z)
        return np.clip(scaled, -self.clip_z, self.clip_z).astype(np.float32)

    def transform_one(self, features: Sequence[float] | np.ndarray | None) -> np.ndarray:
        return self.transform([sanitize_static_features(features)])[0]

    def to_dict(self) -> dict[str, Any]:
        return {
            "scaler_type": "standard_scaler",
            "version": 1,
            "fitted": self.fitted,
            "clip_z": self.clip_z,
            "feature_names": self.feature_names,
            "feature_metadata": list(STATIC_FEATURE_METADATA),
            "mean": [float(x) for x in self.mean.tolist()],
            "scale": [float(x) for x in self.scale.tolist()],
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "StaticFeatureScaler":
        feature_names = payload.get("feature_names")
        if list(feature_names or []) != list(STATIC_FEATURE_NAMES):
            raise ValueError(
                f"Incompatible scaler feature_names: {feature_names} != {list(STATIC_FEATURE_NAMES)}"
            )
        scaler = cls(
            mean=payload["mean"],
            scale=payload["scale"],
            feature_names=feature_names,
            clip_z=float(payload.get("clip_z", 10.0)),
        )
        scaler.fitted = bool(payload.get("fitted", True))
        return scaler

    def save(self, path: Path) -> None:
        path.write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> "StaticFeatureScaler":
        return cls.from_dict(json.loads(path.read_text(encoding="utf-8")))
