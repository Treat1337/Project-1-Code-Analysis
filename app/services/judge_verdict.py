"""
app/services/judge_verdict.py — Deterministic Judge First verdict engine.

Implements:
  1. Official 8-label taxonomy + internal_error separation.
  2. Output Checker supporting exact, token, whitespace_normalized,
     float (tolerance), unordered_tokens, and special_checker modes.
  3. Process termination priority resolver (Compiler Error, Internal Error,
     TLE, MLE, OLE, Runtime Error, Presentation Error, Wrong Answer, Accepted).
  4. Tool-responsibility table for AI (3 models) and Owen eligibility.
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Callable, Literal

OFFICIAL_VERDICTS = (
    "accepted",
    "compile_error",
    "wrong_answer",
    "runtime_error",
    "time_limit_exceeded",
    "memory_limit_exceeded",
    "presentation_error",
    "output_limit_exceeded",
)

VERDICT_DISPLAY_MAP = {
    "accepted": "Accepted",
    "compile_error": "Compilation Error",
    "wrong_answer": "Wrong Answer",
    "runtime_error": "Runtime Error",
    "time_limit_exceeded": "Time Limit Exceeded",
    "memory_limit_exceeded": "Memory Limit Exceeded",
    "presentation_error": "Presentation Error",
    "output_limit_exceeded": "Output Limit Exceeded",
    "internal_error": "Internal Error",
}

VERDICT_SOURCE_MAP = {
    "accepted": "judge",
    "compile_error": "compiler",
    "wrong_answer": "output_checker",
    "runtime_error": "runtime_monitor",
    "time_limit_exceeded": "runtime_monitor",
    "memory_limit_exceeded": "memory_monitor",
    "presentation_error": "output_checker",
    "output_limit_exceeded": "output_monitor",
    "internal_error": "internal_error",
}

AI_ELIGIBLE_VERDICTS = frozenset({
    "wrong_answer",
    "runtime_error",
    "time_limit_exceeded",
})

OWEN_ALLOWED_LABELS = frozenset({
    "wrong_answer",
    "runtime_error",
    "time_limit_exceeded",
    "unknown",
})

ComparisonMode = Literal[
    "exact",
    "token",
    "whitespace_normalized",
    "float",
    "unordered_tokens",
    "special_checker",
]

SpecialCheckerFn = Callable[[str, str, str], str]


@dataclass(frozen=True)
class OutputCheckResult:
    verdict: str  # accepted | presentation_error | wrong_answer
    reason: str
    mode: str
    source: str = "output_checker"


def normalize_newlines(text: str) -> str:
    if not text:
        return ""
    return text.replace("\r\n", "\n").replace("\r", "\n")


def normalize_trailing_whitespace(text: str) -> str:
    normalized = normalize_newlines(text)
    if not normalized:
        return ""
    lines = [line.rstrip() for line in normalized.split("\n")]
    while lines and lines[-1] == "":
        lines.pop()
    return "\n".join(lines)


def _is_number(token: str) -> tuple[bool, float]:
    try:
        val = float(token)
        if math.isnan(val) or math.isinf(val):
            return False, 0.0
        return True, val
    except ValueError:
        return False, 0.0


def check_output(
    actual: str,
    expected: str,
    *,
    mode: ComparisonMode = "token",
    float_tol: float = 1e-6,
    case_sensitive: bool = True,
    allow_presentation_error: bool = True,
    stdin: str = "",
    special_checker: SpecialCheckerFn | None = None,
) -> OutputCheckResult:
    """
    Compare actual program stdout against expected output using the problem's
    comparison rule. Never guesses Presentation Error unless content equivalence
    is proven under the configured rule.
    """
    act_raw = normalize_newlines(actual or "")
    exp_raw = normalize_newlines(expected or "")

    if mode == "special_checker":
        if special_checker is None:
            return OutputCheckResult(
                verdict="wrong_answer",
                reason="special_checker requested but no checker function provided",
                mode=mode,
            )
        raw_res = str(special_checker(stdin or "", act_raw, exp_raw) or "").strip().lower()
        if raw_res in {"accepted", "ac", "ok", "passed"}:
            return OutputCheckResult("accepted", "special checker accepted output", mode)
        if raw_res in {"presentation_error", "pe"}:
            return OutputCheckResult("presentation_error", "special checker reported presentation error", mode)
        return OutputCheckResult("wrong_answer", "special checker rejected output", mode)

    act_cmp = act_raw if case_sensitive else act_raw.lower()
    exp_cmp = exp_raw if case_sensitive else exp_raw.lower()

    if mode == "exact":
        if act_cmp == exp_cmp:
            return OutputCheckResult("accepted", "exact match", mode)
        if allow_presentation_error and act_cmp.split() == exp_cmp.split():
            return OutputCheckResult(
                "presentation_error",
                "exact content matches by token sequence, formatting/whitespace differs",
                mode,
            )
        return OutputCheckResult("wrong_answer", "exact output mismatch", mode)

    if mode == "whitespace_normalized":
        act_norm = normalize_trailing_whitespace(act_cmp)
        exp_norm = normalize_trailing_whitespace(exp_cmp)
        if act_norm == exp_norm:
            return OutputCheckResult("accepted", "matched after trailing whitespace normalization", mode)
        if allow_presentation_error and act_norm.split() == exp_norm.split() and _is_format_only_whitespace_diff(act_norm, exp_norm):
            return OutputCheckResult(
                "presentation_error",
                "tokens match exactly but line/space layout differs",
                mode,
            )
        return OutputCheckResult("wrong_answer", "output content mismatch", mode)

    if mode == "float":
        act_tokens = act_cmp.split()
        exp_tokens = exp_cmp.split()
        if len(act_tokens) != len(exp_tokens):
            return OutputCheckResult("wrong_answer", "token count mismatch for float comparison", mode)
        for at, et in zip(act_tokens, exp_tokens):
            a_ok, a_val = _is_number(at)
            e_ok, e_val = _is_number(et)
            if a_ok and e_ok:
                diff = abs(a_val - e_val)
                scale = max(1.0, abs(e_val))
                if diff > float_tol * scale:
                    return OutputCheckResult(
                        "wrong_answer",
                        f"float mismatch: actual={at} expected={et} tol={float_tol}",
                        mode,
                    )
            elif at != et:
                return OutputCheckResult("wrong_answer", "non-numeric token mismatch in float comparison", mode)
        if allow_presentation_error and _is_format_only_whitespace_diff(act_cmp, exp_cmp):
            return OutputCheckResult("presentation_error", "numeric values match within tolerance, layout differs", mode)
        return OutputCheckResult("accepted", "matched within float tolerance", mode)

    if mode == "unordered_tokens":
        act_tokens = sorted(act_cmp.split())
        exp_tokens = sorted(exp_cmp.split())
        if act_tokens == exp_tokens:
            return OutputCheckResult("accepted", "matched unordered token multiset", mode)
        return OutputCheckResult("wrong_answer", "unordered token multiset mismatch", mode)

    # Default: "token" mode
    act_tokens = act_cmp.split()
    exp_tokens = exp_cmp.split()
    if act_tokens != exp_tokens:
        return OutputCheckResult("wrong_answer", "token sequence mismatch", mode)

    act_lines = _canonical_lines(act_cmp)
    exp_lines = _canonical_lines(exp_cmp)
    if act_lines == exp_lines:
        return OutputCheckResult("accepted", "token and line layout match", mode)
    if allow_presentation_error:
        return OutputCheckResult(
            "presentation_error",
            "token sequence matches identically but line breaks/spacing differ",
            mode,
        )
    return OutputCheckResult("wrong_answer", "line layout mismatch disallowed by problem rule", mode)


def _canonical_lines(text: str) -> list[str]:
    stripped = normalize_newlines(text).strip()
    if not stripped:
        return []
    return [re.sub(r"[ \t]+", " ", line.strip()) for line in stripped.split("\n")]


def _is_format_only_whitespace_diff(actual: str, expected: str) -> bool:
    """Return True iff tokens match identically while raw line structure differs."""
    if actual.split() != expected.split():
        return False
    return _canonical_lines(actual) != _canonical_lines(expected)


def resolve_termination_verdict(
    *,
    compiler_failed: bool = False,
    compiler_system_error: bool = False,
    runner_internal_error: bool = False,
    timed_out: bool = False,
    memory_exceeded: bool = False,
    output_exceeded: bool = False,
    returncode: int | None = None,
    stderr: str = "",
    signal_num: int | None = None,
    memory_limit_kb: int = 0,
    os_name: str = "nt",
    output_check: OutputCheckResult | None = None,
) -> tuple[str, str, str]:
    """
    Resolve the single authoritative execution verdict using event priority
    rather than raw exit code alone.

    Returns: (canonical_verdict, termination_reason, verdict_source)
    """
    if compiler_system_error:
        return "internal_error", "compiler_environment_error", "internal_error"
    if compiler_failed:
        return "compile_error", "compiler_error", "compiler"
    if runner_internal_error:
        return "internal_error", "runner_internal_error", "internal_error"

    # Resource-limit kills take strict precedence over the resulting exit code/signal.
    if timed_out:
        return "time_limit_exceeded", "timeout", "runtime_monitor"
    if memory_exceeded:
        return "memory_limit_exceeded", "memory_limit", "memory_monitor"
    if output_exceeded:
        return "output_limit_exceeded", "output_limit", "output_monitor"

    # Independent process crash / nonzero exit.
    if returncode is not None and returncode != 0:
        lower_err = (stderr or "").lower()
        # Only treat stderr/SIGKILL as OOM if memory limit was configured AND clear evidence exists.
        if memory_limit_kb > 0 and (
            "std::bad_alloc" in lower_err
            or "cannot allocate memory" in lower_err
            or "memoryerror" in lower_err
            or (os_name != "nt" and returncode in (-9, 137))
        ):
            return "memory_limit_exceeded", "memory_limit_oom", "memory_monitor"
        if signal_num is not None and signal_num != 0:
            return "runtime_error", f"signal_{signal_num}", "runtime_monitor"
        if returncode < 0:
            return "runtime_error", f"signal_{abs(returncode)}", "runtime_monitor"
        return "runtime_error", "exit_nonzero", "runtime_monitor"

    if output_check is not None:
        if output_check.verdict == "accepted":
            return "accepted", "all_checks_passed", "judge"
        if output_check.verdict == "presentation_error":
            return "presentation_error", "format_mismatch", "output_checker"
        return "wrong_answer", "output_mismatch", "output_checker"

    return "internal_error", "missing_output_check", "internal_error"
