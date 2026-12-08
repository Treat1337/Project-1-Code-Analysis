"""
app/api/judge.py — Code execution endpoints.

Extracted from server.py. Preserves:
  POST /api/run  (single run & submit/run_all modes)

Also preserves from app/main.py:
  POST /analyze   (Docker sandbox runner)
  POST /run       (Docker sandbox run)
"""
from __future__ import annotations

import re
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Optional

from fastapi import APIRouter, HTTPException

from app.config import ALLOW_LOCAL_EXECUTION_FALLBACK, TEMP_DIR
from app.schemas.schemas import AnalyzeRequest, ApiRunRequest, RunRequest
from app.services.testcase_loader import resolve_test_cases, valid_problem_id
from app.services.cpp_runner import (
    RunnerFailure,
    RunnerUnavailable,
    analyze_cpp,
    run_cpp,
)

router = APIRouter()


# ---------------------------------------------------------------------------
# Helpers (extracted from server.py, logic unchanged)
# ---------------------------------------------------------------------------

def _normalize_output(text: str) -> str:
    if not text:
        return ""
    lines = [line.rstrip() for line in text.replace("\r\n", "\n").replace("\r", "\n").split("\n")]
    return "\n".join(lines).strip()


def _compare_output(actual: str, expected: str) -> str:
    """Compare token values first, then report line-layout-only differences."""
    actual_tokens = actual.split()
    expected_tokens = expected.split()
    if actual_tokens != expected_tokens:
        return "Wrong Answer"

    def normalized_lines(output: str) -> list[str]:
        normalized = output.replace("\r\n", "\n").replace("\r", "\n").strip()
        return [line.strip() for line in normalized.split("\n")] if normalized else []

    if normalized_lines(actual) == normalized_lines(expected):
        return "Accepted"
    return "Presentation Error"


def _is_unmodified_boilerplate(code: str, language: str = "C++") -> tuple[bool, str]:
    if not code or not code.strip():
        return True, "Empty Output"

    lang = language.lower()
    if lang in {"cpp", "c++", "c"}:
        clean = re.sub(r"//.*", "", code)
        clean = re.sub(r"/\*.*?\*/", "", clean, flags=re.S)
    else:
        clean = re.sub(r"#.*", "", code)
        clean = re.sub(r'""".*?"""', "", clean, flags=re.S)
        clean = re.sub(r"'''.*?'''", "", clean, flags=re.S)

    clean_no_ws = re.sub(r"\s+", "", clean).lower()
    if not clean_no_ws:
        return True, "Empty Output"

    starter_signatures = {
        "#include<iostream>usingnamespacestd;intmain(){return0;}",
        "#include<iostream>usingnamespacestd;intmain(){}",
        "#include<bits/stdc++.h>usingnamespacestd;intmain(){return0;}",
        "#include<bits/stdc++.h>intmain(){return0;}",
        "#include<bits/stdc++.h>intmain(){}",
        "usingnamespacestd;intmain(){return0;}",
        "usingnamespacestd;intmain(){}",
        "intmain(){return0;}",
        "intmain(){}",
        'importsysdefmain():passif__name__=="__main__":main()',
        "importsysdefmain():passif__name__=='__main__':main()",
        'defmain():passif__name__=="__main__":main()',
        "defmain():passif__name__=='__main__':main()",
        "defmain():pass",
        "pass",
    }
    if clean_no_ws in starter_signatures:
        return True, "Wrong Answer"
    return False, ""


def _execute_code_single(
    language: str,
    code: str,
    stdin_content: str,
    expected_output: str,
) -> dict[str, Any]:
    """Compile (if C++) and execute code with a 3-second timeout."""
    lang = language.lower()
    started = time.monotonic()

    is_boiler, boiler_verdict = _is_unmodified_boilerplate(code, language)
    if is_boiler:
        return {
            "verdict": boiler_verdict,
            "actual_output": "",
            "expected_output": _normalize_output(expected_output),
            "stderr": "Submission is empty or contains unmodified starter template.",
            "duration_ms": 0,
        }

    with tempfile.TemporaryDirectory(prefix="runner_codenet_", dir=str(TEMP_DIR), ignore_cleanup_errors=True) as temp_dir:
        temp = Path(temp_dir)

        if lang not in {"cpp", "c++", "c", "python", "python3", "py"}:
            return {
                "verdict": "Compilation Error",
                "actual_output": "",
                "expected_output": _normalize_output(expected_output),
                "stderr": f"Unsupported language: {language}",
                "duration_ms": 0,
            }

        if lang in {"cpp", "c++", "c"}:
            compiler = shutil.which("g++")
            if not compiler:
                return {
                    "verdict": "Compilation Error",
                    "actual_output": "",
                    "expected_output": _normalize_output(expected_output),
                    "stderr": "g++ compiler not found in system PATH.",
                    "duration_ms": 0,
                }
            source_file = temp / "main.cpp"
            exe_file = temp / "main.exe"
            source_file.write_text(code, encoding="utf-8")

            try:
                compile_result = subprocess.run(
                    [compiler, "-std=c++17", "-O2", str(source_file), "-o", str(exe_file)],
                    capture_output=True,
                    text=True,
                    timeout=15,
                    check=False,
                )
            except subprocess.TimeoutExpired as exc:
                return {
                    "verdict": "Compilation Error",
                    "actual_output": "",
                    "expected_output": _normalize_output(expected_output),
                    "stderr": f"Compilation timed out: {exc}",
                    "duration_ms": round((time.monotonic() - started) * 1000),
                }

            if compile_result.returncode != 0:
                return {
                    "verdict": "Compilation Error",
                    "actual_output": "",
                    "expected_output": _normalize_output(expected_output),
                    "stderr": compile_result.stderr[-4000:],
                    "duration_ms": round((time.monotonic() - started) * 1000),
                }
            command = [str(exe_file)]
        else:
            source_file = temp / "main.py"
            source_file.write_text(code, encoding="utf-8")
            command = [sys.executable, str(source_file)]

        exec_start = time.monotonic()
        try:
            run_result = subprocess.run(
                command,
                input=stdin_content,
                capture_output=True,
                text=True,
                timeout=3,
                check=False,
            )
        except subprocess.TimeoutExpired:
            return {
                "verdict": "Time Limit Exceeded",
                "actual_output": "",
                "expected_output": _normalize_output(expected_output),
                "stderr": "Time Limit Exceeded: Process exceeded 3.0 seconds.",
                "duration_ms": 3000,
            }
        except Exception as exc:
            return {
                "verdict": "Runtime Error",
                "actual_output": "",
                "expected_output": _normalize_output(expected_output),
                "stderr": f"OS execution error: {exc}",
                "duration_ms": round((time.monotonic() - exec_start) * 1000),
            }

    duration_ms = round((time.monotonic() - exec_start) * 1000)
    actual_norm = _normalize_output(run_result.stdout)
    expected_norm = _normalize_output(expected_output)

    if run_result.returncode != 0:
        verdict = "Runtime Error"
    else:
        verdict = _compare_output(actual_norm, expected_norm)

    return {
        "verdict": verdict,
        "actual_output": actual_norm,
        "expected_output": expected_norm,
        "stderr": run_result.stderr[-4000:],
        "duration_ms": duration_ms,
    }


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------

_DOCKER_VERDICT_MAP = {
    "ACCEPTED": "Accepted",
    "WRONG_ANSWER": "Wrong Answer",
    "PRESENTATION_ERROR": "Presentation Error",
    "COMPILE_ERROR": "Compilation Error",
    "RUNTIME_ERROR": "Runtime Error",
    "TIME_LIMIT_EXCEEDED": "Time Limit Exceeded",
}


def _execute_cpp_via_docker(
    code: str,
    test_cases: list[dict[str, str]],
) -> dict[str, Any] | None:
    """
    Execute C++ code inside the Docker sandbox (compile once, run all cases).
    Returns formatted result dict, or None if Docker runner is unavailable.
    """
    try:
        docker_cases = [
            {"stdin": c["stdin"], "expected_stdout": c["expected_stdout"]}
            for c in test_cases
        ]
        raw = analyze_cpp(code, docker_cases)
    except RunnerUnavailable:
        return None
    except RunnerFailure:
        return None

    verdict = _DOCKER_VERDICT_MAP.get(str(raw.get("verdict", "")).upper(), str(raw.get("verdict", "Runtime Error")))
    raw_tests = raw.get("tests") or []
    tests_summary: list[dict[str, Any]] = []
    failing_case: Optional[dict[str, Any]] = None

    for idx, t in enumerate(raw_tests, start=1):
        raw_status = str(t.get("status", "")).upper()
        mapped_status = "PASSED" if raw_status == "PASSED" else _DOCKER_VERDICT_MAP.get(raw_status, raw_status)
        stdin_val = test_cases[idx - 1]["stdin"] if idx - 1 < len(test_cases) else ""
        actual_val = _normalize_output(str(t.get("stdout", "")))
        expected_val = _normalize_output(str(t.get("expected_stdout", test_cases[idx - 1]["expected_stdout"] if idx - 1 < len(test_cases) else "")))
        stderr_val = str(t.get("stderr", ""))

        entry = {
            "case": idx,
            "name": test_cases[idx - 1].get("name", f"Case {idx}") if idx - 1 < len(test_cases) else f"Case {idx}",
            "status": mapped_status,
            "stdin": stdin_val,
            "expected_stdout": expected_val,
            "actual_stdout": actual_val,
            "stderr": stderr_val,
            "duration_ms": 0,
        }
        tests_summary.append(entry)
        if mapped_status != "PASSED" and failing_case is None:
            failing_case = {
                "actual_output": actual_val,
                "expected_output": expected_val,
                "failing_input": stdin_val,
                "stderr": stderr_val or str(raw.get("diagnostic", "")),
            }

    if verdict == "Compilation Error":
        return {
            "verdict": "Compilation Error",
            "actual_output": "",
            "expected_output": _normalize_output(test_cases[0]["expected_stdout"]) if test_cases else "",
            "failing_input": "",
            "stderr": str(raw.get("diagnostic", ""))[-4000:],
            "duration_ms": int(raw.get("duration_ms", 0)),
            "tests": [],
            "passed_count": 0,
            "total_count": len(test_cases),
            "execution_mode": "docker",
        }

    return {
        "verdict": verdict,
        "actual_output": failing_case["actual_output"] if failing_case else (tests_summary[0]["actual_stdout"] if tests_summary else ""),
        "expected_output": failing_case["expected_output"] if failing_case else (tests_summary[0]["expected_stdout"] if tests_summary else ""),
        "failing_input": failing_case["failing_input"] if failing_case else "",
        "stderr": failing_case["stderr"] if failing_case else str(raw.get("diagnostic", "")),
        "duration_ms": int(raw.get("duration_ms", 0)),
        "tests": tests_summary,
        "passed_count": sum(1 for t in tests_summary if t["status"] == "PASSED"),
        "total_count": len(test_cases),
        "execution_mode": "docker",
    }


def _execute_batch_local(
    language: str,
    code: str,
    test_cases: list[dict[str, str]],
) -> dict[str, Any]:
    """
    Compile C++ ONCE locally (if C/C++) or prepare Python, then run all test cases.
    Used when Docker is unavailable or for Python unit tests.
    """
    is_boiler, boiler_verdict = _is_unmodified_boilerplate(code, language)
    if is_boiler:
        return {
            "verdict": boiler_verdict,
            "actual_output": "",
            "expected_output": _normalize_output(test_cases[0]["expected_stdout"]) if test_cases else "",
            "failing_input": "",
            "stderr": "Submission is empty or contains unmodified starter template.",
            "duration_ms": 0,
            "tests": [],
            "passed_count": 0,
            "total_count": len(test_cases),
            "execution_mode": "local_fallback",
        }

    lang = language.lower()
    if lang not in {"cpp", "c++", "c", "python", "python3", "py"}:
        return {
            "verdict": "Compilation Error",
            "actual_output": "",
            "expected_output": "",
            "failing_input": "",
            "stderr": f"Unsupported language: {language}",
            "duration_ms": 0,
            "tests": [],
            "passed_count": 0,
            "total_count": len(test_cases),
            "execution_mode": "local_fallback",
        }

    started = time.monotonic()
    with tempfile.TemporaryDirectory(prefix="runner_codenet_", dir=str(TEMP_DIR), ignore_cleanup_errors=True) as temp_dir:
        temp = Path(temp_dir)
        if lang in {"cpp", "c++", "c"}:
            compiler = shutil.which("g++")
            if not compiler:
                return {
                    "verdict": "Compilation Error",
                    "actual_output": "",
                    "expected_output": "",
                    "failing_input": "",
                    "stderr": "g++ compiler not found in system PATH.",
                    "duration_ms": 0,
                    "tests": [],
                    "passed_count": 0,
                    "total_count": len(test_cases),
                    "execution_mode": "local_fallback",
                }
            source_file = temp / "main.cpp"
            exe_file = temp / "main.exe"
            source_file.write_text(code, encoding="utf-8")
            try:
                compile_result = subprocess.run(
                    [compiler, "-std=c++17", "-O2", str(source_file), "-o", str(exe_file)],
                    capture_output=True,
                    text=True,
                    timeout=15,
                    check=False,
                )
            except subprocess.TimeoutExpired as exc:
                return {
                    "verdict": "Compilation Error",
                    "actual_output": "",
                    "expected_output": "",
                    "failing_input": "",
                    "stderr": f"Compilation timed out: {exc}",
                    "duration_ms": round((time.monotonic() - started) * 1000),
                    "tests": [],
                    "passed_count": 0,
                    "total_count": len(test_cases),
                    "execution_mode": "local_fallback",
                }
            if compile_result.returncode != 0:
                return {
                    "verdict": "Compilation Error",
                    "actual_output": "",
                    "expected_output": "",
                    "failing_input": "",
                    "stderr": compile_result.stderr[-4000:],
                    "duration_ms": round((time.monotonic() - started) * 1000),
                    "tests": [],
                    "passed_count": 0,
                    "total_count": len(test_cases),
                    "execution_mode": "local_fallback",
                }
            command = [str(exe_file)]
        else:
            source_file = temp / "main.py"
            source_file.write_text(code, encoding="utf-8")
            command = [sys.executable, str(source_file)]

        overall_verdict = "Accepted"
        total_duration = 0
        tests_summary: list[dict[str, Any]] = []
        failing_case: Optional[dict[str, Any]] = None

        for idx, case in enumerate(test_cases, start=1):
            exec_start = time.monotonic()
            expected_norm = _normalize_output(case["expected_stdout"])
            try:
                run_result = subprocess.run(
                    command,
                    input=case["stdin"],
                    capture_output=True,
                    text=True,
                    timeout=3,
                    check=False,
                )
                duration_ms = round((time.monotonic() - exec_start) * 1000)
                actual_norm = _normalize_output(run_result.stdout)
                stderr_val = run_result.stderr[-4000:]
                if run_result.returncode != 0:
                    case_verdict = "Runtime Error"
                else:
                    case_verdict = _compare_output(actual_norm, expected_norm)
            except subprocess.TimeoutExpired:
                duration_ms = 3000
                actual_norm = ""
                stderr_val = "Time Limit Exceeded: Process exceeded 3.0 seconds."
                case_verdict = "Time Limit Exceeded"
            except Exception as exc:
                duration_ms = round((time.monotonic() - exec_start) * 1000)
                actual_norm = ""
                stderr_val = f"OS execution error: {exc}"
                case_verdict = "Runtime Error"

            total_duration += duration_ms
            tests_summary.append({
                "case": idx,
                "name": case.get("name", f"Case {idx}"),
                "status": "PASSED" if case_verdict == "Accepted" else case_verdict,
                "stdin": case["stdin"],
                "expected_stdout": expected_norm,
                "actual_stdout": actual_norm,
                "stderr": stderr_val,
                "duration_ms": duration_ms,
            })
            if case_verdict != "Accepted" and overall_verdict == "Accepted":
                overall_verdict = case_verdict
                failing_case = {
                    "actual_output": actual_norm,
                    "expected_output": expected_norm,
                    "failing_input": case["stdin"],
                    "stderr": stderr_val,
                }

    return {
        "verdict": overall_verdict,
        "actual_output": failing_case["actual_output"] if failing_case else (tests_summary[0]["actual_stdout"] if tests_summary else ""),
        "expected_output": failing_case["expected_output"] if failing_case else (tests_summary[0]["expected_stdout"] if tests_summary else ""),
        "failing_input": failing_case["failing_input"] if failing_case else "",
        "stderr": failing_case["stderr"] if failing_case else "",
        "duration_ms": total_duration,
        "tests": tests_summary,
        "passed_count": sum(1 for t in tests_summary if t["status"] == "PASSED"),
        "total_count": len(tests_summary),
        "execution_mode": "local_fallback",
    }


@router.post("/api/run")
def api_run(request: ApiRunRequest) -> dict[str, Any]:
    """
    Execute user code against test cases (single run or run_all/submit mode).
    Uses Docker sandbox for C/C++ when available, falling back to single-compile
    local execution when Docker is unavailable.
    """
    lang = request.language.lower()
    is_cpp = lang in {"cpp", "c++", "c"}

    if request.run_all:
        if not valid_problem_id(request.problem_id):
            raise HTTPException(
                status_code=400,
                detail="Invalid problem ID format (expected pXXXXX)",
            )

        resolution = resolve_test_cases(request.problem_id)
        test_cases = resolution.cases
        if not test_cases:
            raise HTTPException(
                status_code=404,
                detail=f"No valid test cases found for problem {request.problem_id}",
            )

        is_boiler, boiler_verdict = _is_unmodified_boilerplate(request.code, request.language)
        if is_boiler:
            return {
                "verdict": boiler_verdict,
                "actual_output": "",
                "expected_output": _normalize_output(test_cases[0]["expected_stdout"]),
                "failing_input": "",
                "stderr": "Submission is empty or contains unmodified starter template.",
                "duration_ms": 0,
                "tests": [],
                "passed_count": 0,
                "total_count": len(test_cases),
                "test_case_source": resolution.source,
            }

        docker_res = _execute_cpp_via_docker(request.code, test_cases) if is_cpp else None
        if docker_res is not None:
            result = docker_res
        elif not ALLOW_LOCAL_EXECUTION_FALLBACK:
            raise HTTPException(
                status_code=503,
                detail="Docker sandbox is unavailable and local host execution fallback is disabled.",
            )
        else:
            result = _execute_batch_local(request.language, request.code, test_cases)
        result["test_case_source"] = resolution.source
        return result

    # Single test execution (Run button)
    test_cases = resolve_test_cases(request.problem_id).cases if valid_problem_id(request.problem_id) else []
    expected_output = request.expected_output or ""
    stdin_input = request.custom_input

    if not expected_output and test_cases:
        match = next((c for c in test_cases if c["stdin"].strip() == stdin_input.strip()), None)
        if match:
            expected_output = match["expected_stdout"]
        elif not stdin_input.strip():
            stdin_input = test_cases[0]["stdin"]
            expected_output = test_cases[0]["expected_stdout"]
        else:
            expected_output = test_cases[0]["expected_stdout"]

    if is_cpp:
        is_boiler, boiler_verdict = _is_unmodified_boilerplate(request.code, request.language)
        if not is_boiler:
            docker_res = _execute_cpp_via_docker(
                request.code,
                [{"name": "Case 1", "stdin": stdin_input, "expected_stdout": expected_output}],
            )
            if docker_res is not None:
                return {
                    "verdict": docker_res["verdict"],
                    "actual_output": docker_res["actual_output"],
                    "expected_output": docker_res["expected_output"],
                    "stderr": docker_res["stderr"],
                    "duration_ms": docker_res["duration_ms"],
                    "execution_mode": "docker",
                }

    if not ALLOW_LOCAL_EXECUTION_FALLBACK:
        raise HTTPException(
            status_code=503,
            detail="Docker sandbox is unavailable and local host execution fallback is disabled.",
        )

    return _execute_code_single(request.language, request.code, stdin_input, expected_output)


@router.post("/analyze")
def analyze(request: AnalyzeRequest) -> dict[str, Any]:
    """Full analysis via Docker sandbox runner + Owen & Label-based RAG pipeline."""
    from app.services.localization import localize_errors
    from app.services.owen_rag_pipeline import run_owen_rag_analysis

    try:
        result = analyze_cpp(
            request.code,
            [test.model_dump() for test in request.test_cases],
        )
    except RunnerUnavailable as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except RunnerFailure as exc:
        raise HTTPException(status_code=502, detail=f"Sandbox execution failed: {exc}") from exc

    diagnostic = result.get("diagnostic", "")
    static_analysis = result.get("static_analysis", "")
    error_location = localize_errors(
        diagnostic,
        static_analysis,
        result.get("tests", []),
    )

    owen_rag = run_owen_rag_analysis(
        code=request.code,
        problem_id=request.problem_id or "",
        original_verdict=result.get("verdict", ""),
        compiler_diagnostics=diagnostic or static_analysis,
    )

    return {
        **result,
        "owen_rag": owen_rag,
        "error_localization": error_location,
    }


@router.post("/run")
def run_code(request: RunRequest) -> dict[str, Any]:
    """Run code in Docker sandbox (from app/main.py)."""
    try:
        return run_cpp(request.code, request.stdin)
    except RunnerUnavailable as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except RunnerFailure as exc:
        raise HTTPException(status_code=502, detail=f"Sandbox execution failed: {exc}") from exc
