"""
app/api/judge.py — Code execution endpoints.

Extracted from server.py. Preserves:
  POST /api/run  (single run & submit/run_all modes)

Also preserves from app/main.py:
  POST /analyze   (Docker sandbox runner)
  POST /run       (Docker sandbox run)
"""
from __future__ import annotations

import os
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path
from typing import Any, Optional

from fastapi import APIRouter, Depends, HTTPException

from app.api.security import require_internal_or_loopback

from app.config import ALLOW_LOCAL_EXECUTION_FALLBACK, CODE_NET_METADATA, MAX_OUTPUT_BYTES, TEMP_DIR
from app.schemas.schemas import AnalyzeRequest, ApiRunRequest, RunRequest
from app.services.judge_verdict import (
    VERDICT_DISPLAY_MAP,
    VERDICT_SOURCE_MAP,
    check_output,
    resolve_termination_verdict,
)
from app.services.problem_constraints import (
    DEFAULT_MEMORY_LIMIT_KB,
    DEFAULT_TIME_LIMIT_MS,
    resolve_problem_limits,
)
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


def _compare_output(actual: str, expected: str, *, mode: str = "token") -> str:
    """Compare output using the deterministic Output Checker engine."""
    res = check_output(actual, expected, mode=mode)  # type: ignore[arg-type]
    return VERDICT_DISPLAY_MAP.get(res.verdict, "Wrong Answer")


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


def _kill_process_tree(proc: subprocess.Popen[str]) -> None:
    """Terminate a process and all its children safely on Windows and POSIX."""
    try:
        if os.name == "nt":
            subprocess.run(
                ["taskkill", "/F", "/T", "/PID", str(proc.pid)],
                capture_output=True,
                timeout=3,
                check=False,
            )
        else:
            os.killpg(proc.pid, signal.SIGKILL)
    except Exception:
        try:
            proc.kill()
        except Exception:
            pass


def _get_process_memory_bytes_win32(pid: int) -> int:
    """Return live WorkingSetSize (bytes) for pid on Windows using ctypes."""
    if os.name != "nt":
        return 0
    try:
        import ctypes
        from ctypes import wintypes

        class PROCESS_MEMORY_COUNTERS(ctypes.Structure):
            _fields_ = [
                ("cb", wintypes.DWORD),
                ("PageFaultCount", wintypes.DWORD),
                ("PeakWorkingSetSize", ctypes.c_size_t),
                ("WorkingSetSize", ctypes.c_size_t),
                ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                ("PagefileUsage", ctypes.c_size_t),
                ("PeakPagefileUsage", ctypes.c_size_t),
            ]

        PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
        PROCESS_VM_READ = 0x0010
        handle = ctypes.windll.kernel32.OpenProcess(
            PROCESS_QUERY_LIMITED_INFORMATION | PROCESS_VM_READ, False, int(pid)
        )
        if not handle:
            return 0
        try:
            counters = PROCESS_MEMORY_COUNTERS()
            counters.cb = ctypes.sizeof(PROCESS_MEMORY_COUNTERS)
            ok = ctypes.windll.psapi.GetProcessMemoryInfo(
                handle, ctypes.byref(counters), counters.cb
            )
            if ok:
                return int(max(counters.WorkingSetSize, counters.PeakWorkingSetSize))
            return 0
        finally:
            ctypes.windll.kernel32.CloseHandle(handle)
    except Exception:
        return 0


def _attach_windows_job_memory_limit(pid: int, limit_bytes: int) -> int | None:
    """
    Attach a Windows Job Object with JOB_OBJECT_LIMIT_PROCESS_MEMORY to pid so the
    OS kernel enforces the hard memory cap immediately (even for <1ms allocations).
    Returns the Job handle (must be closed after process exit) or None on failure.
    """
    if os.name != "nt":
        return None
    try:
        import ctypes
        from ctypes import wintypes

        JOB_OBJECT_LIMIT_PROCESS_MEMORY = 0x00000100
        JOB_OBJECT_LIMIT_JOB_MEMORY = 0x00000200
        JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE = 0x00002000
        JobObjectExtendedLimitInformation = 9
        PROCESS_SET_QUOTA = 0x0100
        PROCESS_TERMINATE = 0x0001

        class IO_COUNTERS(ctypes.Structure):
            _fields_ = [
                ("ReadOperationCount", ctypes.c_uint64),
                ("WriteOperationCount", ctypes.c_uint64),
                ("OtherOperationCount", ctypes.c_uint64),
                ("ReadTransferCount", ctypes.c_uint64),
                ("WriteTransferCount", ctypes.c_uint64),
                ("OtherTransferCount", ctypes.c_uint64),
            ]

        class JOBOBJECT_BASIC_LIMIT_INFORMATION(ctypes.Structure):
            _fields_ = [
                ("PerProcessUserTimeLimit", ctypes.c_int64),
                ("PerJobUserTimeLimit", ctypes.c_int64),
                ("LimitFlags", wintypes.DWORD),
                ("MinimumWorkingSetSize", ctypes.c_size_t),
                ("MaximumWorkingSetSize", ctypes.c_size_t),
                ("ActiveProcessLimit", wintypes.DWORD),
                ("Affinity", ctypes.c_size_t),
                ("PriorityClass", wintypes.DWORD),
                ("SchedulingClass", wintypes.DWORD),
            ]

        class JOBOBJECT_EXTENDED_LIMIT_INFORMATION(ctypes.Structure):
            _fields_ = [
                ("BasicLimitInformation", JOBOBJECT_BASIC_LIMIT_INFORMATION),
                ("IoInfo", IO_COUNTERS),
                ("ProcessMemoryLimit", ctypes.c_size_t),
                ("JobMemoryLimit", ctypes.c_size_t),
                ("PeakProcessMemoryUsed", ctypes.c_size_t),
                ("PeakJobMemoryUsed", ctypes.c_size_t),
            ]

        kernel32 = ctypes.windll.kernel32
        kernel32.CreateJobObjectW.restype = wintypes.HANDLE
        kernel32.CreateJobObjectW.argtypes = [ctypes.c_void_p, wintypes.LPCWSTR]
        kernel32.SetInformationJobObject.restype = wintypes.BOOL
        kernel32.SetInformationJobObject.argtypes = [wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD]
        kernel32.OpenProcess.restype = wintypes.HANDLE
        kernel32.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
        kernel32.AssignProcessToJobObject.restype = wintypes.BOOL
        kernel32.AssignProcessToJobObject.argtypes = [wintypes.HANDLE, wintypes.HANDLE]
        kernel32.CloseHandle.restype = wintypes.BOOL
        kernel32.CloseHandle.argtypes = [wintypes.HANDLE]

        job = kernel32.CreateJobObjectW(None, None)
        if not job:
            return None

        info = JOBOBJECT_EXTENDED_LIMIT_INFORMATION()
        info.BasicLimitInformation.LimitFlags = (
            JOB_OBJECT_LIMIT_PROCESS_MEMORY
            | JOB_OBJECT_LIMIT_JOB_MEMORY
            | JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
        )
        info.ProcessMemoryLimit = int(limit_bytes)
        info.JobMemoryLimit = int(limit_bytes)

        if not kernel32.SetInformationJobObject(
            job,
            JobObjectExtendedLimitInformation,
            ctypes.byref(info),
            ctypes.sizeof(info),
        ):
            kernel32.CloseHandle(job)
            return None

        proc_handle = kernel32.OpenProcess(PROCESS_SET_QUOTA | PROCESS_TERMINATE, False, int(pid))
        if not proc_handle:
            kernel32.CloseHandle(job)
            return None
        try:
            if not kernel32.AssignProcessToJobObject(job, proc_handle):
                kernel32.CloseHandle(job)
                return None
        finally:
            kernel32.CloseHandle(proc_handle)
        return int(job)
    except Exception:
        return None


def _close_windows_job(job_handle: int | None) -> None:
    if os.name != "nt" or not job_handle:
        return
    try:
        import ctypes
        from ctypes import wintypes

        kernel32 = ctypes.windll.kernel32
        kernel32.CloseHandle.restype = wintypes.BOOL
        kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
        kernel32.CloseHandle(wintypes.HANDLE(job_handle))
    except Exception:
        pass


def _get_windows_job_peak_memory_bytes(job_handle: int | None) -> int:
    if os.name != "nt" or not job_handle:
        return 0
    try:
        import ctypes
        from ctypes import wintypes

        JobObjectExtendedLimitInformation = 9

        class IO_COUNTERS(ctypes.Structure):
            _fields_ = [
                ("ReadOperationCount", ctypes.c_uint64),
                ("WriteOperationCount", ctypes.c_uint64),
                ("OtherOperationCount", ctypes.c_uint64),
                ("ReadTransferCount", ctypes.c_uint64),
                ("WriteTransferCount", ctypes.c_uint64),
                ("OtherTransferCount", ctypes.c_uint64),
            ]

        class JOBOBJECT_BASIC_LIMIT_INFORMATION(ctypes.Structure):
            _fields_ = [
                ("PerProcessUserTimeLimit", ctypes.c_int64),
                ("PerJobUserTimeLimit", ctypes.c_int64),
                ("LimitFlags", wintypes.DWORD),
                ("MinimumWorkingSetSize", ctypes.c_size_t),
                ("MaximumWorkingSetSize", ctypes.c_size_t),
                ("ActiveProcessLimit", wintypes.DWORD),
                ("Affinity", ctypes.c_size_t),
                ("PriorityClass", wintypes.DWORD),
                ("SchedulingClass", wintypes.DWORD),
            ]

        class JOBOBJECT_EXTENDED_LIMIT_INFORMATION(ctypes.Structure):
            _fields_ = [
                ("BasicLimitInformation", JOBOBJECT_BASIC_LIMIT_INFORMATION),
                ("IoInfo", IO_COUNTERS),
                ("ProcessMemoryLimit", ctypes.c_size_t),
                ("JobMemoryLimit", ctypes.c_size_t),
                ("PeakProcessMemoryUsed", ctypes.c_size_t),
                ("PeakJobMemoryUsed", ctypes.c_size_t),
            ]

        kernel32 = ctypes.windll.kernel32
        info = JOBOBJECT_EXTENDED_LIMIT_INFORMATION()
        ret_len = wintypes.DWORD(0)
        ok = kernel32.QueryInformationJobObject(
            wintypes.HANDLE(job_handle),
            JobObjectExtendedLimitInformation,
            ctypes.byref(info),
            ctypes.sizeof(info),
            ctypes.byref(ret_len),
        )
        if ok:
            return int(max(info.PeakProcessMemoryUsed, info.PeakJobMemoryUsed))
        return 0
    except Exception:
        return 0


def _run_process_with_limits(
    command: list[str],
    stdin_content: str,
    *,
    time_limit_ms: int,
    memory_limit_kb: int,
    max_output_bytes: int | None = None,
) -> dict[str, Any]:
    """
    Execute a compiled binary or script enforcing time_limit_ms, memory_limit_kb,
    and max_output_bytes simultaneously with live monitoring and process-tree cleanup.
    Distinguishes TLE, MLE, OLE, Runtime Error, and Internal Error via event priority.
    """
    timeout_sec = max(0.05, float(time_limit_ms) / 1000.0)
    limit_bytes = max(1024, int(memory_limit_kb)) * 1024
    eff_max_output = max(1024, int(max_output_bytes if max_output_bytes is not None else MAX_OUTPUT_BYTES))

    popen_kwargs: dict[str, Any] = {
        "stdin": subprocess.PIPE,
        "stdout": subprocess.PIPE,
        "stderr": subprocess.PIPE,
        "text": False,
        "bufsize": 0,
    }
    if os.name == "nt":
        popen_kwargs["creationflags"] = getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
    else:
        popen_kwargs["start_new_session"] = True

        def _preexec() -> None:
            try:
                import resource
                resource.setrlimit(resource.RLIMIT_AS, (limit_bytes, limit_bytes))
            except (ImportError, ValueError, OSError):
                pass

        popen_kwargs["preexec_fn"] = _preexec

    exec_start = time.monotonic()
    proc = subprocess.Popen(command, **popen_kwargs)
    job_handle = _attach_windows_job_memory_limit(proc.pid, limit_bytes) if os.name == "nt" else None

    stop_monitor = threading.Event()
    mem_exceeded = threading.Event()
    out_exceeded = threading.Event()
    peak_mem_bytes = [0]

    stdout_chunks: list[bytes] = []
    stderr_chunks: list[bytes] = []
    stdout_bytes = [0]
    stderr_bytes = [0]
    output_lock = threading.Lock()

    def _read_stream(stream: Any, chunks: list[bytes], counter: list[int], is_stdout: bool) -> None:
        if stream is None:
            return
        try:
            while True:
                data = stream.read(4096)
                if not data:
                    break
                hit_limit = False
                with output_lock:
                    prev = counter[0]
                    counter[0] += len(data)
                    total_now = stdout_bytes[0] + stderr_bytes[0]
                    if prev < eff_max_output:
                        chunks.append(data[: eff_max_output - prev])
                    if total_now > eff_max_output:
                        if not out_exceeded.is_set():
                            out_exceeded.set()
                            hit_limit = True
                if hit_limit:
                    try:
                        proc.kill()
                    except Exception:
                        pass
                    _kill_process_tree(proc)
                    return
        except Exception:
            return
        finally:
            try:
                stream.close()
            except Exception:
                pass

    def _monitor_memory() -> None:
        while not stop_monitor.is_set() and proc.poll() is None:
            rss = _get_process_memory_bytes_win32(proc.pid)
            job_peak = _get_windows_job_peak_memory_bytes(job_handle)
            observed = max(rss, job_peak)
            if observed > peak_mem_bytes[0]:
                peak_mem_bytes[0] = observed
            if observed > limit_bytes:
                mem_exceeded.set()
                _kill_process_tree(proc)
                return
            stop_monitor.wait(0.01)

    t_out = threading.Thread(target=_read_stream, args=(proc.stdout, stdout_chunks, stdout_bytes, True), daemon=True)
    t_err = threading.Thread(target=_read_stream, args=(proc.stderr, stderr_chunks, stderr_bytes, False), daemon=True)
    t_out.start()
    t_err.start()

    monitor_thread: threading.Thread | None = None
    if os.name == "nt":
        monitor_thread = threading.Thread(target=_monitor_memory, daemon=True)
        monitor_thread.start()

    timed_out = False
    try:
        if proc.stdin is not None:
            if stdin_content:
                try:
                    proc.stdin.write(stdin_content.encode("utf-8"))
                except (BrokenPipeError, OSError):
                    pass
            try:
                proc.stdin.close()
            except OSError:
                pass
        proc.wait(timeout=timeout_sec)
    except subprocess.TimeoutExpired:
        timed_out = True
        try:
            proc.kill()
        except Exception:
            pass
        try:
            proc.wait(timeout=1.5)
        except Exception:
            _kill_process_tree(proc)
    finally:
        stop_monitor.set()
        if monitor_thread is not None:
            monitor_thread.join(timeout=0.5)
        if os.name == "nt":
            job_peak = _get_windows_job_peak_memory_bytes(job_handle)
            if job_peak > peak_mem_bytes[0]:
                peak_mem_bytes[0] = job_peak
        if proc.poll() is None:
            _kill_process_tree(proc)
        t_out.join(timeout=1.0)
        t_err.join(timeout=1.0)
        _close_windows_job(job_handle)

    duration_ms = round((time.monotonic() - exec_start) * 1000)
    peak_memory_kb = peak_mem_bytes[0] // 1024
    output_size_bytes = stdout_bytes[0] + stderr_bytes[0]

    stdout_str = b"".join(stdout_chunks).decode("utf-8", errors="replace")
    stderr_str = b"".join(stderr_chunks).decode("utf-8", errors="replace")[-4000:]
    rc = proc.returncode
    sig_num = abs(rc) if (os.name != "nt" and rc is not None and rc < 0) else None

    if timed_out or mem_exceeded.is_set() or out_exceeded.is_set() or (rc is not None and rc != 0):
        canonical, term_reason, v_source = resolve_termination_verdict(
            timed_out=timed_out,
            memory_exceeded=mem_exceeded.is_set(),
            output_exceeded=out_exceeded.is_set(),
            returncode=rc,
            stderr=stderr_str,
            signal_num=sig_num,
            memory_limit_kb=memory_limit_kb,
            os_name=os.name,
        )
        display_status = VERDICT_DISPLAY_MAP.get(canonical, "Runtime Error")
        if canonical == "output_limit_exceeded":
            err_msg = f"Output Limit Exceeded: Process produced {output_size_bytes} bytes (limit {eff_max_output} bytes)."
            out_val = ""
        elif canonical == "memory_limit_exceeded":
            err_msg = f"Memory Limit Exceeded: Process exceeded {memory_limit_kb} KB (peak {peak_memory_kb} KB)."
            out_val = ""
        elif canonical == "time_limit_exceeded":
            err_msg = f"Time Limit Exceeded: Process exceeded {timeout_sec:g}s ({time_limit_ms} ms)."
            out_val = ""
        else:
            err_msg = stderr_str
            out_val = stdout_str
        return {
            "status": display_status,
            "canonical_status": canonical,
            "verdict_source": v_source,
            "termination_reason": term_reason,
            "stdout": out_val,
            "stderr": err_msg,
            "duration_ms": max(duration_ms, time_limit_ms) if timed_out else duration_ms,
            "peak_memory_kb": peak_memory_kb,
            "output_size_bytes": output_size_bytes,
            "returncode": rc if rc is not None else -1,
            "signal": sig_num,
        }

    return {
        "status": "OK",
        "canonical_status": "ok",
        "verdict_source": "runtime_monitor",
        "termination_reason": "exit_zero",
        "stdout": stdout_str,
        "stderr": stderr_str,
        "duration_ms": duration_ms,
        "peak_memory_kb": peak_memory_kb,
        "output_size_bytes": output_size_bytes,
        "returncode": 0,
        "signal": None,
    }


def _execute_code_single(
    language: str,
    code: str,
    stdin_content: str,
    expected_output: str,
    *,
    time_limit_ms: int = DEFAULT_TIME_LIMIT_MS,
    memory_limit_kb: int = DEFAULT_MEMORY_LIMIT_KB,
    limits_source: str = "fallback",
) -> dict[str, Any]:
    """Compile (if C++) and execute code enforcing per-problem time_limit_ms and memory_limit_kb."""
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
                    "verdict": "Internal Error",
                    "actual_output": "",
                    "expected_output": _normalize_output(expected_output),
                    "stderr": "g++ compiler not found in system PATH.",
                    "duration_ms": 0,
                    "compile_time_ms": 0,
                    "exit_code": -1,
                    "termination_reason": "compiler_not_found",
                    "verdict_source": "internal_error",
                    "judge_status": "internal_error",
                    "runner_status": "error",
                }
            source_file = temp / "main.cpp"
            exe_file = temp / "main.exe"
            source_file.write_text(code, encoding="utf-8")

            compile_started = time.monotonic()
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
                    "verdict": "Internal Error",
                    "actual_output": "",
                    "expected_output": _normalize_output(expected_output),
                    "stderr": f"Compilation timed out (system timeout): {exc}",
                    "duration_ms": 0,
                    "compile_time_ms": round((time.monotonic() - compile_started) * 1000),
                    "exit_code": -1,
                    "termination_reason": "compiler_timeout",
                    "verdict_source": "internal_error",
                    "judge_status": "internal_error",
                    "runner_status": "error",
                }
            except OSError as exc:
                return {
                    "verdict": "Internal Error",
                    "actual_output": "",
                    "expected_output": _normalize_output(expected_output),
                    "stderr": f"Compiler environment error: {exc}",
                    "duration_ms": 0,
                    "compile_time_ms": round((time.monotonic() - compile_started) * 1000),
                    "exit_code": -1,
                    "termination_reason": "compiler_environment_error",
                    "verdict_source": "internal_error",
                    "judge_status": "internal_error",
                    "runner_status": "error",
                }

            compile_time_ms = round((time.monotonic() - compile_started) * 1000)
            if compile_result.returncode != 0:
                return {
                    "verdict": "Compilation Error",
                    "actual_output": "",
                    "expected_output": _normalize_output(expected_output),
                    "stderr": compile_result.stderr[-4000:],
                    "duration_ms": 0,
                    "compile_time_ms": compile_time_ms,
                    "exit_code": compile_result.returncode,
                    "termination_reason": "compiler_error",
                    "verdict_source": "compiler",
                    "judge_status": "completed",
                    "runner_status": "skipped",
                }
            command = [str(exe_file)]
        else:
            compile_time_ms = 0
            source_file = temp / "main.py"
            source_file.write_text(code, encoding="utf-8")
            command = [sys.executable, str(source_file)]

        try:
            exec_res = _run_process_with_limits(
                command,
                stdin_content,
                time_limit_ms=time_limit_ms,
                memory_limit_kb=memory_limit_kb,
            )
        except Exception as exc:
            return {
                "verdict": "Internal Error",
                "actual_output": "",
                "expected_output": _normalize_output(expected_output),
                "stderr": f"Runner internal error: {exc}",
                "duration_ms": 0,
                "compile_time_ms": compile_time_ms,
                "exit_code": -1,
                "termination_reason": "runner_internal_error",
                "verdict_source": "internal_error",
                "judge_status": "internal_error",
                "runner_status": "error",
                "time_limit_ms": time_limit_ms,
                "memory_limit_kb": memory_limit_kb,
                "limits_source": limits_source,
            }

    actual_norm = _normalize_output(exec_res["stdout"])
    expected_norm = _normalize_output(expected_output)

    if exec_res["status"] != "OK":
        verdict = exec_res["status"]
        v_source = exec_res.get("verdict_source", "runtime_monitor")
        term_reason = exec_res.get("termination_reason", "runtime_error")
    else:
        chk = check_output(exec_res["stdout"], expected_output, mode="token")
        verdict = VERDICT_DISPLAY_MAP.get(chk.verdict, "Wrong Answer")
        v_source = VERDICT_SOURCE_MAP.get(chk.verdict, "output_checker")
        term_reason = "all_checks_passed" if chk.verdict == "accepted" else (
            "format_mismatch" if chk.verdict == "presentation_error" else "output_mismatch"
        )

    return {
        "verdict": verdict,
        "actual_output": actual_norm,
        "expected_output": expected_norm,
        "stderr": exec_res["stderr"],
        "duration_ms": exec_res["duration_ms"],
        "compile_time_ms": compile_time_ms,
        "peak_memory_kb": exec_res["peak_memory_kb"],
        "output_size_bytes": exec_res.get("output_size_bytes", 0),
        "exit_code": exec_res.get("returncode", 0),
        "signal": exec_res.get("signal"),
        "termination_reason": term_reason,
        "verdict_source": v_source,
        "judge_status": "completed",
        "runner_status": "ok",
        "time_limit_ms": time_limit_ms,
        "memory_limit_kb": memory_limit_kb,
        "limits_source": limits_source,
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
    "MEMORY_LIMIT_EXCEEDED": "Memory Limit Exceeded",
    "OUTPUT_LIMIT_EXCEEDED": "Output Limit Exceeded",
    "INTERNAL_ERROR": "Internal Error",
}


def _execute_cpp_via_docker(
    code: str,
    test_cases: list[dict[str, str]],
    *,
    time_limit_ms: int = DEFAULT_TIME_LIMIT_MS,
    memory_limit_kb: int = DEFAULT_MEMORY_LIMIT_KB,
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
        raw = analyze_cpp(
            code,
            docker_cases,
            time_limit_ms=time_limit_ms,
            memory_limit_kb=memory_limit_kb,
        )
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
    *,
    time_limit_ms: int = DEFAULT_TIME_LIMIT_MS,
    memory_limit_kb: int = DEFAULT_MEMORY_LIMIT_KB,
    limits_source: str = "fallback",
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
    compile_time_ms = 0
    with tempfile.TemporaryDirectory(prefix="runner_codenet_", dir=str(TEMP_DIR), ignore_cleanup_errors=True) as temp_dir:
        temp = Path(temp_dir)
        if lang in {"cpp", "c++", "c"}:
            compiler = shutil.which("g++")
            if not compiler:
                return {
                    "verdict": "Internal Error",
                    "actual_output": "",
                    "expected_output": "",
                    "failing_input": "",
                    "stderr": "g++ compiler not found in system PATH.",
                    "duration_ms": 0,
                    "compile_time_ms": 0,
                    "exit_code": -1,
                    "termination_reason": "compiler_not_found",
                    "verdict_source": "internal_error",
                    "judge_status": "internal_error",
                    "runner_status": "error",
                    "tests": [],
                    "passed_count": 0,
                    "total_count": len(test_cases),
                    "execution_mode": "local_fallback",
                }
            source_file = temp / "main.cpp"
            exe_file = temp / "main.exe"
            source_file.write_text(code, encoding="utf-8")
            compile_started = time.monotonic()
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
                    "verdict": "Internal Error",
                    "actual_output": "",
                    "expected_output": "",
                    "failing_input": "",
                    "stderr": f"Compilation timed out (system timeout): {exc}",
                    "duration_ms": 0,
                    "compile_time_ms": round((time.monotonic() - compile_started) * 1000),
                    "exit_code": -1,
                    "termination_reason": "compiler_timeout",
                    "verdict_source": "internal_error",
                    "judge_status": "internal_error",
                    "runner_status": "error",
                    "tests": [],
                    "passed_count": 0,
                    "total_count": len(test_cases),
                    "execution_mode": "local_fallback",
                }
            except OSError as exc:
                return {
                    "verdict": "Internal Error",
                    "actual_output": "",
                    "expected_output": "",
                    "failing_input": "",
                    "stderr": f"Compiler environment error: {exc}",
                    "duration_ms": 0,
                    "compile_time_ms": round((time.monotonic() - compile_started) * 1000),
                    "exit_code": -1,
                    "termination_reason": "compiler_environment_error",
                    "verdict_source": "internal_error",
                    "judge_status": "internal_error",
                    "runner_status": "error",
                    "tests": [],
                    "passed_count": 0,
                    "total_count": len(test_cases),
                    "execution_mode": "local_fallback",
                }
            compile_time_ms = round((time.monotonic() - compile_started) * 1000)
            if compile_result.returncode != 0:
                return {
                    "verdict": "Compilation Error",
                    "actual_output": "",
                    "expected_output": "",
                    "failing_input": "",
                    "stderr": compile_result.stderr[-4000:],
                    "duration_ms": 0,
                    "compile_time_ms": compile_time_ms,
                    "exit_code": compile_result.returncode,
                    "termination_reason": "compiler_error",
                    "verdict_source": "compiler",
                    "judge_status": "completed",
                    "runner_status": "skipped",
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
        overall_source = "judge"
        overall_term_reason = "all_checks_passed"
        overall_exit_code = 0
        overall_signal: int | None = None
        total_duration = 0
        peak_memory_kb = 0
        max_output_seen = 0
        tests_summary: list[dict[str, Any]] = []
        failing_case: Optional[dict[str, Any]] = None
        runner_failed = False

        for idx, case in enumerate(test_cases, start=1):
            expected_norm = _normalize_output(case["expected_stdout"])
            try:
                exec_res = _run_process_with_limits(
                    command,
                    case["stdin"],
                    time_limit_ms=time_limit_ms,
                    memory_limit_kb=memory_limit_kb,
                )
                duration_ms = exec_res["duration_ms"]
                peak_memory_kb = max(peak_memory_kb, exec_res["peak_memory_kb"])
                case_out_bytes = int(exec_res.get("output_size_bytes", 0))
                max_output_seen = max(max_output_seen, case_out_bytes)
                actual_norm = _normalize_output(exec_res["stdout"])
                stderr_val = exec_res["stderr"]
                case_exit = int(exec_res.get("returncode", 0))
                case_sig = exec_res.get("signal")
                if exec_res["status"] != "OK":
                    case_verdict = exec_res["status"]
                    case_source = exec_res.get("verdict_source", "runtime_monitor")
                    case_reason = exec_res.get("termination_reason", "runtime_error")
                else:
                    chk = check_output(exec_res["stdout"], case["expected_stdout"], mode="token")
                    case_verdict = VERDICT_DISPLAY_MAP.get(chk.verdict, "Wrong Answer")
                    case_source = VERDICT_SOURCE_MAP.get(chk.verdict, "output_checker")
                    case_reason = "all_checks_passed" if chk.verdict == "accepted" else (
                        "format_mismatch" if chk.verdict == "presentation_error" else "output_mismatch"
                    )
            except Exception as exc:
                duration_ms = 0
                case_out_bytes = 0
                actual_norm = ""
                stderr_val = f"Runner internal error: {exc}"
                case_verdict = "Internal Error"
                case_source = "internal_error"
                case_reason = "runner_internal_error"
                case_exit = -1
                case_sig = None
                runner_failed = True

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
                "output_size_bytes": case_out_bytes,
                "exit_code": case_exit,
                "termination_reason": case_reason,
            })
            if case_verdict != "Accepted" and overall_verdict == "Accepted":
                overall_verdict = case_verdict
                overall_source = case_source
                overall_term_reason = case_reason
                overall_exit_code = case_exit
                overall_signal = case_sig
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
        "compile_time_ms": compile_time_ms,
        "peak_memory_kb": peak_memory_kb,
        "output_size_bytes": max_output_seen,
        "exit_code": overall_exit_code,
        "signal": overall_signal,
        "termination_reason": overall_term_reason,
        "verdict_source": overall_source,
        "judge_status": "internal_error" if runner_failed else "completed",
        "runner_status": "error" if runner_failed else "ok",
        "time_limit_ms": time_limit_ms,
        "memory_limit_kb": memory_limit_kb,
        "limits_source": limits_source,
        "tests": tests_summary,
        "passed_count": sum(1 for t in tests_summary if t["status"] == "PASSED"),
        "total_count": len(tests_summary),
        "execution_mode": "local_fallback",
    }


@router.post("/api/run", dependencies=[Depends(require_internal_or_loopback)])
def api_run(request: ApiRunRequest) -> dict[str, Any]:
    """
    Execute user code against test cases (single run or run_all/submit mode).
    Uses Docker sandbox for C/C++ when available, falling back to single-compile
    local execution when Docker is unavailable.
    """
    lang = request.language.lower()
    is_cpp = lang in {"cpp", "c++", "c"}
    limits = resolve_problem_limits(
        request.problem_id,
        metadata_dir=CODE_NET_METADATA,
        override_time_limit_ms=request.time_limit_ms,
        override_memory_limit_kb=request.memory_limit_kb,
    )
    eff_tl_ms = int(limits["time_limit_ms"])
    eff_ml_kb = int(limits["memory_limit_kb"])
    eff_src = str(limits["source"])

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

        docker_res = (
            _execute_cpp_via_docker(
                request.code,
                test_cases,
                time_limit_ms=eff_tl_ms,
                memory_limit_kb=eff_ml_kb,
            )
            if is_cpp
            else None
        )
        if docker_res is not None:
            result = docker_res
        elif not ALLOW_LOCAL_EXECUTION_FALLBACK:
            raise HTTPException(
                status_code=503,
                detail="Docker sandbox is unavailable and local host execution fallback is disabled.",
            )
        else:
            result = _execute_batch_local(
                request.language,
                request.code,
                test_cases,
                time_limit_ms=eff_tl_ms,
                memory_limit_kb=eff_ml_kb,
                limits_source=eff_src,
            )
        result["test_case_source"] = resolution.source
        result.setdefault("time_limit_ms", eff_tl_ms)
        result.setdefault("memory_limit_kb", eff_ml_kb)
        result.setdefault("limits_source", eff_src)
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
                time_limit_ms=eff_tl_ms,
                memory_limit_kb=eff_ml_kb,
            )
            if docker_res is not None:
                return {
                    "verdict": docker_res["verdict"],
                    "actual_output": docker_res["actual_output"],
                    "expected_output": docker_res["expected_output"],
                    "stderr": docker_res["stderr"],
                    "duration_ms": docker_res["duration_ms"],
                    "time_limit_ms": eff_tl_ms,
                    "memory_limit_kb": eff_ml_kb,
                    "limits_source": eff_src,
                    "execution_mode": "docker",
                }

    if not ALLOW_LOCAL_EXECUTION_FALLBACK:
        raise HTTPException(
            status_code=503,
            detail="Docker sandbox is unavailable and local host execution fallback is disabled.",
        )

    return _execute_code_single(
        request.language,
        request.code,
        stdin_input,
        expected_output,
        time_limit_ms=eff_tl_ms,
        memory_limit_kb=eff_ml_kb,
        limits_source=eff_src,
    )


@router.post("/analyze", dependencies=[Depends(require_internal_or_loopback)])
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


@router.post("/run", dependencies=[Depends(require_internal_or_loopback)])
def run_code(request: RunRequest) -> dict[str, Any]:
    """Run code in Docker sandbox (from app/main.py)."""
    try:
        return run_cpp(request.code, request.stdin)
    except RunnerUnavailable as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except RunnerFailure as exc:
        raise HTTPException(status_code=502, detail=f"Sandbox execution failed: {exc}") from exc
