import json
import os
import signal
import subprocess
import sys
import threading
import time
from typing import Any


def _compare_output(actual: str, expected: str) -> str:
    """Return ACCEPTED, PRESENTATION_ERROR, or WRONG_ANSWER."""
    if actual.split() != expected.split():
        return "WRONG_ANSWER"

    def normalized_lines(output: str) -> list[str]:
        normalized = output.replace("\r\n", "\n").replace("\r", "\n").strip()
        return [line.strip() for line in normalized.split("\n")] if normalized else []

    if normalized_lines(actual) == normalized_lines(expected):
        return "ACCEPTED"
    return "PRESENTATION_ERROR"


def _run_case_monitored(
    cmd: list[str],
    stdin_bytes: bytes,
    case_timeout: float,
    max_output: int,
    memory_limit_kb: int,
) -> dict[str, Any]:
    def _apply_limits() -> None:
        if memory_limit_kb > 0:
            try:
                import resource
                limit_bytes = memory_limit_kb * 1024
                resource.setrlimit(resource.RLIMIT_AS, (limit_bytes, limit_bytes))
            except (ImportError, ValueError, OSError):
                pass

    proc = subprocess.Popen(
        cmd,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        start_new_session=True,
        preexec_fn=_apply_limits if memory_limit_kb > 0 else None,
        bufsize=0,
    )

    out_chunks: list[bytes] = []
    err_chunks: list[bytes] = []
    out_total = [0]
    err_total = [0]
    out_exceeded = threading.Event()
    lock = threading.Lock()

    def _drain(stream: Any, chunks: list[bytes], counter: list[int]) -> None:
        if stream is None:
            return
        try:
            while True:
                data = stream.read(4096)
                if not data:
                    break
                with lock:
                    prev = counter[0]
                    counter[0] += len(data)
                    if prev < max_output:
                        chunks.append(data[: max_output - prev])
                    if out_total[0] + err_total[0] > max_output:
                        if not out_exceeded.is_set():
                            out_exceeded.set()
                            try:
                                os.killpg(proc.pid, signal.SIGKILL)
                            except ProcessLookupError:
                                pass
                        return
        except Exception:
            return
        finally:
            try:
                stream.close()
            except Exception:
                pass

    t_out = threading.Thread(target=_drain, args=(proc.stdout, out_chunks, out_total), daemon=True)
    t_err = threading.Thread(target=_drain, args=(proc.stderr, err_chunks, err_total), daemon=True)
    t_out.start()
    t_err.start()

    started = time.monotonic()
    timed_out = False
    try:
        if proc.stdin is not None:
            if stdin_bytes:
                try:
                    proc.stdin.write(stdin_bytes)
                except (BrokenPipeError, OSError):
                    pass
            try:
                proc.stdin.close()
            except OSError:
                pass
        proc.wait(timeout=case_timeout)
    except subprocess.TimeoutExpired:
        timed_out = True
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        try:
            proc.wait(timeout=2)
        except Exception:
            pass
    finally:
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        t_out.join(timeout=1.0)
        t_err.join(timeout=1.0)

    duration_ms = round((time.monotonic() - started) * 1000)
    output_size_bytes = out_total[0] + err_total[0]
    stdout = b"".join(out_chunks).decode("utf-8", errors="replace")
    stderr = b"".join(err_chunks).decode("utf-8", errors="replace")

    return {
        "timed_out": timed_out,
        "output_exceeded": out_exceeded.is_set(),
        "returncode": proc.returncode,
        "stdout": stdout,
        "stderr": stderr,
        "duration_ms": duration_ms,
        "output_size_bytes": output_size_bytes,
    }


def main() -> None:
    request = json.load(sys.stdin)
    source = request["source"]
    cases = request["test_cases"]
    case_timeout = float(request["case_timeout"])
    compile_timeout = float(request["compile_timeout"])
    max_output = int(request["max_output_bytes"])
    memory_limit_kb = int(request.get("memory_limit_kb") or 0)

    started = time.monotonic()
    compiled = subprocess.run(
        [
            "g++",
            "-std=c++17",
            "-O2",
            "-pipe",
            "-Wall",
            "-Wextra",
            "-Wpedantic",
            source,
            "-o",
            "/tmp/student_program",
        ],
        capture_output=True,
        timeout=compile_timeout,
        check=False,
    )
    if compiled.returncode:
        compiler_output = compiled.stderr or compiled.stdout
        emit(
            {
                "verdict": "COMPILE_ERROR",
                "diagnostic": compiler_output[-max_output:].decode("utf-8", errors="replace"),
                "tests": [],
                "duration_ms": round((time.monotonic() - started) * 1000),
            }
        )
        return

    results: list[dict[str, Any]] = []
    verdict = "ACCEPTED"
    diagnostic = ""
    static_analysis = compiled.stderr[-max_output:].decode("utf-8", errors="replace").strip()
    for index, case in enumerate(cases, start=1):
        res = _run_case_monitored(
            ["/tmp/student_program"],
            (case.get("stdin") or "").encode("utf-8"),
            case_timeout=case_timeout,
            max_output=max_output,
            memory_limit_kb=memory_limit_kb,
        )
        stdout = res["stdout"]
        stderr = res["stderr"]
        rc = res["returncode"]
        out_bytes = res["output_size_bytes"]

        if res["timed_out"]:
            results.append({
                "case": index,
                "status": "TIME_LIMIT_EXCEEDED",
                "termination_reason": "timeout",
                "duration_ms": res["duration_ms"],
                "output_size_bytes": out_bytes,
            })
            verdict = "TIME_LIMIT_EXCEEDED"
            diagnostic = f"Test case {index} exceeded the {case_timeout:g}s time limit"
            break
        if res["output_exceeded"]:
            results.append({
                "case": index,
                "status": "OUTPUT_LIMIT_EXCEEDED",
                "termination_reason": "output_limit",
                "duration_ms": res["duration_ms"],
                "output_size_bytes": out_bytes,
            })
            verdict = "OUTPUT_LIMIT_EXCEEDED"
            diagnostic = f"Test case {index} exceeded the {max_output} byte output limit"
            break
        if rc:
            lower_err = stderr.lower()
            is_oom = (
                rc in (-signal.SIGKILL, 137)
                or "std::bad_alloc" in lower_err
                or "cannot allocate memory" in lower_err
                or "memoryerror" in lower_err
            )
            status = "MEMORY_LIMIT_EXCEEDED" if is_oom and memory_limit_kb > 0 else "RUNTIME_ERROR"
            term_reason = "memory_limit_oom" if status == "MEMORY_LIMIT_EXCEEDED" else (
                f"signal_{abs(rc)}" if rc < 0 else "exit_nonzero"
            )
            results.append(
                {
                    "case": index,
                    "status": status,
                    "return_code": rc,
                    "termination_reason": term_reason,
                    "duration_ms": res["duration_ms"],
                    "output_size_bytes": out_bytes,
                    "stderr": stderr,
                    "stdout": stdout,
                }
            )
            verdict = status
            if status == "MEMORY_LIMIT_EXCEEDED":
                diagnostic = f"Test case {index} exceeded the {memory_limit_kb}KB memory limit"
            else:
                diagnostic = stderr or f"Program exited with status {rc} on test case {index}"
            break

        expected = case["expected_stdout"]
        output_verdict = _compare_output(stdout, expected)
        results.append(
            {
                "case": index,
                "status": "PASSED" if output_verdict == "ACCEPTED" else output_verdict,
                "termination_reason": "all_checks_passed" if output_verdict == "ACCEPTED" else (
                    "format_mismatch" if output_verdict == "PRESENTATION_ERROR" else "output_mismatch"
                ),
                "duration_ms": res["duration_ms"],
                "output_size_bytes": out_bytes,
                "stdout": stdout,
                "expected_stdout": expected,
            }
        )
        if output_verdict != "ACCEPTED":
            verdict = output_verdict
            diagnostic = f"Output did not match expected output on test case {index}"
            break

    emit(
        {
            "verdict": verdict,
            "diagnostic": diagnostic,
            "static_analysis": static_analysis,
            "tests": results,
            "duration_ms": round((time.monotonic() - started) * 1000),
        }
    )


def emit(value: dict[str, Any]) -> None:
    json.dump(value, sys.stdout, ensure_ascii=False)
    sys.stdout.write("\n")


if __name__ == "__main__":
    try:
        main()
    except subprocess.TimeoutExpired:
        emit({"verdict": "TIME_LIMIT_EXCEEDED", "diagnostic": "Compilation timed out", "tests": []})
    except (OSError, ValueError, KeyError, json.JSONDecodeError) as exc:
        print(f"Runner error: {exc}", file=sys.stderr)
        raise SystemExit(2) from exc
