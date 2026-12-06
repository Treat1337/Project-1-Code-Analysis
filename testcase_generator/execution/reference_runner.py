from __future__ import annotations

import shutil
import subprocess
import tempfile
import uuid
from pathlib import Path
from typing import Any

from testcase_generator.config import (
    CASE_TIMEOUT_SECONDS,
    COMPILE_TIMEOUT_SECONDS,
    MAX_INPUT_BYTES,
    MAX_OUTPUT_BYTES,
    RUNNER_IMAGE,
)


class ReferenceRunError(RuntimeError):
    pass


def _remove_timed_out_container(docker: str, container_name: str) -> str | None:
    try:
        result = subprocess.run(
            [docker, "rm", "-f", container_name],
            capture_output=True,
            timeout=60,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        return str(exc)

    if result.returncode:
        diagnostic = (result.stderr or result.stdout).decode("utf-8", errors="replace").strip()
        if "no such container" not in diagnostic.lower():
            return diagnostic or f"docker rm exited with status {result.returncode}"
    return None


def docker_available() -> tuple[bool, str]:
    docker = shutil.which("docker")
    if docker is None:
        return False, "Docker CLI is not installed"
    try:
        result = subprocess.run(
            [docker, "image", "inspect", RUNNER_IMAGE],
            capture_output=True,
            timeout=5,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        return False, f"Docker unavailable: {exc}"
    if result.returncode:
        return False, f"Docker image '{RUNNER_IMAGE}' is unavailable"
    return True, docker


def compile_reference(code: str, submission_id: str) -> tuple[bool, str, str]:
    available, value = docker_available()
    if not available:
        return False, "", value
    docker = value
    temp_dir_name = tempfile.mkdtemp(prefix=f"testcase-{submission_id}-")
    path = Path(temp_dir_name)
    source = path / "main.cpp"
    source.write_text(code, encoding="utf-8")
    container_name = f"testcase-compile-{uuid.uuid4().hex}"

    command = [
        docker,
        "run",
        "--rm",
        "--name",
        container_name,
        "--entrypoint",
        "sh",
        "--network=none",
        "--read-only",
        "--tmpfs=/tmp:rw,nosuid,nodev,exec,size=64m",
        "--workdir=/tmp",
        "--cap-drop=ALL",
        "--security-opt=no-new-privileges",
        "--pids-limit=64",
        "--memory=512m",
        "--memory-swap=512m",
        "--cpus=0.5",
        "--mount",
        f"type=bind,source={path},target=/work",
        RUNNER_IMAGE,
        "-c",
        "g++ -std=c++17 -O2 -pipe /work/main.cpp -o /work/reference",
    ]
    try:
        result = subprocess.run(
            command,
            capture_output=True,
            timeout=COMPILE_TIMEOUT_SECONDS,
            check=False,
        )
    except subprocess.TimeoutExpired:
        cleanup_error = _remove_timed_out_container(docker, container_name)
        shutil.rmtree(path, ignore_errors=True)
        diagnostic = "compile timeout"
        if cleanup_error:
            diagnostic += f"; failed to stop container {container_name}: {cleanup_error}"
        return False, "", diagnostic
    except OSError as exc:
        shutil.rmtree(path, ignore_errors=True)
        return False, "", str(exc)

    if result.returncode:
        diagnostic = (result.stderr or result.stdout).decode("utf-8", errors="replace").strip()
        shutil.rmtree(path, ignore_errors=True)
        return False, "", diagnostic[-4000:]
    return True, temp_dir_name, ""


def run_compiled_reference(temp_dir_name: str, stdin: str) -> dict[str, Any]:
    available, value = docker_available()
    if not available:
        raise ReferenceRunError(value)
    docker = value
    input_bytes = stdin.encode("utf-8")
    if len(input_bytes) > MAX_INPUT_BYTES:
        raise ReferenceRunError("Input exceeds configured size limit")
    path = Path(temp_dir_name)
    if not (path / "reference").is_file():
        raise ReferenceRunError("Compiled reference binary is missing")
    container_name = f"testcase-run-{uuid.uuid4().hex}"

    command = [
        docker,
        "run",
        "--rm",
        "--name",
        container_name,
        "-i",
        "--entrypoint",
        "/work/reference",
        "--network=none",
        "--read-only",
        "--cap-drop=ALL",
        "--security-opt=no-new-privileges",
        "--pids-limit=64",
        "--memory=512m",
        "--memory-swap=512m",
        "--cpus=0.5",
        "--tmpfs=/tmp:rw,nosuid,nodev,exec,size=64m",
        "--mount",
        f"type=bind,source={path},target=/work,readonly",
        RUNNER_IMAGE,
        "/work/reference",
    ]
    try:
        result = subprocess.run(
            command,
            input=input_bytes,
            capture_output=True,
            timeout=CASE_TIMEOUT_SECONDS,
            check=False,
        )
    except subprocess.TimeoutExpired as exc:
        cleanup_error = _remove_timed_out_container(docker, container_name)
        diagnostic = "run timeout"
        if cleanup_error:
            diagnostic += f"; failed to stop container {container_name}: {cleanup_error}"
        raise ReferenceRunError(diagnostic) from exc
    except OSError as exc:
        raise ReferenceRunError(str(exc)) from exc

    stdout = result.stdout[:MAX_OUTPUT_BYTES]
    stderr = result.stderr[:MAX_OUTPUT_BYTES]
    return {
        "return_code": result.returncode,
        "stdout": stdout.decode("utf-8", errors="replace"),
        "stderr": stderr.decode("utf-8", errors="replace"),
    }
