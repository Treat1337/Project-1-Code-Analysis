#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
start_all.py — Unified Orchestrator for Code_Analysis Platform.

Automatically checks and starts all required components without requiring
the user to manually open Docker Desktop, Ollama, or separate terminals:

  [1/7] Checking environment (Python venv, Go, g++, .env, ports, models)
  [2/7] Starting Docker Engine (reuses if already running)
  [3/7] Checking Docker runner image (code-analysis-runner:latest; no compose file in project)
  [4/7] Checking Ollama service (reuses if running; starts once if installed; optional)
  [5/7] Starting AI Service (FastAPI app.main:app on port 8001: ASTNN, CodeBERT, CodeClassifier, Owen)
  [6/7] Starting Go Backend (port 8080: Auth, Session, Submit, SQLite WAL)
  [7/7] Starting Frontend & Compiler API (FastAPI app.main:app on port 8000)

Notes:
  - Uses actual HTTP health checks instead of fixed sleeps.
  - Never spawns duplicate processes or containers if a service is already healthy.
  - Never uses shell=True or destructive commands.
  - Stops ONLY child processes started by this script on Ctrl+C / SIGTERM.
  - Supports Windows paths containing spaces and Vietnamese characters.
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import shutil
import signal
import socket
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

# ---------------------------------------------------------------------------
# Paths & Configuration
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent
BACKEND_DIR = PROJECT_ROOT / "backend"
RUNNER_DIR = PROJECT_ROOT / "runner"
LOGS_DIR = PROJECT_ROOT / "artifacts"
LOG_FILE = LOGS_DIR / "start_all.log"

ENV_FILE = PROJECT_ROOT / ".env"
ENV_EXAMPLE_FILE = PROJECT_ROOT / ".env.example"
BACKEND_ENV_FILE = BACKEND_DIR / ".env"
BACKEND_ENV_EXAMPLE_FILE = BACKEND_DIR / ".env.example"

VENV_PYTHON = (
    PROJECT_ROOT / ".venv" / "Scripts" / "python.exe"
    if sys.platform == "win32"
    else PROJECT_ROOT / ".venv" / "bin" / "python"
)

FRONTEND_PORT = 8000
AI_PORT = 8001
BACKEND_PORT = 8080

# ---------------------------------------------------------------------------
# Logging Setup
# ---------------------------------------------------------------------------
def setup_logging() -> logging.Logger:
    logger = logging.getLogger("start_all")
    logger.setLevel(logging.INFO)
    if logger.handlers:
        return logger

    formatter = logging.Formatter("%(asctime)s [%(levelname)s] %(message)s", "%H:%M:%S")
    console = logging.StreamHandler(sys.stdout)
    console.setFormatter(formatter)
    logger.addHandler(console)

    try:
        LOGS_DIR.mkdir(parents=True, exist_ok=True)
        fh = logging.FileHandler(LOG_FILE, encoding="utf-8")
        fh.setFormatter(logging.Formatter("%(asctime)s [%(levelname)s] %(message)s"))
        logger.addHandler(fh)
    except OSError:
        pass
    return logger


LOG = setup_logging()

# ---------------------------------------------------------------------------
# Process Management
# ---------------------------------------------------------------------------
@dataclass
class ManagedProcess:
    name: str
    proc: subprocess.Popen
    port: Optional[int] = None


@dataclass
class ServiceState:
    name: str
    status: str  # "Running" | "Reused" | "Skipped" | "Failed" | "Warning"
    detail: str = ""


class Orchestrator:
    def __init__(self, args: argparse.Namespace) -> None:
        self.args = args
        self.managed: list[ManagedProcess] = []
        self.states: dict[str, ServiceState] = {}
        self.env_config = load_env_config(ENV_FILE)
        self.backend_env = load_env_config(BACKEND_ENV_FILE)
        self.stopping = False

    @property
    def qwen_enabled(self) -> bool:
        val = self.env_config.get("QWEN_ENABLED", "1").strip().lower()
        return val not in {"0", "false", "no"}

    @property
    def ollama_url(self) -> str:
        return self.env_config.get("QWEN_BASE_URL", "http://127.0.0.1:11434").rstrip("/")

    @property
    def ollama_model(self) -> str:
        return self.env_config.get("QWEN_MODEL", "qwen3.5:4b").strip()

    @property
    def runner_image(self) -> str:
        return self.env_config.get("RUNNER_IMAGE", "code-analysis-runner:latest").strip()

    def build_python_env(self, port: int) -> dict[str, str]:
        env = os.environ.copy()
        for k, v in self.env_config.items():
            env.setdefault(k, v)
        env["HOST"] = "127.0.0.1"
        env["PORT"] = str(port)
        env["PYTHONUTF8"] = "1"
        env["PYTHONIOENCODING"] = "utf-8"
        return env

    def register_process(self, name: str, proc: subprocess.Popen, port: Optional[int] = None) -> None:
        self.managed.append(ManagedProcess(name=name, proc=proc, port=port))

    def shutdown(self) -> None:
        if self.stopping:
            return
        self.stopping = True
        if not self.managed:
            return
        LOG.info("Stopping %d managed process(es)...", len(self.managed))
        for mp in reversed(self.managed):
            if mp.proc.poll() is None:
                try:
                    LOG.info("  Stopping %s (pid=%d)...", mp.name, mp.proc.pid)
                    mp.proc.terminate()
                except Exception:
                    pass
        deadline = time.monotonic() + 5.0
        for mp in reversed(self.managed):
            if mp.proc.poll() is None:
                remaining = max(0.1, deadline - time.monotonic())
                try:
                    mp.proc.wait(timeout=remaining)
                except subprocess.TimeoutExpired:
                    try:
                        mp.proc.kill()
                        mp.proc.wait(timeout=1.0)
                    except Exception:
                        pass
        self.managed.clear()
        LOG.info("All managed processes stopped.")


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def load_env_config(path: Path) -> dict[str, str]:
    values: dict[str, str] = {}
    if not path.is_file():
        return values
    try:
        for raw in path.read_text(encoding="utf-8", errors="replace").splitlines():
            line = raw.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, val = line.split("=", 1)
            key = key.strip()
            val = val.strip().strip('"').strip("'")
            if key:
                values[key] = val
    except OSError:
        pass
    return values


def find_go_binary() -> Optional[str]:
    candidates = [
        shutil.which("go"),
        os.path.expandvars(r"%LOCALAPPDATA%\Programs\Go\bin\go.exe"),
        r"C:\Program Files\Go\bin\go.exe",
        "/usr/local/go/bin/go",
        "/usr/bin/go",
    ]
    return next((c for c in candidates if c and Path(c).is_file()), None)


def find_docker_cli() -> Optional[str]:
    candidates = [
        shutil.which("docker"),
        r"C:\Program Files\Docker\Docker\resources\bin\docker.exe",
        os.path.expandvars(r"%ProgramFiles%\Docker\Docker\resources\bin\docker.exe"),
    ]
    return next((c for c in candidates if c and Path(c).is_file()), None)


def find_docker_desktop_exe() -> Optional[Path]:
    candidates = [
        Path(os.environ.get("ProgramFiles", r"C:\Program Files"))
        / "Docker"
        / "Docker"
        / "Docker Desktop.exe",
        Path(os.environ.get("LOCALAPPDATA", ""))
        / "Programs"
        / "Docker"
        / "Docker"
        / "Docker Desktop.exe",
    ]
    return next((c for c in candidates if c.is_file()), None)


def find_ollama_binary() -> Optional[str]:
    candidates = [
        shutil.which("ollama"),
        os.path.expandvars(r"%LOCALAPPDATA%\Programs\Ollama\ollama.exe"),
        r"C:\Program Files\Ollama\ollama.exe",
        os.path.expandvars(r"%USERPROFILE%\AppData\Local\Programs\Ollama\ollama.exe"),
    ]
    return next((c for c in candidates if c and Path(c).is_file()), None)


def is_port_in_use(port: int, host: str = "127.0.0.1") -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.settimeout(0.5)
        return sock.connect_ex((host, port)) == 0


def http_health_ok(url: str, timeout: float = 2.0) -> bool:
    try:
        req = urllib.request.Request(url, method="GET")
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return 200 <= resp.status < 300
    except Exception:
        return False


def is_docker_engine_ready(docker_cli: str, timeout: int = 5) -> bool:
    try:
        res = subprocess.run(
            [docker_cli, "info", "--format", "{{.ServerVersion}}"],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout,
            check=False,
        )
        return res.returncode == 0 and bool(res.stdout.strip())
    except (OSError, subprocess.TimeoutExpired):
        return False


def wait_for_http(
    url: str,
    proc: Optional[subprocess.Popen],
    timeout_seconds: float,
    poll_interval: float = 0.5,
    request_timeout: float = 6.0,
) -> bool:
    deadline = time.monotonic() + timeout_seconds
    while time.monotonic() < deadline:
        if proc is not None and proc.poll() is not None:
            return False
        if http_health_ok(url, timeout=request_timeout):
            return True
        time.sleep(poll_interval)
    return False


def stream_subprocess_logs(proc: subprocess.Popen, label: str) -> None:
    def _reader() -> None:
        if proc.stdout is None:
            return
        try:
            for line in proc.stdout:
                cleaned = line.rstrip("\r\n")
                if cleaned:
                    LOG.info("[%s] %s", label, cleaned)
        except Exception:
            pass

    threading.Thread(target=_reader, daemon=True).start()


def get_ollama_models(base_url: str, timeout: float = 2.0) -> Optional[list[str]]:
    try:
        req = urllib.request.Request(f"{base_url}/api/tags", method="GET")
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            if resp.status != 200:
                return None
            data = json.loads(resp.read().decode("utf-8", errors="replace"))
            return [m.get("name", "") for m in data.get("models", []) if isinstance(m, dict) and m.get("name")]
    except Exception:
        return None


# ---------------------------------------------------------------------------
# 7-Step Startup Sequence
# ---------------------------------------------------------------------------
def step_1_check_environment(orch: Orchestrator) -> tuple[bool, Optional[str], Optional[str], Optional[str]]:
    print("\n[1/7] Checking environment...")
    ok = True

    if VENV_PYTHON.is_file():
        LOG.info("  [OK] Python venv: %s", VENV_PYTHON)
    else:
        LOG.error("  [FAIL] Missing Python venv at %s. Run install.py first.", VENV_PYTHON)
        ok = False

    go_bin = find_go_binary()
    if go_bin:
        LOG.info("  [OK] Go: %s", go_bin)
    else:
        LOG.warning("  [WARN] Go not found. Go Backend (port %d) will be skipped.", BACKEND_PORT)

    docker_cli = find_docker_cli()
    if docker_cli:
        LOG.info("  [OK] Docker CLI: %s", docker_cli)
    else:
        LOG.warning("  [WARN] Docker CLI not found. Sandbox runner unavailable (dev fallback g++ if installed).")

    ollama_bin = find_ollama_binary()
    if ollama_bin:
        LOG.info("  [OK] Ollama binary: %s", ollama_bin)
    else:
        LOG.warning("  [WARN] Ollama not found. AI Feedback / Owen LLM features unavailable.")

    gpp = shutil.which("g++")
    if gpp:
        LOG.info("  [OK] g++ fallback: %s", gpp)

    # Ensure .env files exist (never overwrite existing)
    for src, dst in ((ENV_EXAMPLE_FILE, ENV_FILE), (BACKEND_ENV_EXAMPLE_FILE, BACKEND_ENV_FILE)):
        if not dst.exists() and src.is_file() and not orch.args.check_only:
            shutil.copy2(src, dst)
            LOG.info("  [AUTO] Created %s from %s", dst.relative_to(PROJECT_ROOT), src.name)
            orch.env_config = load_env_config(ENV_FILE)
            orch.backend_env = load_env_config(BACKEND_ENV_FILE)

    # Verify required entrypoints
    for rel in ("app/main.py", "backend/cmd/server/main.go"):
        if not (PROJECT_ROOT / rel).is_file():
            LOG.error("  [FAIL] Missing required file: %s", rel)
            ok = False

    # Verify local ML model presence (non-blocking warning)
    for label, candidates in (
        ("ASTNN", (PROJECT_ROOT / "models" / "astnn" / "model.pt",)),
        ("CodeBERT", (PROJECT_ROOT / "models" / "codebert" / "model_static.pt", PROJECT_ROOT / "models" / "codebert" / "model.safetensors")),
        ("CodeClassifier", (PROJECT_ROOT / "models" / "classifier" / "model.joblib",)),
    ):
        found = next((p for p in candidates if p.is_file()), None)
        if found is not None:
            LOG.info("  [OK] Local model %s found (%s).", label, found.name)
        else:
            LOG.warning("  [WARN] Local model %s missing at %s", label, candidates[0])

    # SQLite DB check
    db_path = BACKEND_DIR / "data" / "code_analysis.db"
    if db_path.is_file():
        orch.states["Database"] = ServiceState("Database", "Running", f"SQLite ready ({db_path.stat().st_size // 1024} KB)")
    else:
        orch.states["Database"] = ServiceState("Database", "Warning", "Will be auto-created by Go Backend")

    return ok, go_bin, docker_cli, ollama_bin


def step_2_start_docker(orch: Orchestrator, docker_cli: Optional[str]) -> bool:
    print("\n[2/7] Starting Docker...")
    if orch.args.skip_docker:
        orch.states["Docker"] = ServiceState("Docker", "Skipped", "--skip-docker")
        return False

    if not docker_cli:
        orch.states["Docker"] = ServiceState("Docker", "Skipped", "Docker CLI not installed")
        return False

    if is_docker_engine_ready(docker_cli, timeout=5):
        LOG.info("  [OK] Docker Engine is already running (no restart needed).")
        orch.states["Docker"] = ServiceState("Docker", "Reused", "Engine already running")
        return True

    if orch.args.check_only:
        orch.states["Docker"] = ServiceState("Docker", "Warning", "Engine not running (check-only)")
        return False

    desktop_exe = find_docker_desktop_exe()
    if not desktop_exe:
        LOG.warning("  [WARN] Docker Engine is not running and Docker Desktop.exe was not found.")
        orch.states["Docker"] = ServiceState("Docker", "Failed", "Docker Desktop.exe not found")
        return False

    LOG.info("  Starting Docker Desktop: %s", desktop_exe)
    try:
        subprocess.Popen(
            [str(desktop_exe)],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
    except OSError as exc:
        LOG.error("  [FAIL] Could not launch Docker Desktop: %s", exc)
        orch.states["Docker"] = ServiceState("Docker", "Failed", str(exc))
        return False

    LOG.info("  Waiting for Docker Engine API (timeout: 120s)...")
    deadline = time.monotonic() + 120
    while time.monotonic() < deadline:
        if is_docker_engine_ready(docker_cli, timeout=5):
            LOG.info("  [OK] Docker Engine is ready.")
            orch.states["Docker"] = ServiceState("Docker", "Running", "Engine ready")
            return True
        time.sleep(2.5)

    LOG.error("  [FAIL] Timeout waiting for Docker Engine. Check Docker Desktop / WSL 2.")
    orch.states["Docker"] = ServiceState("Docker", "Failed", "Engine startup timeout (120s)")
    return False


def step_3_check_containers(orch: Orchestrator, docker_cli: Optional[str], docker_ready: bool) -> None:
    print("\n[3/7] Starting containers...")
    if orch.args.skip_docker or not docker_cli or not docker_ready:
        orch.states["Containers"] = ServiceState("Containers", "Skipped", "Docker not ready")
        return

    # Code_Analysis uses ephemeral `docker run --rm` containers from runner/Dockerfile (no docker-compose.yml).
    image = orch.runner_image
    res = subprocess.run(
        [docker_cli, "image", "inspect", image],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=10,
        check=False,
    )
    if res.returncode == 0:
        LOG.info("  [OK] Sandbox runner image '%s' is ready (ephemeral mode; no compose stack).", image)
        orch.states["Containers"] = ServiceState("Containers", "Reused", f"Image ready: {image}")
    else:
        LOG.warning(
            "  [WARN] Runner image '%s' not built yet. Run install.py or: docker build -t %s runner",
            image,
            image,
        )
        orch.states["Containers"] = ServiceState("Containers", "Warning", f"Image missing: {image}")


def step_4_check_ollama(orch: Orchestrator, ollama_bin: Optional[str]) -> bool:
    print("\n[4/7] Checking Ollama...")
    if orch.args.skip_ollama:
        orch.states["Ollama"] = ServiceState("Ollama", "Skipped", "--skip-ollama")
        return False

    if not orch.qwen_enabled:
        LOG.info("  [INFO] Ollama disabled via QWEN_ENABLED=0.")
        orch.states["Ollama"] = ServiceState("Ollama", "Skipped", "Disabled in .env")
        return False

    tags = get_ollama_models(orch.ollama_url, timeout=2.0)
    if tags is not None:
        LOG.info("  [OK] Ollama service is already running at %s (%d model(s)).", orch.ollama_url, len(tags))
        has_target = any(t == orch.ollama_model or t.startswith(f"{orch.ollama_model}:") for t in tags)
        detail = f"Running ({orch.ollama_model} {'ready' if has_target else 'MISSING'})"
        orch.states["Ollama"] = ServiceState("Ollama", "Reused" if has_target else "Warning", detail)
        if not has_target:
            LOG.warning("  [WARN] Model '%s' not found in Ollama. Run: ollama pull %s", orch.ollama_model, orch.ollama_model)
        return True

    if not ollama_bin:
        LOG.warning("  [WARN] Ollama not installed. AI Feedback / Owen LLM disabled; core system continues.")
        orch.states["Ollama"] = ServiceState("Ollama", "Skipped", "Not installed (optional)")
        return False

    if orch.args.check_only:
        orch.states["Ollama"] = ServiceState("Ollama", "Warning", "Service not running (check-only)")
        return False

    LOG.info("  Starting Ollama service (%s serve)...", ollama_bin)
    env = os.environ.copy()
    env.setdefault("OLLAMA_ORIGINS", "*")
    try:
        proc = subprocess.Popen(
            [ollama_bin, "serve"],
            env=env,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            cwd=str(PROJECT_ROOT),
            creationflags=subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0,
        )
        orch.register_process("ollama", proc)
    except Exception as exc:
        LOG.warning("  [WARN] Failed to start Ollama: %s", exc)
        orch.states["Ollama"] = ServiceState("Ollama", "Failed", str(exc))
        return False

    if wait_for_http(f"{orch.ollama_url}/api/tags", proc, timeout_seconds=25.0):
        LOG.info("  [OK] Ollama service is ready at %s.", orch.ollama_url)
        tags = get_ollama_models(orch.ollama_url, timeout=2.0) or []
        has_target = any(t == orch.ollama_model or t.startswith(f"{orch.ollama_model}:") for t in tags)
        if not has_target:
            LOG.warning("  [WARN] Model '%s' not pulled. Run: ollama pull %s", orch.ollama_model, orch.ollama_model)
        orch.states["Ollama"] = ServiceState(
            "Ollama",
            "Running" if has_target else "Warning",
            f"Ready ({orch.ollama_model} {'ready' if has_target else 'MISSING'})",
        )
        return True

    LOG.warning("  [WARN] Timeout waiting for Ollama at %s. Continuing without Ollama.", orch.ollama_url)
    orch.states["Ollama"] = ServiceState("Ollama", "Failed", "Startup timeout (25s)")
    return False


def step_5_start_ai_service(orch: Orchestrator) -> bool:
    print("\n[5/7] Starting AI services...")
    health_url = f"http://127.0.0.1:{AI_PORT}/health"

    if http_health_ok(health_url, timeout=6.0):
        LOG.info("  [OK] AI Service already healthy at http://127.0.0.1:%d (reusing).", AI_PORT)
        orch.states["AI Service"] = ServiceState("AI Service", "Reused", f"http://127.0.0.1:{AI_PORT}")
        return True

    if is_port_in_use(AI_PORT):
        LOG.error("  [FAIL] Port %d is occupied by another process (not responding to /health).", AI_PORT)
        orch.states["AI Service"] = ServiceState("AI Service", "Failed", f"Port {AI_PORT} occupied")
        return False

    if orch.args.check_only:
        orch.states["AI Service"] = ServiceState("AI Service", "Warning", "Not running (check-only)")
        return False

    cmd = [
        str(VENV_PYTHON),
        "-m",
        "uvicorn",
        "app.main:app",
        "--host",
        "127.0.0.1",
        "--port",
        str(AI_PORT),
    ]
    LOG.info("  Launching AI Service (ASTNN, CodeBERT, CodeClassifier, Owen) on port %d...", AI_PORT)
    try:
        proc = subprocess.Popen(
            cmd,
            cwd=str(PROJECT_ROOT),
            env=orch.build_python_env(AI_PORT),
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            bufsize=1,
        )
        orch.register_process("ai-service", proc, port=AI_PORT)
        stream_subprocess_logs(proc, "ai-8001")
    except OSError as exc:
        LOG.error("  [FAIL] Could not launch AI Service: %s", exc)
        orch.states["AI Service"] = ServiceState("AI Service", "Failed", str(exc))
        return False

    if wait_for_http(health_url, proc, timeout_seconds=45.0, request_timeout=8.0):
        LOG.info("  [OK] AI Service is ready at http://127.0.0.1:%d", AI_PORT)
        orch.states["AI Service"] = ServiceState("AI Service", "Running", f"http://127.0.0.1:{AI_PORT}")
        return True

    LOG.error("  [FAIL] AI Service failed to become healthy within 45s. Check logs above.")
    orch.states["AI Service"] = ServiceState("AI Service", "Failed", "Healthcheck timeout (45s)")
    return False


def step_6_start_backend(orch: Orchestrator, go_bin: Optional[str]) -> bool:
    print("\n[6/7] Starting Backend...")
    health_url = f"http://127.0.0.1:{BACKEND_PORT}/api/health"

    if http_health_ok(health_url, timeout=1.5):
        LOG.info("  [OK] Go Backend already healthy at http://127.0.0.1:%d (reusing).", BACKEND_PORT)
        orch.states["Backend"] = ServiceState("Backend", "Reused", f"http://127.0.0.1:{BACKEND_PORT}")
        return True

    if is_port_in_use(BACKEND_PORT):
        LOG.error("  [FAIL] Port %d is occupied by another process (not responding to /api/health).", BACKEND_PORT)
        orch.states["Backend"] = ServiceState("Backend", "Failed", f"Port {BACKEND_PORT} occupied")
        return False

    if not go_bin:
        LOG.warning("  [SKIP] Go binary not found; skipping Go Backend.")
        orch.states["Backend"] = ServiceState("Backend", "Skipped", "Go not installed")
        return False

    if orch.args.check_only:
        orch.states["Backend"] = ServiceState("Backend", "Warning", "Not running (check-only)")
        return False

    cmd = [go_bin, "run", "./cmd/server"]
    LOG.info("  Launching Go Backend (Auth + Submit + SQLite) on port %d...", BACKEND_PORT)
    try:
        proc = subprocess.Popen(
            cmd,
            cwd=str(BACKEND_DIR),
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            bufsize=1,
        )
        orch.register_process("go-backend", proc, port=BACKEND_PORT)
        stream_subprocess_logs(proc, "go-8080")
    except OSError as exc:
        LOG.error("  [FAIL] Could not launch Go Backend: %s", exc)
        orch.states["Backend"] = ServiceState("Backend", "Failed", str(exc))
        return False

    if wait_for_http(health_url, proc, timeout_seconds=60.0):
        LOG.info("  [OK] Go Backend is ready at http://127.0.0.1:%d", BACKEND_PORT)
        orch.states["Backend"] = ServiceState("Backend", "Running", f"http://127.0.0.1:{BACKEND_PORT}")
        db_path = BACKEND_DIR / "data" / "code_analysis.db"
        if db_path.is_file():
            orch.states["Database"] = ServiceState("Database", "Running", f"SQLite WAL ready ({db_path.stat().st_size // 1024} KB)")
        return True

    LOG.error("  [FAIL] Go Backend failed to become healthy within 60s.")
    orch.states["Backend"] = ServiceState("Backend", "Failed", "Healthcheck timeout (60s)")
    return False


def step_7_start_frontend(orch: Orchestrator) -> bool:
    print("\n[7/7] Starting Frontend...")
    health_url = f"http://127.0.0.1:{FRONTEND_PORT}/health"

    if http_health_ok(health_url, timeout=6.0):
        LOG.info("  [OK] Frontend/Compiler API already healthy at http://127.0.0.1:%d (reusing).", FRONTEND_PORT)
        orch.states["Frontend"] = ServiceState("Frontend", "Reused", f"http://127.0.0.1:{FRONTEND_PORT}")
        return True

    if is_port_in_use(FRONTEND_PORT):
        LOG.error("  [FAIL] Port %d is occupied by another process (not responding to /health).", FRONTEND_PORT)
        orch.states["Frontend"] = ServiceState("Frontend", "Failed", f"Port {FRONTEND_PORT} occupied")
        return False

    if orch.args.check_only:
        orch.states["Frontend"] = ServiceState("Frontend", "Warning", "Not running (check-only)")
        return False

    cmd = [
        str(VENV_PYTHON),
        "-m",
        "uvicorn",
        "app.main:app",
        "--host",
        "127.0.0.1",
        "--port",
        str(FRONTEND_PORT),
    ]
    LOG.info("  Launching Frontend & Compiler API on port %d...", FRONTEND_PORT)
    try:
        proc = subprocess.Popen(
            cmd,
            cwd=str(PROJECT_ROOT),
            env=orch.build_python_env(FRONTEND_PORT),
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            bufsize=1,
        )
        orch.register_process("frontend-api", proc, port=FRONTEND_PORT)
        stream_subprocess_logs(proc, "web-8000")
    except OSError as exc:
        LOG.error("  [FAIL] Could not launch Frontend/Compiler API: %s", exc)
        orch.states["Frontend"] = ServiceState("Frontend", "Failed", str(exc))
        return False

    if wait_for_http(health_url, proc, timeout_seconds=45.0, request_timeout=8.0):
        LOG.info("  [OK] Frontend is ready at http://127.0.0.1:%d", FRONTEND_PORT)
        orch.states["Frontend"] = ServiceState("Frontend", "Running", f"http://127.0.0.1:{FRONTEND_PORT}")
        return True

    LOG.error("  [FAIL] Frontend/Compiler API failed to become healthy within 45s.")
    orch.states["Frontend"] = ServiceState("Frontend", "Failed", "Healthcheck timeout (45s)")
    return False


def print_status_summary(orch: Orchestrator) -> None:
    print("\n" + "=" * 72)
    print("SERVICE STATUS SUMMARY")
    print("=" * 72)
    order = ["Docker", "Containers", "Ollama", "AI Service", "Backend", "Frontend", "Database"]
    for key in order:
        st = orch.states.get(key)
        if st:
            print(f"  {st.name:<14} | {st.status:<10} | {st.detail}")
    print("=" * 72)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Start Code_Analysis Platform")
    parser.add_argument("--check-only", action="store_true", help="Inspect services without launching anything.")
    parser.add_argument("--skip-docker", action="store_true", help="Skip Docker startup and image check.")
    parser.add_argument("--skip-ollama", action="store_true", help="Skip Ollama check/startup.")
    parser.add_argument("--no-browser", action="store_true", help="Do not auto-open browser.")
    parser.add_argument("--exit-after-start", action="store_true", help="Start and verify health, then exit (leaves no background processes running if managed).")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    orch = Orchestrator(args)

    def _handle_signal(sig, frame) -> None:
        print("\nReceived interrupt signal. Shutting down...")
        orch.shutdown()
        sys.exit(0)

    signal.signal(signal.SIGINT, _handle_signal)
    if hasattr(signal, "SIGTERM"):
        signal.signal(signal.SIGTERM, _handle_signal)

    print("=" * 72)
    print("   CODE_ANALYSIS PLATFORM — AUTOMATED STARTUP")
    print("=" * 72)

    ok, go_bin, docker_cli, ollama_bin = step_1_check_environment(orch)
    if not ok:
        LOG.error("Environment check failed. Run 'python install.py' to inspect missing items.")
        return 1

    docker_ready = step_2_start_docker(orch, docker_cli)
    step_3_check_containers(orch, docker_cli, docker_ready)
    step_4_check_ollama(orch, ollama_bin)
    step_5_start_ai_service(orch)
    step_6_start_backend(orch, go_bin)
    frontend_ok = step_7_start_frontend(orch)

    print_status_summary(orch)

    if args.check_only:
        return 0

    if frontend_ok:
        print("\nCODE_ANALYSIS STARTED SUCCESSFULLY")
        print(f"  Frontend (Web UI): http://127.0.0.1:{FRONTEND_PORT}")
        print(f"  API Docs:          http://127.0.0.1:{FRONTEND_PORT}/docs")
        print(f"  AI Service:        http://127.0.0.1:{AI_PORT}")
        print(f"  Go Backend:        http://127.0.0.1:{BACKEND_PORT}")
        print(f"  Log file:          {LOG_FILE}")
    else:
        print("\nCODE_ANALYSIS STARTED WITH ERRORS — see summary above and artifacts/start_all.log")

    if args.exit_after_start:
        orch.shutdown()
        return 0 if frontend_ok else 1

    if not orch.managed:
        LOG.info("All running services were already active (nothing new spawned by this script).")
        return 0 if frontend_ok else 1

    print("\nPress Ctrl+C to stop services started by this script.")
    warned: set[str] = set()
    try:
        while True:
            for mp in orch.managed:
                if mp.proc.poll() is not None and mp.name not in warned:
                    warned.add(mp.name)
                    LOG.warning("Service '%s' exited with code %s.", mp.name, mp.proc.returncode)
            time.sleep(3)
    except KeyboardInterrupt:
        pass
    finally:
        orch.shutdown()
    return 0


if __name__ == "__main__":
    sys.exit(main())
