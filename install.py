#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
install.py — Automated Installer & Environment Checker for Code_Analysis Platform.

Features:
- Checks Windows OS & architecture, Python, Git, Go, g++, Docker Desktop/Engine,
  Ollama CLI/service, configured Ollama model (qwen3.5:4b), local ML checkpoints
  (ASTNN, CodeBERT, CodeClassifier), Python/Go dependencies, Docker runner image,
  and SQLite database directory.
- Never overwrites or reinstalls existing Docker Desktop or Ollama installations.
- Prompts Y/N before installing missing Docker, Ollama, or Ollama models.
- Never deletes existing containers, images, volumes, SQLite data, datasets, or models.
- Supports Vietnamese/spaced paths on Windows and Ctrl+C cancellation cleanly.
- Supports CLI flags:
    --check-only   Run checks without installing, downloading, or building anything.
    --yes          Auto-answer Y to install/pull prompts (for automated testing/CI).
    --no           Auto-answer N to install/pull prompts.
    --skip-docker  Skip Docker Engine wait and runner image build.
    --skip-ollama  Skip Ollama service start and model pull.
"""
from __future__ import annotations

import argparse
import ctypes
import json
import os
import platform
import re
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

# Ensure UTF-8 output on Windows consoles when possible
if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

# ---------------------------------------------------------------------------
# Project Paths & Constants (derived dynamically, never hardcoded)
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent
BACKEND_DIR = PROJECT_ROOT / "backend"
RUNNER_DIR = PROJECT_ROOT / "runner"
RUNNER_DOCKERFILE = RUNNER_DIR / "Dockerfile"
VENV_DIR = PROJECT_ROOT / ".venv"
VENV_PYTHON = (
    VENV_DIR / "Scripts" / "python.exe"
    if sys.platform == "win32"
    else VENV_DIR / "bin" / "python"
)
REQUIREMENTS_FILE = PROJECT_ROOT / "requirements.txt"
REQUIREMENTS_ML_FILE = PROJECT_ROOT / "requirements-ml.txt"
ENV_FILE = PROJECT_ROOT / ".env"
ENV_EXAMPLE_FILE = PROJECT_ROOT / ".env.example"
BACKEND_ENV_FILE = BACKEND_DIR / ".env"
BACKEND_ENV_EXAMPLE_FILE = BACKEND_DIR / ".env.example"
DEFAULT_DB_PATH = BACKEND_DIR / "data" / "code_analysis.db"
MODELS_DIR = PROJECT_ROOT / "models"

MIN_PYTHON = (3, 10)
MIN_GO = (1, 23)
DOCKER_INSTALLER_URL = "https://desktop.docker.com/win/main/amd64/Docker%20Desktop%20Installer.exe"
OLLAMA_INSTALLER_URL = "https://ollama.com/download/OllamaSetup.exe"

# ---------------------------------------------------------------------------
# Result Tracking
# ---------------------------------------------------------------------------
@dataclass
class ComponentResult:
    name: str
    status: str  # "Thành công" | "Thất bại" | "Bỏ qua" | "Thiếu" | "Cảnh báo"
    note: str = ""
    error: str = ""
    remedy: str = ""
    affected: str = ""


class InstallerContext:
    def __init__(self, args: argparse.Namespace) -> None:
        self.args = args
        self.results: list[ComponentResult] = []
        self.env_vars: dict[str, str] = {}
        self.load_env_configs()

    def load_env_configs(self) -> None:
        """Read key=value pairs from .env / .env.example without modifying os.environ."""
        for candidate in (ENV_EXAMPLE_FILE, ENV_FILE):
            if candidate.is_file():
                for line in read_env_file(candidate):
                    self.env_vars[line[0]] = line[1]
        for key in ("QWEN_ENABLED", "QWEN_BASE_URL", "QWEN_MODEL", "RUNNER_IMAGE", "APP_ENV"):
            if key in os.environ and os.environ[key].strip() != "":
                self.env_vars[key] = os.environ[key].strip()

    @property
    def qwen_enabled(self) -> bool:
        val = self.env_vars.get("QWEN_ENABLED", "1").strip().lower()
        return val not in {"0", "false", "no"}

    @property
    def ollama_base_url(self) -> str:
        return self.env_vars.get("QWEN_BASE_URL", "http://127.0.0.1:11434").rstrip("/")

    @property
    def ollama_model(self) -> str:
        return self.env_vars.get("QWEN_MODEL", "qwen3.5:4b").strip()

    @property
    def runner_image(self) -> str:
        return self.env_vars.get("RUNNER_IMAGE", "code-analysis-runner:latest").strip()

    def record(
        self,
        name: str,
        status: str,
        note: str = "",
        error: str = "",
        remedy: str = "",
        affected: str = "",
    ) -> None:
        self.results.append(
            ComponentResult(
                name=name,
                status=status,
                note=note,
                error=error,
                remedy=remedy,
                affected=affected,
            )
        )


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def read_env_file(path: Path) -> list[tuple[str, str]]:
    pairs: list[tuple[str, str]] = []
    try:
        text = path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return pairs
    for raw in text.splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, val = line.split("=", 1)
        key = key.strip()
        val = val.strip().strip('"').strip("'")
        if key:
            pairs.append((key, val))
    return pairs


def is_admin() -> bool:
    if sys.platform != "win32":
        return os.geteuid() == 0 if hasattr(os, "geteuid") else False
    try:
        return bool(ctypes.windll.shell32.IsUserAnAdmin())
    except Exception:
        return False


def run_cmd(
    cmd: list[str],
    cwd: Optional[Path] = None,
    timeout: int = 60,
    env: Optional[dict[str, str]] = None,
) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        cmd,
        cwd=str(cwd) if cwd else None,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=timeout,
        check=False,
        env=env,
    )


def prompt_yes_no(message: str, ctx: InstallerContext, default: bool = False) -> bool:
    if ctx.args.check_only:
        print(f"  [CHECK-ONLY] Bỏ qua câu hỏi: {message}")
        return False
    if ctx.args.yes:
        print(f"  [AUTO-Y] {message} -> Y")
        return True
    if ctx.args.no:
        print(f"  [AUTO-N] {message} -> N")
        return False
    if not sys.stdin.isatty():
        print(f"  [NON-INTERACTIVE] {message} -> {'Y' if default else 'N'}")
        return default

    while True:
        try:
            answer = input(f"{message} ").strip().lower()
        except (EOFError, KeyboardInterrupt):
            raise KeyboardInterrupt
        if answer in {"y", "yes"}:
            return True
        if answer in {"n", "no"}:
            return False
        if answer == "":
            return default
        print("  Vui lòng nhập Y hoặc N.")


def parse_version_tuple(text: str) -> Optional[tuple[int, ...]]:
    m = re.search(r"(\d+)\.(\d+)(?:\.(\d+))?", text)
    if not m:
        return None
    parts = [int(m.group(1)), int(m.group(2))]
    if m.group(3) is not None:
        parts.append(int(m.group(3)))
    return tuple(parts)


def find_go_binary() -> Optional[str]:
    candidates = [
        shutil.which("go"),
        os.path.expandvars(r"%LOCALAPPDATA%\Programs\Go\bin\go.exe"),
        r"C:\Program Files\Go\bin\go.exe",
        "/usr/local/go/bin/go",
        "/usr/bin/go",
    ]
    for c in candidates:
        if c and Path(c).is_file():
            return c
    return None


def find_docker_cli() -> Optional[str]:
    candidates = [
        shutil.which("docker"),
        r"C:\Program Files\Docker\Docker\resources\bin\docker.exe",
        os.path.expandvars(r"%ProgramFiles%\Docker\Docker\resources\bin\docker.exe"),
    ]
    for c in candidates:
        if c and Path(c).is_file():
            return c
    return None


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
    for c in candidates:
        if c.is_file():
            return c
    return None


def find_ollama_binary() -> Optional[str]:
    candidates = [
        shutil.which("ollama"),
        os.path.expandvars(r"%LOCALAPPDATA%\Programs\Ollama\ollama.exe"),
        r"C:\Program Files\Ollama\ollama.exe",
        os.path.expandvars(r"%USERPROFILE%\AppData\Local\Programs\Ollama\ollama.exe"),
    ]
    for c in candidates:
        if c and Path(c).is_file():
            return c
    return None


def is_docker_engine_ready(docker_cli: str, timeout: int = 5) -> bool:
    try:
        res = run_cmd([docker_cli, "info", "--format", "{{.ServerVersion}}"], timeout=timeout)
        return res.returncode == 0 and bool(res.stdout.strip())
    except (OSError, subprocess.TimeoutExpired):
        return False


def get_ollama_tags(base_url: str, timeout: float = 2.0) -> Optional[list[str]]:
    url = f"{base_url}/api/tags"
    req = urllib.request.Request(url, method="GET")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            if resp.status != 200:
                return None
            data = json.loads(resp.read().decode("utf-8", errors="replace"))
            models = data.get("models", [])
            return [m.get("name", "") for m in models if isinstance(m, dict) and m.get("name")]
    except Exception:
        return None


def download_file(url: str, dest: Path) -> None:
    print(f"  Đang tải từ nguồn chính thức: {url}")
    req = urllib.request.Request(url, headers={"User-Agent": "CodeAnalysisInstaller/1.0"})
    with urllib.request.urlopen(req, timeout=180) as resp, open(dest, "wb") as out:
        total = int(resp.headers.get("Content-Length", "0") or "0")
        downloaded = 0
        chunk_size = 1024 * 1024
        while True:
            chunk = resp.read(chunk_size)
            if not chunk:
                break
            out.write(chunk)
            downloaded += len(chunk)
            if total > 0:
                pct = downloaded * 100 // total
                mb = downloaded / (1024 * 1024)
                tot_mb = total / (1024 * 1024)
                print(f"\r  Tiến trình: {mb:.1f}/{tot_mb:.1f} MB ({pct}%)", end="", flush=True)
    print()


def has_winget() -> Optional[str]:
    return shutil.which("winget")


# ---------------------------------------------------------------------------
# Environment Checks & Installers
# ---------------------------------------------------------------------------
def check_windows(ctx: InstallerContext) -> None:
    print("\n[1/9] Kiểm tra hệ điều hành...")
    sys_name = platform.system()
    ver = platform.version()
    arch = platform.machine()
    rel = platform.release()
    note = f"{sys_name} {rel} (build {ver}, {arch})"
    if sys_name == "Windows":
        if "64" in arch or "AMD64" in arch.upper():
            print(f"  [OK] {note}")
            ctx.record("Windows", "Thành công", note=note)
        else:
            print(f"  [WARN] Kiến trúc không phải 64-bit: {note}")
            ctx.record("Windows", "Cảnh báo", note=f"{note} (khuyến nghị 64-bit)")
    else:
        print(f"  [INFO] Đang chạy trên {note} (khuyến nghị chính: Windows 10/11 64-bit)")
        ctx.record("Windows", "Thành công", note=note)


def check_python(ctx: InstallerContext) -> bool:
    print("\n[2/9] Kiểm tra Python...")
    ver = sys.version_info
    ver_str = f"{ver.major}.{ver.minor}.{ver.micro}"
    if (ver.major, ver.minor) < MIN_PYTHON:
        print(f"  [FAIL] Python {ver_str} quá cũ. Cần Python >= {MIN_PYTHON[0]}.{MIN_PYTHON[1]}.")
        ctx.record(
            "Python",
            "Thất bại",
            note=ver_str,
            error=f"Phiên bản {ver_str} < {MIN_PYTHON[0]}.{MIN_PYTHON[1]}",
            remedy="Cài đặt Python 3.10+ (khuyến nghị 3.12) từ https://www.python.org/downloads/",
            affected="Toàn bộ FastAPI backend, AI services và scripts cài đặt/khởi động.",
        )
        return False
    print(f"  [OK] Python {ver_str} ({sys.executable})")
    ctx.record("Python", "Thành công", note=ver_str)
    return True


def check_git(ctx: InstallerContext) -> None:
    print("\n[3/9] Kiểm tra Git (tùy chọn cho cập nhật source)...")
    git_bin = shutil.which("git")
    if git_bin:
        res = run_cmd([git_bin, "--version"], timeout=10)
        ver = res.stdout.strip() if res.returncode == 0 else "không rõ"
        print(f"  [OK] {ver}")
        ctx.record("Git", "Thành công", note=ver)
    else:
        print("  [WARN] Chưa cài Git (không bắt buộc để chạy dự án đã tải về).")
        ctx.record(
            "Git",
            "Bỏ qua",
            note="Chưa cài (tùy chọn)",
            remedy="Cài từ https://git-scm.com/ nếu cần git pull/clone.",
        )


def check_and_install_go(ctx: InstallerContext) -> Optional[str]:
    print("\n[4/9] Kiểm tra Go (bắt buộc cho Go Backend - Auth/Submit/SQLite)...")
    go_bin = find_go_binary()
    if go_bin:
        res = run_cmd([go_bin, "version"], timeout=10)
        out = res.stdout.strip()
        vtuple = parse_version_tuple(out)
        if vtuple and vtuple[:2] >= MIN_GO:
            print(f"  [OK] {out} ({go_bin})")
            ctx.record("Go", "Thành công", note=out)
            return go_bin
        print(f"  [WARN] Phiên bản Go hiện tại ({out}) thấp hơn yêu cầu {MIN_GO[0]}.{MIN_GO[1]}+.")
        ctx.record(
            "Go",
            "Cảnh báo",
            note=out,
            error=f"Yêu cầu Go >= {MIN_GO[0]}.{MIN_GO[1]} theo backend/go.mod",
            remedy="Cập nhật Go từ https://go.dev/dl/",
            affected="Go Backend có thể không build/chạy được.",
        )
        return go_bin

    print("  [MISSING] Chưa tìm thấy Go.")
    ctx.record(
        "Go",
        "Thất bại",
        note="Chưa cài đặt",
        error="Không tìm thấy go.exe trong PATH hoặc thư mục mặc định.",
        remedy="Cài đặt Go 1.23+ từ https://go.dev/dl/ (hoặc: winget install GoLang.Go).",
        affected="Auth (đăng ký/đăng nhập), lịch sử Submit, SQLite backend (port 8080).",
    )
    return None


def check_gpp(ctx: InstallerContext) -> None:
    print("\n[5/9] Kiểm tra g++ (tùy chọn fallback khi chạy C++ không dùng Docker)...")
    gpp = shutil.which("g++")
    if gpp:
        res = run_cmd([gpp, "--version"], timeout=10)
        first_line = (res.stdout.splitlines()[0] if res.stdout else gpp).strip()
        print(f"  [OK] {first_line}")
        ctx.record("g++", "Thành công", note=first_line)
    else:
        print("  [INFO] Chưa có g++ trong PATH (sẽ cần Docker Engine để biên dịch/chạy C++).")
        ctx.record(
            "g++",
            "Bỏ qua",
            note="Chưa cài (tùy chọn nếu dùng Docker)",
            remedy="Cài MinGW-w64/MSYS2 nếu muốn chạy fallback C++ không qua Docker.",
        )


def check_and_handle_docker(ctx: InstallerContext) -> tuple[Optional[str], bool]:
    print("\n[6/9] Kiểm tra Docker Desktop & Docker Engine...")
    docker_cli = find_docker_cli()
    desktop_exe = find_docker_desktop_exe()

    if not docker_cli and not desktop_exe:
        print("  [MISSING] Docker Desktop chưa được cài đặt.")
        want_install = prompt_yes_no(
            "Docker Desktop chưa được cài đặt. Bạn có muốn cài đặt không? (Y/N)",
            ctx,
            default=False,
        )
        if not want_install:
            msg = "Chức năng biên dịch/chạy code C++ trong Docker sandbox sẽ không hoạt động (ở môi trường dev chỉ còn fallback g++ nếu có)."
            print(f"  [SKIP] Bỏ qua cài đặt Docker. {msg}")
            ctx.record(
                "Docker",
                "Bỏ qua",
                note="Người dùng từ chối cài đặt",
                affected=msg,
            )
            return None, False

        installed = install_docker_desktop()
        if not installed:
            ctx.record(
                "Docker",
                "Thất bại",
                note="Cài đặt thất bại",
                error="Không thể hoàn tất cài đặt Docker Desktop.",
                remedy="Tải thủ công tại https://www.docker.com/products/docker-desktop/ và bật WSL 2.",
                affected="Docker sandbox runner (code-analysis-runner:latest).",
            )
            return None, False

        docker_cli = find_docker_cli()
        desktop_exe = find_docker_desktop_exe()
        if not docker_cli:
            print("  [INFO] Docker Desktop đã được cài. Vui lòng khởi động lại máy hoặc mở Docker Desktop để hoàn tất thiết lập.")
            ctx.record(
                "Docker",
                "Thành công",
                note="Đã cài đặt (cần khởi động lại/mở lần đầu)",
            )
            return None, False

    # Docker already installed — never reinstall or overwrite!
    version_str = "không rõ"
    if docker_cli:
        ver_res = run_cmd([docker_cli, "--version"], timeout=10)
        if ver_res.stdout.strip():
            version_str = ver_res.stdout.strip()
        elif ver_res.stderr.strip():
            # e.g., config.json warning alongside version
            lines = [ln for ln in ver_res.stderr.splitlines() if "Docker version" in ln]
            if lines:
                version_str = lines[0].strip()
    print(f"  [OK] Đã tìm thấy Docker: {version_str} (giữ nguyên phiên bản hiện có)")

    if ctx.args.skip_docker:
        ctx.record("Docker", "Bỏ qua", note=f"{version_str} (--skip-docker)")
        return docker_cli, False

    if docker_cli and is_docker_engine_ready(docker_cli):
        print("  [OK] Docker Engine đang hoạt động.")
        ctx.record("Docker", "Thành công", note=f"{version_str} (Engine sẵn sàng)")
        return docker_cli, True

    print("  [WARN] Docker Desktop đã cài nhưng Docker Engine chưa sẵn sàng.")
    if ctx.args.check_only:
        ctx.record(
            "Docker",
            "Cảnh báo",
            note=f"{version_str} (Engine chưa chạy)",
            remedy="Mở Docker Desktop và chờ Engine khởi động.",
        )
        return docker_cli, False

    if desktop_exe and prompt_yes_no("Bạn có muốn khởi động Docker Desktop ngay bây giờ không? (Y/N)", ctx, default=True):
        print(f"  Đang khởi động Docker Desktop: {desktop_exe}")
        try:
            subprocess.Popen(
                [str(desktop_exe)],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
        except OSError as exc:
            print(f"  [FAIL] Không thể khởi động Docker Desktop: {exc}")
            ctx.record(
                "Docker",
                "Thất bại",
                note=version_str,
                error=str(exc),
                remedy="Mở Docker Desktop thủ công từ Start Menu.",
            )
            return docker_cli, False

        print("  Đang chờ Docker Engine sẵn sàng (tối đa 120s)...", end="", flush=True)
        deadline = time.monotonic() + 120
        while time.monotonic() < deadline:
            if docker_cli and is_docker_engine_ready(docker_cli, timeout=5):
                print(" [OK]")
                ctx.record("Docker", "Thành công", note=f"{version_str} (Engine sẵn sàng)")
                return docker_cli, True
            print(".", end="", flush=True)
            time.sleep(3)
        print(" [TIMEOUT]")
        ctx.record(
            "Docker",
            "Thất bại",
            note=f"{version_str} (Engine timeout)",
            error="Docker Engine không phản hồi sau 120 giây.",
            remedy="Kiểm tra Docker Desktop / WSL 2, sau đó chạy lại install.py.",
            affected="Build và chạy Docker sandbox runner.",
        )
        return docker_cli, False

    ctx.record(
        "Docker",
        "Bỏ qua",
        note=f"{version_str} (Engine chưa chạy)",
        affected="Chạy C++ trong Docker sandbox sẽ tạm thời không khả dụng.",
    )
    return docker_cli, False


def install_docker_desktop() -> bool:
    if sys.platform != "win32":
        print("  [INFO] Tự động cài Docker Desktop chỉ hỗ trợ trên Windows. Vui lòng cài Docker Engine theo distro của bạn.")
        return False

    winget = has_winget()
    if winget:
        print("  Thử cài đặt Docker Desktop qua winget...")
        res = run_cmd(
            [
                winget,
                "install",
                "-e",
                "--id",
                "Docker.DockerDesktop",
                "--accept-package-agreements",
                "--accept-source-agreements",
            ],
            timeout=600,
        )
        if res.returncode == 0:
            print("  [OK] Cài đặt Docker Desktop qua winget hoàn tất.")
            return True
        print("  [WARN] winget không cài được Docker Desktop, thử tải bộ cài chính thức...")

    try:
        with tempfile.TemporaryDirectory(prefix="ca_docker_") as td:
            installer = Path(td) / "DockerDesktopInstaller.exe"
            download_file(DOCKER_INSTALLER_URL, installer)
            if not is_admin():
                print("  [INFO] Trình cài đặt Docker Desktop có thể yêu cầu quyền Administrator (UAC).")
            res = run_cmd([str(installer), "install", "--quiet"], timeout=600)
            if res.returncode == 0:
                print("  [OK] Cài đặt Docker Desktop hoàn tất.")
                return True
            print(f"  [FAIL] Docker installer thoát với mã lỗi {res.returncode}.")
            return False
    except Exception as exc:
        print(f"  [FAIL] Lỗi tải/cài Docker Desktop: {exc}")
        return False


def check_and_handle_ollama(ctx: InstallerContext) -> tuple[Optional[str], bool]:
    print("\n[7/9] Kiểm tra Ollama (LLM runtime cho pipeline Owen / AI Feedback)...")
    print("  Lưu ý: 'Owen' là pipeline phân tích lỗi/RAG của dự án; 'Ollama' là server chạy model LLM cục bộ.")

    ollama_bin = find_ollama_binary()
    if not ollama_bin:
        print("  [MISSING] Ollama chưa được cài đặt.")
        want_install = prompt_yes_no(
            "Ollama chưa được cài đặt. Bạn có muốn tải và cài đặt Ollama không? (Y/N)",
            ctx,
            default=False,
        )
        if not want_install:
            msg = "Các chức năng phụ thuộc Ollama (AI Feedback, Owen LLM annotation) sẽ không hoạt động. ASTNN/CodeBERT/CodeClassifier vẫn hoạt động độc lập."
            print(f"  [SKIP] Bỏ qua cài đặt Ollama. {msg}")
            ctx.record("Ollama", "Bỏ qua", note="Người dùng từ chối cài đặt", affected=msg)
            return None, False

        if not install_ollama():
            ctx.record(
                "Ollama",
                "Thất bại",
                note="Cài đặt thất bại",
                error="Không thể tải/cài đặt Ollama.",
                remedy="Tải thủ công từ https://ollama.com/download",
                affected="AI Feedback và Owen LLM annotation.",
            )
            return None, False

        ollama_bin = find_ollama_binary()
        if not ollama_bin:
            ctx.record(
                "Ollama",
                "Cảnh báo",
                note="Đã chạy installer nhưng chưa tìm thấy ollama.exe trong PATH",
                remedy="Mở terminal mới và chạy lại install.py.",
            )
            return None, False

    # Ollama already installed — ALWAYS reuse existing version, never reinstall/overwrite
    ver_res = run_cmd([ollama_bin, "--version"], timeout=10)
    ver_text = (ver_res.stdout or ver_res.stderr or "không rõ").strip().replace("\n", " | ")
    print(f"  [OK] Đã tìm thấy Ollama: {ollama_bin}")
    print(f"       Phiên bản: {ver_text} (giữ nguyên phiên bản hiện có)")

    if ctx.args.skip_ollama:
        ctx.record("Ollama", "Bỏ qua", note=f"{ver_text} (--skip-ollama)")
        return ollama_bin, False

    tags = get_ollama_tags(ctx.ollama_base_url, timeout=2.0)
    if tags is not None:
        print(f"  [OK] Ollama service đang chạy tại {ctx.ollama_base_url}")
        ctx.record("Ollama", "Thành công", note=f"{ver_text} (service đang chạy)")
        return ollama_bin, True

    print(f"  [WARN] Ollama service chưa chạy tại {ctx.ollama_base_url}.")
    if ctx.args.check_only:
        ctx.record(
            "Ollama",
            "Cảnh báo",
            note=f"{ver_text} (service chưa chạy)",
            remedy="Chạy 'ollama serve' hoặc mở ứng dụng Ollama.",
        )
        return ollama_bin, False

    print(f"  Đang khởi động Ollama service ({ollama_bin} serve)...")
    env = os.environ.copy()
    env.setdefault("OLLAMA_ORIGINS", "*")
    try:
        subprocess.Popen(
            [ollama_bin, "serve"],
            env=env,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            creationflags=subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0,
        )
    except Exception as exc:
        print(f"  [FAIL] Không thể khởi động Ollama service: {exc}")
        ctx.record(
            "Ollama",
            "Thất bại",
            note=ver_text,
            error=str(exc),
            remedy="Chạy 'ollama serve' thủ công trong terminal.",
            affected="AI Feedback và Owen LLM annotation.",
        )
        return ollama_bin, False

    print("  Đang chờ Ollama sẵn sàng...", end="", flush=True)
    deadline = time.monotonic() + 25
    while time.monotonic() < deadline:
        if get_ollama_tags(ctx.ollama_base_url, timeout=1.5) is not None:
            print(" [OK]")
            ctx.record("Ollama", "Thành công", note=f"{ver_text} (service sẵn sàng)")
            return ollama_bin, True
        print(".", end="", flush=True)
        time.sleep(0.5)
    print(" [TIMEOUT]")
    ctx.record(
        "Ollama",
        "Thất bại",
        note=f"{ver_text} (service timeout)",
        error=f"Ollama không phản hồi tại {ctx.ollama_base_url} sau 25 giây.",
        remedy="Kiểm tra cổng 11434 và chạy 'ollama serve' thủ công để xem lỗi.",
        affected="AI Feedback và Owen LLM annotation.",
    )
    return ollama_bin, False


def install_ollama() -> bool:
    if sys.platform != "win32":
        print("  [INFO] Tự động cài Ollama chỉ hỗ trợ trên Windows. Trên Linux/macOS xem https://ollama.com/download")
        return False
    try:
        with tempfile.TemporaryDirectory(prefix="ca_ollama_") as td:
            installer = Path(td) / "OllamaSetup.exe"
            download_file(OLLAMA_INSTALLER_URL, installer)
            res = run_cmd([str(installer), "/VERYSILENT", "/NORESTART"], timeout=300)
            if res.returncode == 0:
                print("  [OK] Cài đặt Ollama hoàn tất.")
                return True
            print(f"  [FAIL] Ollama installer thoát với mã lỗi {res.returncode}.")
            return False
    except Exception as exc:
        print(f"  [FAIL] Lỗi tải/cài Ollama: {exc}")
        return False


def check_ai_models(ctx: InstallerContext, ollama_bin: Optional[str], ollama_running: bool) -> None:
    print("\n[8/9] Kiểm tra AI Models (phân biệt rõ model nội bộ và model Ollama)...")

    # 1. Local ML Models (ASTNN, CodeBERT, CodeClassifier) — NOT Ollama models
    local_checks = [
        ("ASTNN", (MODELS_DIR / "astnn" / "model.pt",), MODELS_DIR / "astnn" / "model.json"),
        ("CodeBERT", (MODELS_DIR / "codebert" / "model_static.pt", MODELS_DIR / "codebert" / "model.safetensors"), MODELS_DIR / "codebert" / "config.json"),
        ("CodeClassifier", (MODELS_DIR / "classifier" / "model.joblib",), None),
    ]
    missing_local: list[str] = []
    present_local: list[str] = []
    for name, primary_candidates, secondary in local_checks:
        found_primary = next((p for p in primary_candidates if p.is_file()), None)
        ok = found_primary is not None and (secondary is None or secondary.is_file())
        if ok and found_primary is not None:
            size_mb = found_primary.stat().st_size / (1024 * 1024)
            print(f"  [OK] Local ML — {name}: {found_primary.relative_to(PROJECT_ROOT)} ({size_mb:.1f} MB)")
            present_local.append(name)
        else:
            expected_path = primary_candidates[0].relative_to(PROJECT_ROOT)
            print(f"  [MISSING] Local ML — {name}: thiếu file checkpoint tại {expected_path}")
            missing_local.append(name)

    # 2. Ollama Model configured in project (.env / app/config.py)
    target_model = ctx.ollama_model
    ollama_model_status = "Chưa kiểm tra"
    if not ctx.qwen_enabled:
        print("  [INFO] Ollama đã bị tắt trong cấu hình (QWEN_ENABLED=0).")
        ollama_model_status = "Ollama tắt"
    elif not ollama_bin or not ollama_running:
        print(f"  [WARN] Không thể kiểm tra model Ollama '{target_model}' vì Ollama chưa chạy.")
        ollama_model_status = f"Thiếu/chưa kiểm tra ({target_model})"
    else:
        tags = get_ollama_tags(ctx.ollama_base_url, timeout=3.0) or []
        matched = any(t == target_model or t.startswith(f"{target_model}:") for t in tags)
        if matched:
            print(f"  [OK] Ollama model '{target_model}' đã tồn tại (không tải lại).")
            ollama_model_status = f"Có sẵn: {target_model}"
        else:
            print(f"  [MISSING] Ollama model '{target_model}' chưa có trên máy.")
            if prompt_yes_no(
                f"Model Ollama '{target_model}' chưa có. Bạn có muốn tải ngay không? (Y/N)",
                ctx,
                default=False,
            ):
                print(f"  Đang tải '{target_model}' qua ollama pull...")
                res = subprocess.run([ollama_bin, "pull", target_model], check=False)
                if res.returncode == 0:
                    print(f"  [OK] Đã tải model '{target_model}'.")
                    ollama_model_status = f"Đã tải: {target_model}"
                else:
                    print(f"  [FAIL] Tải model '{target_model}' thất bại (exit {res.returncode}).")
                    ollama_model_status = f"Tải lỗi: {target_model}"
            else:
                print(f"  [SKIP] Bỏ qua tải '{target_model}'. Chức năng AI Feedback/Owen sẽ không có LLM cục bộ.")
                ollama_model_status = f"Thiếu: {target_model}"

    note = f"Local: {', '.join(present_local) or 'không có'} | Ollama: {ollama_model_status}"
    ollama_missing = ollama_model_status.startswith(("Thiếu", "Tải lỗi"))
    if missing_local or ollama_missing:
        remedies: list[str] = []
        if ollama_missing:
            remedies.append(f"Chạy 'ollama pull {target_model}' để tải model Ollama.")
        if missing_local:
            remedies.append(f"Kiểm tra thư mục models/ cho các checkpoint còn thiếu: {', '.join(missing_local)}.")
        ctx.record(
            "AI Models",
            "Thiếu",
            note=note,
            remedy=" ".join(remedies),
        )
    else:
        ctx.record("AI Models", "Thành công", note=note)


def setup_dependencies(ctx: InstallerContext, go_bin: Optional[str]) -> None:
    print("\n[9/9] Kiểm tra & cài đặt Dependencies, cấu hình .env, Docker Runner và Database...")

    # Ensure .env files exist (never overwrite existing ones!)
    for src, dst in ((ENV_EXAMPLE_FILE, ENV_FILE), (BACKEND_ENV_EXAMPLE_FILE, BACKEND_ENV_FILE)):
        if not dst.exists() and src.is_file():
            if not ctx.args.check_only:
                shutil.copy2(src, dst)
                print(f"  [AUTO] Đã tạo {dst.relative_to(PROJECT_ROOT)} từ {src.name}")
            else:
                print(f"  [CHECK-ONLY] Chưa có {dst.relative_to(PROJECT_ROOT)} (sẽ tạo từ {src.name})")
        elif dst.exists():
            print(f"  [OK] Giữ nguyên file cấu hình: {dst.relative_to(PROJECT_ROOT)}")

    dep_ok = True
    dep_notes: list[str] = []

    # Python venv + requirements
    if not VENV_PYTHON.is_file():
        if ctx.args.check_only:
            print(f"  [CHECK-ONLY] Chưa có .venv tại {VENV_DIR}")
            dep_ok = False
            dep_notes.append("chưa có .venv")
        else:
            print(f"  Đang tạo Python virtual environment tại {VENV_DIR}...")
            res = run_cmd([sys.executable, "-m", "venv", str(VENV_DIR)], cwd=PROJECT_ROOT, timeout=180)
            if res.returncode != 0:
                print(f"  [FAIL] Không tạo được .venv: {res.stderr.strip()}")
                dep_ok = False
                dep_notes.append("tạo .venv lỗi")

    if VENV_PYTHON.is_file():
        # Quick check of core imports before running pip install
        check_py = run_cmd(
            [str(VENV_PYTHON), "-c", "import fastapi, uvicorn, requests, sklearn; print('ok')"],
            cwd=PROJECT_ROOT,
            timeout=30,
        )
        if check_py.returncode == 0:
            print("  [OK] Python core dependencies (fastapi, uvicorn, requests, sklearn) đã sẵn sàng.")
            dep_notes.append("Python core OK")
        elif ctx.args.check_only:
            print("  [MISSING] Thiếu Python core dependencies trong .venv.")
            dep_ok = False
            dep_notes.append("thiếu Python core")
        elif REQUIREMENTS_FILE.is_file():
            print("  Đang cài đặt dependencies từ requirements.txt...")
            res = run_cmd(
                [str(VENV_PYTHON), "-m", "pip", "install", "-r", str(REQUIREMENTS_FILE)],
                cwd=PROJECT_ROOT,
                timeout=600,
            )
            if res.returncode == 0:
                print("  [OK] Đã cài xong requirements.txt.")
                dep_notes.append("Python core đã cài")
            else:
                print(f"  [FAIL] Cài requirements.txt thất bại: {res.stderr.strip()[-400:]}")
                dep_ok = False
                dep_notes.append("pip requirements.txt lỗi")

        # Check ML dependencies (optional prompt if missing)
        check_ml = run_cmd(
            [str(VENV_PYTHON), "-c", "import torch, transformers, tree_sitter; print('ok')"],
            cwd=PROJECT_ROOT,
            timeout=60,
        )
        if check_ml.returncode == 0:
            print("  [OK] Python ML dependencies (torch, transformers, tree_sitter) đã sẵn sàng.")
            dep_notes.append("Python ML OK")
        elif not ctx.args.check_only and REQUIREMENTS_ML_FILE.is_file():
            print("  [MISSING] Thiếu thư viện ML (torch/transformers/tree-sitter).")
            if prompt_yes_no("Bạn có muốn cài đặt requirements-ml.txt (ASTNN/CodeBERT) không? (Y/N)", ctx, default=True):
                res = run_cmd(
                    [str(VENV_PYTHON), "-m", "pip", "install", "-r", str(REQUIREMENTS_ML_FILE)],
                    cwd=PROJECT_ROOT,
                    timeout=900,
                )
                if res.returncode == 0:
                    print("  [OK] Đã cài xong requirements-ml.txt.")
                    dep_notes.append("Python ML đã cài")
                else:
                    print(f"  [WARN] Cài requirements-ml.txt thất bại: {res.stderr.strip()[-400:]}")
                    dep_notes.append("Python ML lỗi")
            else:
                dep_notes.append("Python ML bỏ qua")
        else:
            dep_notes.append("thiếu Python ML")

    # Go dependencies
    if go_bin and (BACKEND_DIR / "go.mod").is_file():
        if ctx.args.check_only:
            print("  [OK] Tìm thấy backend/go.mod (sẽ chạy go mod download khi cài).")
            dep_notes.append("Go go.mod OK")
        else:
            print("  Đang tải Go dependencies (go mod download)...")
            res = run_cmd([go_bin, "mod", "download"], cwd=BACKEND_DIR, timeout=300)
            if res.returncode == 0:
                print("  [OK] Go dependencies sẵn sàng.")
                dep_notes.append("Go deps OK")
            else:
                print(f"  [FAIL] go mod download lỗi: {res.stderr.strip()[-300:]}")
                dep_ok = False
                dep_notes.append("Go deps lỗi")
    else:
        dep_ok = False
        dep_notes.append("Go chưa sẵn sàng")

    # Frontend note (pure HTML/CSS/Vanilla JS — no Node.js needed!)
    print("  [INFO] Frontend là HTML/CSS/Vanilla JS (app/static/) — không cần Node.js/npm.")
    ctx.record("Dependencies", "Thành công" if dep_ok else "Thất bại", note="; ".join(dep_notes))

    # SQLite database directory check (never delete or overwrite!)
    db_dir = DEFAULT_DB_PATH.parent
    if not ctx.args.check_only:
        db_dir.mkdir(parents=True, exist_ok=True)
    if DEFAULT_DB_PATH.is_file():
        size_kb = DEFAULT_DB_PATH.stat().st_size / 1024
        print(f"  [OK] Database SQLite hiện có được giữ nguyên: {DEFAULT_DB_PATH.relative_to(PROJECT_ROOT)} ({size_kb:.0f} KB)")
        ctx.record("Database", "Thành công", note=f"Giữ nguyên DB hiện có ({size_kb:.0f} KB)")
    else:
        print("  [INFO] SQLite DB sẽ được Go Backend tự tạo và chạy migration 001–010 khi khởi động lần đầu.")
        ctx.record("Database", "Thành công", note="Sẽ tự tạo khi khởi động lần đầu")


def build_docker_runner(ctx: InstallerContext, docker_cli: Optional[str], docker_ready: bool) -> None:
    print("\n[Docker Build] Kiểm tra & build sandbox runner image...")
    if not RUNNER_DOCKERFILE.is_file():
        ctx.record(
            "Docker Build",
            "Thất bại",
            note="Thiếu runner/Dockerfile",
            error=f"Không tìm thấy {RUNNER_DOCKERFILE}",
        )
        return

    if ctx.args.skip_docker or not docker_cli or not docker_ready:
        ctx.record(
            "Docker Build",
            "Bỏ qua",
            note="Docker Engine chưa sẵn sàng hoặc bị bỏ qua",
            affected="Chạy C++ trong container sandbox cô lập.",
        )
        return

    # Check if image already exists
    inspect_res = run_cmd([docker_cli, "image", "inspect", ctx.runner_image], timeout=10)
    if inspect_res.returncode == 0:
        print(f"  [OK] Image '{ctx.runner_image}' đã tồn tại (không xóa, giữ nguyên cache).")
        ctx.record("Docker Build", "Thành công", note=f"Image có sẵn: {ctx.runner_image}")
        return

    if ctx.args.check_only:
        print(f"  [CHECK-ONLY] Chưa có image '{ctx.runner_image}'.")
        ctx.record("Docker Build", "Thiếu", note=f"Chưa build: {ctx.runner_image}")
        return

    print(f"  Đang build Docker image '{ctx.runner_image}' từ runner/Dockerfile...")
    res = subprocess.run(
        [docker_cli, "build", "-t", ctx.runner_image, str(RUNNER_DIR)],
        cwd=str(PROJECT_ROOT),
        check=False,
    )
    if res.returncode == 0:
        print(f"  [OK] Build thành công '{ctx.runner_image}'.")
        ctx.record("Docker Build", "Thành công", note=f"Đã build: {ctx.runner_image}")
    else:
        print(f"  [FAIL] Build thất bại (exit {res.returncode}).")
        ctx.record(
            "Docker Build",
            "Thất bại",
            note=ctx.runner_image,
            error=f"docker build thoát với mã {res.returncode}",
            remedy=f"Chạy thủ công: docker build -t {ctx.runner_image} runner",
            affected="Chạy C++ trong Docker sandbox cô lập.",
        )


def print_summary(ctx: InstallerContext) -> None:
    print("\n" + "=" * 78)
    print("TỔNG KẾT CÀI ĐẶT CODE_ANALYSIS")
    print("=" * 78)
    print(f"{'Thành phần':<16} | {'Trạng thái':<12} | {'Ghi chú'}")
    print("-" * 78)
    for r in ctx.results:
        print(f"{r.name:<16} | {r.status:<12} | {r.note}")
    print("=" * 78)

    issues = [r for r in ctx.results if r.error or r.remedy or r.affected]
    if issues:
        print("\nCHI TIẾT CẢNH BÁO / LỖI / HƯỚNG XỬ LÝ:")
        for r in issues:
            if r.status == "Thành công":
                continue
            print(f"\n- [{r.name}] ({r.status})")
            if r.error:
                print(f"    Nguyên nhân: {r.error}")
            if r.remedy:
                print(f"    Hướng xử lý: {r.remedy}")
            if r.affected:
                print(f"    Chức năng ảnh hưởng: {r.affected}")

    print("\nLưu ý kiến trúc:")
    print("  - Dự án KHÔNG dùng docker-compose.yml; Docker chỉ dùng chạy sandbox runner/Dockerfile.")
    print("  - Dự án KHÔNG dùng Node.js/npm; Frontend là HTML/CSS/Vanilla JS tại app/static/.")
    print("  - Bước tiếp theo để khởi động toàn bộ hệ thống: python start_all.py")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Code_Analysis Automated Installer")
    parser.add_argument("--check-only", action="store_true", help="Chỉ kiểm tra môi trường, không cài đặt/build.")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--yes", action="store_true", help="Tự động chọn Y cho các câu hỏi cài đặt/tải model.")
    group.add_argument("--no", action="store_true", help="Tự động chọn N cho các câu hỏi cài đặt/tải model.")
    parser.add_argument("--skip-docker", action="store_true", help="Bỏ qua chờ Docker Engine và build image.")
    parser.add_argument("--skip-ollama", action="store_true", help="Bỏ qua khởi động Ollama và tải model.")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    ctx = InstallerContext(args)

    print("=" * 78)
    print("   CODE_ANALYSIS — BỘ CÀI ĐẶT & KIỂM TRA MÔI TRƯỜNG TỰ ĐỘNG")
    print("=" * 78)
    print(f"Thư mục dự án: {PROJECT_ROOT}")
    if args.check_only:
        print("Chế độ: CHECK-ONLY (không thay đổi hệ thống)")

    try:
        check_windows(ctx)
        py_ok = check_python(ctx)
        if not py_ok:
            print_summary(ctx)
            return 1
        check_git(ctx)
        go_bin = check_and_install_go(ctx)
        check_gpp(ctx)
        docker_cli, docker_ready = check_and_handle_docker(ctx)
        ollama_bin, ollama_running = check_and_handle_ollama(ctx)
        check_ai_models(ctx, ollama_bin, ollama_running)
        setup_dependencies(ctx, go_bin)
        build_docker_runner(ctx, docker_cli, docker_ready)
    except KeyboardInterrupt:
        print("\n\n[CANCELLED] Người dùng đã hủy cài đặt (Ctrl+C). Không có dữ liệu nào bị xóa.")
        return 130

    print_summary(ctx)
    has_failure = any(r.status == "Thất bại" for r in ctx.results)
    return 1 if has_failure else 0


if __name__ == "__main__":
    sys.exit(main())
