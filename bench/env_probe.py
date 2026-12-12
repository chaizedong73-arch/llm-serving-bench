"""Environment probe: writes machine/software facts that every benchmark run must carry.

No GPU is present on this machine; nothing here pretends otherwise.
"""
from __future__ import annotations

import json
import os
import platform
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]


def _git_commit() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=REPO, text=True, timeout=10
        ).strip()
    except Exception:
        return "unknown"


def _cpu_name() -> str:
    if sys.platform == "win32":
        try:
            out = subprocess.check_output(
                [
                    "powershell",
                    "-NoProfile",
                    "-Command",
                    "(Get-CimInstance Win32_Processor).Name",
                ],
                text=True,
                timeout=20,
            )
            return out.strip()
        except Exception:
            pass
    if sys.platform.startswith("linux"):
        try:
            for line in open("/proc/cpuinfo", encoding="utf-8"):
                if line.startswith("model name"):
                    return line.split(":", 1)[1].strip()
        except Exception:
            pass
    return platform.processor() or "unknown"


def _total_ram_gb() -> float | None:
    try:
        import psutil

        return round(psutil.virtual_memory().total / 1024**3, 1)
    except Exception:
        return None


def _package_version(mod: str) -> str | None:
    try:
        m = __import__(mod)
        return getattr(m, "__version__", None)
    except Exception:
        return None


def _physical_cores() -> int | None:
    try:
        import psutil

        return psutil.cpu_count(logical=False)
    except Exception:
        return None


def _ort_providers() -> list[str] | None:
    try:
        import onnxruntime as ort

        return list(ort.get_available_providers())
    except Exception:
        return None


def _python_executable() -> str:
    executable = Path(sys.executable).absolute()
    try:
        return "<repo>/" + executable.relative_to(REPO).as_posix()
    except ValueError:
        return "<python-env>/" + executable.name


def probe() -> dict:
    facts = {
        "probed_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "git_commit": _git_commit(),
        "py_platform": sys.platform,
        "os": platform.platform(),
        "python": sys.version.split()[0],
        "python_executable": _python_executable(),
        "cpu_name": _cpu_name(),
        "cpu_cores_physical": _physical_cores(),
        "cpu_cores_logical": os.cpu_count(),
        "ram_total_gb": _total_ram_gb(),
        "gpu": {
            "nvidia_cuda_available": False,
            "notes": "CPU-only machine; no NVIDIA GPU. CUDA/Triton work is Colab T4 only.",
        },
        "packages": {
            "torch": _package_version("torch"),
            "transformers": _package_version("transformers"),
            "onnxruntime": _package_version("onnxruntime"),
            "numpy": _package_version("numpy"),
            "psutil": _package_version("psutil"),
        },
        "onnxruntime_providers": _ort_providers(),
        "wsl": _wsl_info(),
    }
    try:
        import torch

        facts["torch_num_threads"] = torch.get_num_threads()
        facts["torch_cuda_available"] = torch.cuda.is_available()
        facts["torch_mkldnn"] = bool(torch.backends.mkldnn.is_available())
    except Exception:
        facts["torch_num_threads"] = None
    return facts


def _wsl_info() -> dict:
    """Probe WSL2 presence without assuming a distro is installed."""
    if sys.platform != "win32":
        return {"host": False}
    exe = shutil.which("wsl")
    if not exe:
        return {"installed": False}
    try:
        raw = subprocess.run(
            ["wsl", "-l", "-v"],
            capture_output=True,
            timeout=30,
        ).stdout
        # wsl.exe emits UTF-16LE with NUL bytes on Windows.
        text = raw.decode("utf-16-le", errors="ignore") if b"\x00" in raw else raw.decode(errors="ignore")
        return {"installed": True, "distros_listing": " ".join(text.split())}
    except Exception as exc:  # pragma: no cover - environment dependent
        return {"installed": True, "error": repr(exc)}


if __name__ == "__main__":
    print(json.dumps(probe(), indent=2, ensure_ascii=False))
