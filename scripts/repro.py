"""Single-command clean-environment reproduction script.

Creates a fresh .venv (unless --no-venv), installs CPU-only requirements, runs
pytest (15 tests) + <60s HTTP SSE smoke benchmark, and records exact phase
timings to logs/repro_timing.json.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]


def _venv_python(venv_dir: Path) -> Path:
    if sys.platform == "win32":
        return venv_dir / "Scripts" / "python.exe"
    return venv_dir / "bin" / "python"


def _run(cmd: list[str], env: dict[str, str]) -> float:
    print(f"\n>>> {' '.join(cmd)}", flush=True)
    t0 = time.perf_counter()
    subprocess.run(cmd, cwd=REPO, env=env, check=True)
    return round(time.perf_counter() - t0, 2)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--venv", default=".venv")
    p.add_argument("--no-venv", action="store_true", help="use current interpreter instead of creating .venv")
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--out", default="logs/repro_timing.json")
    args = p.parse_args(argv)

    env = os.environ.copy()
    env["OMP_NUM_THREADS"] = str(args.threads)
    env["MKL_NUM_THREADS"] = str(args.threads)

    t_all = time.perf_counter()
    timings: dict[str, float] = {}

    if args.no_venv:
        py = sys.executable
    else:
        venv_dir = REPO / args.venv
        if not venv_dir.exists():
            timings["venv_create_s"] = _run([sys.executable, "-m", "venv", str(venv_dir)], env)
        py = str(_venv_python(venv_dir))
        timings["pip_install_s"] = _run(
            [
                py,
                "-m",
                "pip",
                "install",
                "--extra-index-url",
                "https://download.pytorch.org/whl/cpu",
                "-r",
                "requirements.txt",
            ],
            env,
        )

    timings["pytest_s"] = _run([py, "-m", "pytest", "-v", "tests/"], env)
    timings["smoke_ci_s"] = _run(
        [py, "-m", "bench.smoke_ci", "--threads", str(args.threads), "--out", "logs/smoke_ci"],
        env,
    )
    timings["total_s"] = round(time.perf_counter() - t_all, 2)

    out_path = REPO / args.out
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(timings, indent=2) + "\n", encoding="utf-8")
    print(f"\n[repro] DONE timings={timings} -> {out_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
