"""Download Qwen2.5-0.5B-Instruct into .models/Qwen2.5-0.5B-Instruct.

Supports HuggingFace/hf-mirror or ModelScope direct HTTP download (useful when
HF/Xet egress throttling hits anonymous downloads).
"""
from __future__ import annotations

import argparse
import os
import urllib.request
from pathlib import Path

MODEL_ID = "Qwen/Qwen2.5-0.5B-Instruct"
FILES = [
    "config.json",
    "generation_config.json",
    "merges.txt",
    "model.safetensors",
    "tokenizer.json",
    "tokenizer_config.json",
    "vocab.json",
]


def download_modelscope(dest: Path) -> None:
    dest.mkdir(parents=True, exist_ok=True)
    base = f"https://modelscope.cn/models/{MODEL_ID}/resolve/master"
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    for name in FILES:
        target = dest / name
        if target.exists() and target.stat().st_size > 0:
            print(f"[skip] {name} ({target.stat().st_size} bytes)")
            continue
        url = f"{base}/{name}"
        print(f"[get]  {url}")
        tmp = dest / f"{name}.part"
        with opener.open(url, timeout=60) as resp, tmp.open("wb") as fh:
            while True:
                chunk = resp.read(1024 * 1024)
                if not chunk:
                    break
                fh.write(chunk)
        tmp.replace(target)
        print(f"[ok]   {name} ({target.stat().st_size} bytes)")


def download_hf(dest: Path) -> None:
    from huggingface_hub import snapshot_download

    os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
    snapshot_download(
        MODEL_ID,
        local_dir=str(dest),
        allow_patterns=["*.json", "*.safetensors", "*.txt", "merges.txt", "vocab.json", "tokenizer*"],
        max_workers=8,
    )


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", choices=["modelscope", "hf"], default="modelscope")
    p.add_argument("--dest", default=".models/Qwen2.5-0.5B-Instruct")
    args = p.parse_args()
    dest = Path(args.dest)
    if args.source == "modelscope":
        download_modelscope(dest)
    else:
        download_hf(dest)
    print("downloaded to", dest.resolve())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
