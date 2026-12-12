"""Aggregate one or more run dirs into a markdown table (p50/p95, throughput, memory)."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from bench.metrics import percentile

REPO = Path(__file__).resolve().parents[1]


def summarize_run(path: Path) -> str:
    data = json.loads((path / "records.json").read_text(encoding="utf-8"))
    recs = data["records"]
    cfg = data["config"]
    lines = [
        f"### {data['run_id']}",
        "",
        f"- model: `{cfg['model']}` dtype={cfg['dtype']} threads={cfg['threads']} "
        f"mode={cfg['mode']} reps={cfg['reps']} warmup={cfg['warmup']}",
        f"- env: {data['env']['os']} / {data['env']['cpu_name']} / "
        f"RAM {data['env']['ram_total_gb']} GB / CUDA {data['env'].get('torch_cuda_available')}",
        f"- model load: {data['load_ms']:.0f} ms, RSS after load: {data['rss_after_load_mb']:.0f} MiB",
        "",
        "| mode | batch | prompt | gen | n | TTFT p50 | TTFT p95 | TPOT p50 | TPOT p95 | E2E p50 (ms) | tok/s | KV (MiB/req) | peak RSS (MiB) |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]

    groups: dict[tuple, list] = {}
    for r in recs:
        key = (r["mode"], r["batch_size"], r["prompt_tokens"], r["gen_tokens"])
        groups.setdefault(key, []).append(r)

    for (mode, bs, plen, glen), rows in sorted(groups.items()):
        ttft = [r["ttft_ms"] for r in rows]
        tpot = [r["tpot_ms"] for r in rows]
        e2e = [r["e2e_ms"] for r in rows]
        kv = [r["kv_cache_bytes"] for r in rows]
        rss = [r["peak_rss_mb"] for r in rows]
        # system output throughput: gen_tokens / E2E for bs=1, * bs for static_batch
        tput = sum(bs * glen / (r["e2e_ms"] / 1000) for r in rows) / len(rows)
        lines.append(
            f"| {mode} | {bs} | {plen} | {glen} | {len(rows)} | "
            f"{percentile(ttft, 50):.1f} | {percentile(ttft, 95):.1f} | "
            f"{percentile(tpot, 50):.1f} | {percentile(tpot, 95):.1f} | "
            f"{percentile(e2e, 50):.0f} | {tput:.2f} | "
            f"{sum(kv)/len(kv)/1024**2:.2f} | {max(rss):.0f} |"
        )
    lines.append("")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("runs", nargs="+", help="run dirs, or parent dirs containing run dirs")
    p.add_argument("--out", default="")
    args = p.parse_args(argv)

    dirs: list[Path] = []
    for raw in args.runs:
        d = Path(raw)
        if (d / "records.json").exists():
            dirs.append(d)
        else:
            dirs.extend(sorted(x for x in d.iterdir() if (x / "records.json").exists()))

    text = "\n".join(summarize_run(d) for d in dirs)
    print(text)
    if args.out:
        Path(args.out).write_text(text, encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
