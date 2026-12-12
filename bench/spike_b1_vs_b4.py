"""48h Spike: Same-machine, same-model batch=1 vs batch=4 (3 repetitions each).

Measures TTFT (p50/p95), TPOT (p50/p95), and system throughput (tokens/s) with
mean +/- std and peak-to-peak fluctuation across 3 interleaved repetitions, then
evaluates the following two stop criteria:
  - Kill 1: 3-run p95 fluctuation > 30% -> switch to relative comparison + noise note
  - Kill 2: batch=4 throughput speedup < 1.2x -> drop Paged KV narrative, downgrade
            to edge inference runtime selection (HF / ONNX / llama.cpp)

Strictly capped to --threads 4 to avoid contention with other CPU-intensive jobs.
No new serving features added.
"""
from __future__ import annotations

import argparse
import gc
import os
import statistics
import sys
import time
from pathlib import Path
from typing import Any

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from bench.compare_baseline import run_hf_generate_b1, run_paged_cb
from bench.env_probe import probe
from bench.metrics import RssSampler, new_run_id, now_iso, percentile, write_json
from bench.naive_generate import decode_once
from bench.prompts import token_ids_for_length

REPO = Path(__file__).resolve().parents[1]


@torch.inference_mode()
def run_torch_static_b4(
    model,
    prompt_len: int,
    gen_tokens: int,
    tok,
    batch_size: int = 4,
) -> dict[str, Any]:
    """Plain PyTorch static batch=4 (equal-length prompt) to isolate CPU batching ceiling."""
    pids = token_ids_for_length(tok, prompt_len)
    inp = torch.tensor([pids] * batch_size, dtype=torch.long)
    gc.collect()
    with RssSampler(interval_s=0.02) as rss:
        t0 = time.perf_counter()
        res = decode_once(model, inp, gen_tokens)
        wall_ms = (time.perf_counter() - t0) * 1000
    total_gen = batch_size * gen_tokens
    return {
        "name": f"torch_static_b{batch_size}",
        "max_batch_size": batch_size,
        "wall_ms": round(wall_ms, 2),
        "system_throughput_tok_s": round(total_gen / (wall_ms / 1000), 2),
        "service_ttft_p50_ms": round(res["ttft_ms"], 2),
        "service_ttft_p95_ms": round(res["ttft_ms"], 2),
        "burst_ttft_p50_ms": round(res["ttft_ms"], 2),
        "burst_ttft_p95_ms": round(res["ttft_ms"], 2),
        "tpot_p50_ms": round(res["tpot_ms"], 2),
        "tpot_p95_ms": round(res["tpot_ms"], 2),
        "peak_rss_mb": round(rss.peak_bytes / 1024**2, 1),
    }


def _agg(values: list[float]) -> dict[str, float]:
    m = statistics.mean(values)
    sd = statistics.stdev(values) if len(values) > 1 else 0.0
    cv_pct = (sd / m * 100.0) if m > 0 else 0.0
    range_pct = ((max(values) - min(values)) / m * 100.0) if m > 0 else 0.0
    return {
        "values": [round(v, 2) for v in values],
        "mean": round(m, 2),
        "std": round(sd, 2),
        "cv_pct": round(cv_pct, 2),
        "range_pct": round(range_pct, 2),
    }


def summarize_config(name: str, batch_size: int, runs: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "name": name,
        "batch_size": batch_size,
        "reps": len(runs),
        "wall_ms": _agg([r["wall_ms"] for r in runs]),
        "throughput_tok_s": _agg([r["system_throughput_tok_s"] for r in runs]),
        "service_ttft_p50_ms": _agg([r["service_ttft_p50_ms"] for r in runs]),
        "service_ttft_p95_ms": _agg([r["service_ttft_p95_ms"] for r in runs]),
        "burst_ttft_p50_ms": _agg([r["burst_ttft_p50_ms"] for r in runs]),
        "burst_ttft_p95_ms": _agg([r["burst_ttft_p95_ms"] for r in runs]),
        "tpot_p50_ms": _agg([r["tpot_p50_ms"] for r in runs]),
        "tpot_p95_ms": _agg([r["tpot_p95_ms"] for r in runs]),
        "peak_rss_mb": _agg([r["peak_rss_mb"] for r in runs]),
    }


def evaluate_kills(
    s_b1: dict[str, Any],
    s_cb4: dict[str, Any],
    s_st4: dict[str, Any],
    raw_b1: list[dict[str, Any]],
    raw_cb4: list[dict[str, Any]],
    raw_st4: list[dict[str, Any]],
) -> dict[str, Any]:
    # Kill 1: p95 fluctuation > 30% across 3 runs (check max-min / mean for TTFT p95 & TPOT p95)
    p95_flucts = {
        "b1_svc_ttft_p95_range_pct": s_b1["service_ttft_p95_ms"]["range_pct"],
        "b1_tpot_p95_range_pct": s_b1["tpot_p95_ms"]["range_pct"],
        "cb4_svc_ttft_p95_range_pct": s_cb4["service_ttft_p95_ms"]["range_pct"],
        "cb4_tpot_p95_range_pct": s_cb4["tpot_p95_ms"]["range_pct"],
        "st4_ttft_p95_range_pct": s_st4["service_ttft_p95_ms"]["range_pct"],
        "st4_tpot_p95_range_pct": s_st4["tpot_p95_ms"]["range_pct"],
    }
    max_p95_fluct_pct = max(p95_flucts.values())
    kill1_triggered = max_p95_fluct_pct > 30.0

    # Kill 2: batch=4 throughput speedup < 1.2x
    cb4_paired = [
        raw_cb4[i]["system_throughput_tok_s"] / raw_b1[i]["system_throughput_tok_s"]
        for i in range(len(raw_b1))
    ]
    st4_paired = [
        raw_st4[i]["system_throughput_tok_s"] / raw_b1[i]["system_throughput_tok_s"]
        for i in range(len(raw_b1))
    ]
    cb4_speedup_mean = round(s_cb4["throughput_tok_s"]["mean"] / s_b1["throughput_tok_s"]["mean"], 3)
    st4_speedup_mean = round(s_st4["throughput_tok_s"]["mean"] / s_b1["throughput_tok_s"]["mean"], 3)
    kill2_cb4_triggered = cb4_speedup_mean < 1.2
    kill2_st4_triggered = st4_speedup_mean < 1.2

    if kill2_cb4_triggered:
        decision = "转向（放弃 Paged KV 叙事，降级为 HF / ONNX / llama.cpp 端侧推理选型对比）"
    elif kill1_triggered:
        decision = "缩小（batch=4 吞吐过线但 3 次 p95 波动 >30%，改为同机相对对比 + 噪声说明）"
    else:
        decision = "继续（batch=4 吞吐提升 >=1.2x 且 3 次 p95 波动 <=30%，满足进入后续迭代条件）"

    return {
        "p95_fluctuations_pct": p95_flucts,
        "max_p95_fluct_pct": round(max_p95_fluct_pct, 2),
        "kill1_p95_fluct_gt_30pct": kill1_triggered,
        "cb4_speedup_mean": cb4_speedup_mean,
        "cb4_speedup_paired": _agg(cb4_paired),
        "st4_speedup_mean": st4_speedup_mean,
        "st4_speedup_paired": _agg(st4_paired),
        "kill2_cb4_speedup_lt_1_2x": kill2_cb4_triggered,
        "kill2_st4_speedup_lt_1_2x": kill2_st4_triggered,
        "decision": decision,
    }


def render_markdown(payload: dict[str, Any]) -> str:
    env = payload["env"]
    cfg = payload["config"]
    verdict = payload["kill_verdict"]
    rows = [payload["summary"]["hf_generate_b1"], payload["summary"]["paged_cb_b4"], payload["summary"]["torch_static_b4"]]
    b1_tput = payload["summary"]["hf_generate_b1"]["throughput_tok_s"]["mean"]

    lines = [
        "# 48h Spike 报告：CPU-only batch=1 vs batch=4（3 次重复带方差）",
        "",
        f"- **三元组（硬件 / 并发 / 输入分布）**：`{env['cpu_name']}`（{env['cpu_cores_physical']}P/{env['cpu_cores_logical']}L, RAM {env['ram_total_gb']} GB, **CPU-only, CUDA=False**, `threads={cfg['threads']}`） / 并发 `batch=1` vs `batch=4`（各 3 次交错重复） / 输入分布 `{cfg['prompt_dist']}`（4 条异构请求，均值 `{statistics.mean(cfg['prompt_dist']):.0f}` tok，`gen={cfg['gen_tokens']}`，共 `{len(cfg['prompt_dist'])*cfg['gen_tokens']}` 输出 token；静态批参照使用等长均值 `{cfg['static_prompt_len']}` × 4）",
        f"- **模型与运行时**：`{cfg['model']}`（`{cfg['dtype']}`，PyTorch `{env['packages']['torch']}` / Transformers `{env['packages']['transformers']}`，纯 greedy `do_sample=False` + `repetition_penalty=1.0`；注：本机已装 `onnxruntime {env['packages']['onnxruntime']}`，为遵守 spike「不加功能」暂未新增 ONNX KV-cache 导出管线）",
        f"- **原始日志**：`{payload['json_relpath']}`（`run_id: {payload['run_id']}`）",
        "",
        "## 一、3 次重复汇总表（mean ± std，含极差波动 `(max-min)/mean`）",
        "",
        "| 配置 | batch | reps | 吞吐 tokens/s (mean ± std) | 吞吐倍率 vs b=1 | Service TTFT p50 (ms) | Service TTFT p95 (ms, 极差%) | TPOT p50 (ms) | TPOT p95 (ms, 极差%) | Peak RSS (MiB) |",
        "|---|---:|---:|---|---:|---|---|---|---|---|",
    ]
    for s in rows:
        tp = s["throughput_tok_s"]
        ratio = tp["mean"] / b1_tput if b1_tput else 0.0
        st50 = s["service_ttft_p50_ms"]
        st95 = s["service_ttft_p95_ms"]
        tp50 = s["tpot_p50_ms"]
        tp95 = s["tpot_p95_ms"]
        rss = s["peak_rss_mb"]
        lines.append(
            f"| `{s['name']}` | {s['batch_size']} | {s['reps']} | "
            f"**{tp['mean']:.2f} ± {tp['std']:.2f}** | **{ratio:.2f}x** | "
            f"{st50['mean']:.1f} ± {st50['std']:.1f} | "
            f"{st95['mean']:.1f} ± {st95['std']:.1f} ({st95['range_pct']:.1f}%) | "
            f"{tp50['mean']:.1f} ± {tp50['std']:.1f} | "
            f"{tp95['mean']:.1f} ± {tp95['std']:.1f} ({tp95['range_pct']:.1f}%) | "
            f"{rss['mean']:.0f} ± {rss['std']:.0f} |"
        )

    lines += [
        "",
        "### 逐次原始读数（交错执行 rep 0 -> 1 -> 2，消除单边热节流偏差）",
        "",
        "| rep | 配置 | 总耗时 (ms) | 吞吐 (tok/s) | Service TTFT p95 (ms) | TPOT p95 (ms) | Peak RSS (MiB) | 与 HF 逐 token 一致 |",
        "|---:|---|---:|---:|---:|---:|---:|---|",
    ]
    for rep_idx in range(cfg["reps"]):
        for key in ("hf_generate_b1", "paged_cb_b4", "torch_static_b4"):
            r = payload["raw_runs"][key][rep_idx]
            m_str = r.get("exact_req_match", "基准" if key == "hf_generate_b1" else "等长参照")
            lines.append(
                f"| {rep_idx} | `{r['name']}` | {r['wall_ms']:.0f} | {r['system_throughput_tok_s']:.2f} | "
                f"{r['service_ttft_p95_ms']:.1f} | {r['tpot_p95_ms']:.1f} | {r['peak_rss_mb']:.0f} | {m_str} |"
            )

    lines += [
        "",
        "## 二、Kill Criteria 判定",
        "",
        f"- **Kill 1（3 次 p95 波动 > 30%）**：最大极差波动 `{verdict['max_p95_fluct_pct']:.1f}%` -> **{'触发 !' if verdict['kill1_p95_fluct_gt_30pct'] else '√ 未触发'}**",
        f"- **Kill 2（batch=4 吞吐提升 < 1.2×）**：`paged_cb_b4` 相对 `hf_generate_b1` 倍率 `{verdict['cb4_speedup_mean']:.2f}x`（配对均值 `{verdict['cb4_speedup_paired']['mean']:.2f} ± {verdict['cb4_speedup_paired']['std']:.2f}x`），`torch_static_b4` 倍率 `{verdict['st4_speedup_mean']:.2f}x` -> **{'触发 !' if verdict['kill2_cb4_speedup_lt_1_2x'] else '√ 未触发'}**",
        f"- **Spike 结论**：**{verdict['decision']}**",
        "",
    ]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", default=".models/Qwen2.5-0.5B-Instruct")
    p.add_argument("--dtype", default="float32", choices=["float32", "bfloat16"])
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--prompt-dist", default="32,64,128,192")
    p.add_argument("--gen-tokens", type=int, default=24)
    p.add_argument("--reps", type=int, default=3)
    p.add_argument("--block-size", type=int, default=16)
    p.add_argument("--cooldown-s", type=float, default=2.0)
    p.add_argument("--out", default="logs/spike_b1_vs_b4_t4")
    p.add_argument("--md-out", default="docs/SPIKE_REPORT.md")
    args = p.parse_args(argv)

    os.environ["OMP_NUM_THREADS"] = str(args.threads)
    os.environ["MKL_NUM_THREADS"] = str(args.threads)
    torch.set_num_threads(args.threads)

    env = probe()
    env["torch_num_threads"] = torch.get_num_threads()

    prompt_lens = [int(x) for x in args.prompt_dist.split(",") if x]
    static_prompt_len = int(round(statistics.mean(prompt_lens)))
    torch_dtype = getattr(torch, args.dtype)

    print(
        f"[spike] threads={torch.get_num_threads()} model={args.model} dtype={args.dtype} "
        f"prompts={prompt_lens} gen={args.gen_tokens} reps={args.reps}",
        flush=True,
    )
    tok = AutoTokenizer.from_pretrained(args.model)
    t0 = time.perf_counter()
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch_dtype)
    model.eval()
    load_ms = round((time.perf_counter() - t0) * 1000, 1)

    prompts = [
        (f"spike-r{i:02d}-p{plen}", token_ids_for_length(tok, plen), args.gen_tokens)
        for i, plen in enumerate(prompt_lens)
    ]

    # Single warmup before timed repetitions
    pad_id = tok.eos_token_id if tok.eos_token_id is not None else 0
    warm = torch.tensor([token_ids_for_length(tok, 16)], dtype=torch.long)
    with torch.inference_mode():
        _ = model.generate(
            input_ids=warm,
            attention_mask=torch.ones_like(warm),
            max_new_tokens=2,
            min_new_tokens=2,
            do_sample=False,
            repetition_penalty=1.0,
            use_cache=True,
            eos_token_id=None,
            pad_token_id=pad_id,
        )

    raw_b1: list[dict[str, Any]] = []
    raw_cb4: list[dict[str, Any]] = []
    raw_st4: list[dict[str, Any]] = []
    max_seq = max(prompt_lens) + args.gen_tokens
    num_blocks = 4 * ((max_seq + args.block_size - 1) // args.block_size)

    for rep in range(args.reps):
        print(f"\n--- REP {rep + 1}/{args.reps} ---", flush=True)
        r1 = run_hf_generate_b1(model, tok, prompts)
        ref_gen = r1.pop("generated_map")
        raw_b1.append(r1)
        print(
            f"  [hf_generate_b1]  wall={r1['wall_ms']:.0f}ms tput={r1['system_throughput_tok_s']:.2f} tok/s "
            f"svc_ttft_p95={r1['service_ttft_p95_ms']:.1f}ms tpot_p95={r1['tpot_p95_ms']:.1f}ms rss={r1['peak_rss_mb']:.0f}MiB",
            flush=True,
        )
        time.sleep(args.cooldown_s)

        r4 = run_paged_cb(
            model=model,
            prompts=prompts,
            max_batch_size=4,
            block_size=args.block_size,
            num_blocks=num_blocks,
            ref_generated=ref_gen,
        )
        raw_cb4.append(r4)
        print(
            f"  [paged_cb_b4]     wall={r4['wall_ms']:.0f}ms tput={r4['system_throughput_tok_s']:.2f} tok/s "
            f"({r4['system_throughput_tok_s']/r1['system_throughput_tok_s']:.2f}x) "
            f"svc_ttft_p95={r4['service_ttft_p95_ms']:.1f}ms tpot_p95={r4['tpot_p95_ms']:.1f}ms "
            f"match={r4['exact_req_match']} rss={r4['peak_rss_mb']:.0f}MiB",
            flush=True,
        )
        time.sleep(args.cooldown_s)

        rst = run_torch_static_b4(model, static_prompt_len, args.gen_tokens, tok, batch_size=4)
        raw_st4.append(rst)
        print(
            f"  [torch_static_b4] wall={rst['wall_ms']:.0f}ms tput={rst['system_throughput_tok_s']:.2f} tok/s "
            f"({rst['system_throughput_tok_s']/r1['system_throughput_tok_s']:.2f}x) "
            f"ttft={rst['service_ttft_p95_ms']:.1f}ms tpot={rst['tpot_p95_ms']:.1f}ms rss={rst['peak_rss_mb']:.0f}MiB",
            flush=True,
        )
        time.sleep(args.cooldown_s)

    s_b1 = summarize_config("hf_generate_b1", 1, raw_b1)
    s_cb4 = summarize_config("paged_cb_b4", 4, raw_cb4)
    s_st4 = summarize_config("torch_static_b4", 4, raw_st4)
    verdict = evaluate_kills(s_b1, s_cb4, s_st4, raw_b1, raw_cb4, raw_st4)

    out_dir = Path(args.out)
    json_path = out_dir / "spike.json"
    run_id = new_run_id("spike_b1_vs_b4_t4")
    payload = {
        "run_id": run_id,
        "started_at_utc": now_iso(),
        "json_relpath": str(json_path).replace("\\", "/"),
        "env": env,
        "config": {
            "model": args.model,
            "dtype": args.dtype,
            "threads": torch.get_num_threads(),
            "prompt_dist": prompt_lens,
            "static_prompt_len": static_prompt_len,
            "gen_tokens": args.gen_tokens,
            "reps": args.reps,
            "block_size": args.block_size,
            "decoding": "greedy (do_sample=False, repetition_penalty=1.0), EOS ignored",
        },
        "load_ms": load_ms,
        "raw_runs": {
            "hf_generate_b1": raw_b1,
            "paged_cb_b4": raw_cb4,
            "torch_static_b4": raw_st4,
        },
        "summary": {
            "hf_generate_b1": s_b1,
            "paged_cb_b4": s_cb4,
            "torch_static_b4": s_st4,
        },
        "kill_verdict": verdict,
    }
    write_json(json_path, payload)

    md_path = Path(args.md_out)
    md_path.parent.mkdir(parents=True, exist_ok=True)
    md_path.write_text(render_markdown(payload), encoding="utf-8")

    print(f"\n=== SPIKE VERDICT ===\n{verdict['decision']}", flush=True)
    print(f"wrote {json_path} & {md_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
