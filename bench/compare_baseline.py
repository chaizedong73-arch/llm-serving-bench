"""Same-protocol baseline comparison:
  HF model.generate (batch=1 sequential)
  vs.
  Self-implemented Paged KV Block Pool + Continuous Batching Scheduler

Both paths run on the EXACT same machine, same loaded Qwen2.5-0.5B-Instruct
weights, same thread count, same greedy decoding (EOS ignored, fixed gen length),
and the EXACT same heterogeneous prompt-length workload.

CPU-only note: there is no NVIDIA GPU on this machine; KV paging benefit here
comes from host RAM reuse (fixed pre-allocated block pool recycled on completion)
and weight-read amortization via continuous batching, NOT GPU VRAM fragmentation.
"""
from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from pathlib import Path
from typing import Any

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.generation.streamers import BaseStreamer

from bench.env_probe import probe
from bench.metrics import RssSampler, new_run_id, now_iso, percentile, write_json
from bench.paged_kv import ContinuousBatchingEngine
from bench.prompts import token_ids_for_length

REPO = Path(__file__).resolve().parents[1]


class _TokenTimerStreamer(BaseStreamer):
    """Records exact arrival time of every generated token inside HF model.generate()."""

    def __init__(self) -> None:
        self.prompt_seen = False
        self.token_times: list[float] = []

    def put(self, value: torch.Tensor) -> None:
        if not self.prompt_seen:
            # HF generate calls streamer.put(prompt_ids) once before decoding
            self.prompt_seen = True
            return
        self.token_times.append(time.perf_counter())

    def end(self) -> None:
        pass


@torch.inference_mode()
def run_hf_generate_b1(
    model,
    tok,
    prompts: list[tuple[str, list[int], int]],
) -> dict[str, Any]:
    """Run official HuggingFace model.generate(batch=1) sequentially over the workload."""
    records: list[dict[str, Any]] = []
    generated_map: dict[str, list[int]] = {}
    pad_id = tok.eos_token_id if tok.eos_token_id is not None else 0

    gc.collect()
    with RssSampler(interval_s=0.02) as rss:
        t_wall0 = time.perf_counter()
        for rid, pids, gtok in prompts:
            input_ids = torch.tensor([pids], dtype=torch.long)
            attention_mask = torch.ones_like(input_ids)
            streamer = _TokenTimerStreamer()
            t0 = time.perf_counter()
            out_ids = model.generate(
                input_ids=input_ids,
                attention_mask=attention_mask,
                max_new_tokens=gtok,
                min_new_tokens=gtok,
                do_sample=False,
                repetition_penalty=1.0,
                use_cache=True,
                eos_token_id=None,
                pad_token_id=pad_id,
                streamer=streamer,
            )
            t_end = time.perf_counter()
            gen_ids = out_ids[0, len(pids) :].tolist()
            generated_map[rid] = gen_ids

            if len(streamer.token_times) >= 2:
                service_ttft_ms = (streamer.token_times[0] - t0) * 1000
                burst_ttft_ms = (streamer.token_times[0] - t_wall0) * 1000
                decode_ms = (streamer.token_times[-1] - streamer.token_times[0]) * 1000
                tpot_ms = decode_ms / (len(streamer.token_times) - 1)
            else:
                service_ttft_ms = (t_end - t0) * 1000
                burst_ttft_ms = (t_end - t_wall0) * 1000
                tpot_ms = float("nan")
            service_e2e_ms = (t_end - t0) * 1000
            burst_e2e_ms = (t_end - t_wall0) * 1000
            records.append(
                {
                    "req_id": rid,
                    "prompt_tokens": len(pids),
                    "gen_tokens": len(gen_ids),
                    "service_ttft_ms": round(service_ttft_ms, 2),
                    "burst_ttft_ms": round(burst_ttft_ms, 2),
                    "tpot_ms": round(tpot_ms, 2),
                    "service_e2e_ms": round(service_e2e_ms, 2),
                    "burst_e2e_ms": round(burst_e2e_ms, 2),
                }
            )
        wall_ms = (time.perf_counter() - t_wall0) * 1000

    total_gen = sum(r["gen_tokens"] for r in records)
    return {
        "name": "hf_generate_b1",
        "max_batch_size": 1,
        "wall_ms": round(wall_ms, 2),
        "system_throughput_tok_s": round(total_gen / (wall_ms / 1000), 2),
        "service_ttft_p50_ms": round(percentile([r["service_ttft_ms"] for r in records], 50), 2),
        "service_ttft_p95_ms": round(percentile([r["service_ttft_ms"] for r in records], 95), 2),
        "burst_ttft_p50_ms": round(percentile([r["burst_ttft_ms"] for r in records], 50), 2),
        "burst_ttft_p95_ms": round(percentile([r["burst_ttft_ms"] for r in records], 95), 2),
        "tpot_p50_ms": round(percentile([r["tpot_ms"] for r in records], 50), 2),
        "tpot_p95_ms": round(percentile([r["tpot_ms"] for r in records], 95), 2),
        "burst_e2e_p50_ms": round(percentile([r["burst_e2e_ms"] for r in records], 50), 2),
        "burst_e2e_p95_ms": round(percentile([r["burst_e2e_ms"] for r in records], 95), 2),
        "peak_rss_mb": round(rss.peak_bytes / 1024**2, 1),
        "rss_delta_mb": round((rss.peak_bytes - rss.start_bytes) / 1024**2, 1),
        "records": records,
        "generated_map": generated_map,
    }


def run_paged_cb(
    model,
    prompts: list[tuple[str, list[int], int]],
    max_batch_size: int,
    block_size: int,
    num_blocks: int,
    ref_generated: dict[str, list[int]],
) -> dict[str, Any]:
    """Run our Paged KV + Continuous Batching engine on the exact same workload."""
    engine = ContinuousBatchingEngine(
        model=model,
        max_batch_size=max_batch_size,
        block_size=block_size,
        num_blocks=num_blocks,
    )
    # Warmup 1 tiny request to warm kernel dispatch without contaminating stats
    _ = engine.run_workload([("warmup", prompts[0][1][:16], 2)])
    # Reset telemetry counters after warmup (keeping the SAME pre-allocated pool)
    engine.pool.total_allocs = 0
    engine.pool.total_frees = 0
    engine.pool.blocks_reused = 0
    engine.pool.peak_blocks_used = 0
    engine.pool.never_used = set(range(engine.pool.num_blocks))

    gc.collect()
    with RssSampler(interval_s=0.02) as rss:
        finished, wall_ms, pool_stats = engine.run_workload(prompts)

    records: list[dict[str, Any]] = []
    exact_req_matches = 0
    exact_tok_matches = 0
    total_toks = 0

    for req in finished:
        service_ttft_ms = (req.first_token_t - req.admit_t) * 1000
        burst_ttft_ms = (req.first_token_t - req.submit_t) * 1000
        service_e2e_ms = (req.step_times[-1] - req.admit_t) * 1000
        burst_e2e_ms = (req.step_times[-1] - req.submit_t) * 1000
        if len(req.step_times) >= 2:
            decode_ms = (req.step_times[-1] - req.step_times[0]) * 1000
            tpot_ms = decode_ms / (len(req.step_times) - 1)
        else:
            tpot_ms = float("nan")

        ref_ids = ref_generated[req.req_id]
        req_match = req.generated_ids == ref_ids
        if req_match:
            exact_req_matches += 1
        tok_m = sum(1 for a, b in zip(req.generated_ids, ref_ids) if a == b)
        exact_tok_matches += tok_m
        total_toks += len(ref_ids)

        records.append(
            {
                "req_id": req.req_id,
                "prompt_tokens": len(req.prompt_ids),
                "gen_tokens": len(req.generated_ids),
                "service_ttft_ms": round(service_ttft_ms, 2),
                "burst_ttft_ms": round(burst_ttft_ms, 2),
                "tpot_ms": round(tpot_ms, 2),
                "service_e2e_ms": round(service_e2e_ms, 2),
                "burst_e2e_ms": round(burst_e2e_ms, 2),
                "exact_match_hf": req_match,
            }
        )

    total_gen = sum(r["gen_tokens"] for r in records)
    return {
        "name": f"paged_cb_b{max_batch_size}",
        "max_batch_size": max_batch_size,
        "block_size": block_size,
        "wall_ms": round(wall_ms, 2),
        "system_throughput_tok_s": round(total_gen / (wall_ms / 1000), 2),
        "service_ttft_p50_ms": round(percentile([r["service_ttft_ms"] for r in records], 50), 2),
        "service_ttft_p95_ms": round(percentile([r["service_ttft_ms"] for r in records], 95), 2),
        "burst_ttft_p50_ms": round(percentile([r["burst_ttft_ms"] for r in records], 50), 2),
        "burst_ttft_p95_ms": round(percentile([r["burst_ttft_ms"] for r in records], 95), 2),
        "tpot_p50_ms": round(percentile([r["tpot_ms"] for r in records], 50), 2),
        "tpot_p95_ms": round(percentile([r["tpot_ms"] for r in records], 95), 2),
        "burst_e2e_p50_ms": round(percentile([r["burst_e2e_ms"] for r in records], 50), 2),
        "burst_e2e_p95_ms": round(percentile([r["burst_e2e_ms"] for r in records], 95), 2),
        "peak_rss_mb": round(rss.peak_bytes / 1024**2, 1),
        "rss_delta_mb": round((rss.peak_bytes - rss.start_bytes) / 1024**2, 1),
        "exact_req_match": f"{exact_req_matches}/{len(finished)}",
        "exact_tok_match": f"{exact_tok_matches}/{total_toks}",
        "pool_stats": pool_stats,
        "records": records,
    }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", default=".models/Qwen2.5-0.5B-Instruct")
    p.add_argument("--dtype", default="float32", choices=["float32", "bfloat16"])
    p.add_argument("--threads", type=int, default=0, help="0 = torch default")
    p.add_argument(
        "--prompt-dist",
        default="32,128,64,192,48,160,96,224",
        help="heterogeneous prompt token lengths shared by HF b=1 and Paged CB",
    )
    p.add_argument("--gen-tokens", type=int, default=32)
    p.add_argument("--batch-sizes", default="2,4")
    p.add_argument("--block-size", type=int, default=16)
    p.add_argument("--out", default="")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    args = parse_args(argv)
    if args.threads:
        torch.set_num_threads(args.threads)

    prompt_lens = [int(x) for x in args.prompt_dist.split(",") if x]
    batch_sizes = [int(x) for x in args.batch_sizes.split(",") if x]

    env = probe()
    env["torch_num_threads"] = torch.get_num_threads()

    torch_dtype = getattr(torch, args.dtype)
    tok = AutoTokenizer.from_pretrained(args.model)
    t0 = time.perf_counter()
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch_dtype)
    model.eval()
    load_ms = (time.perf_counter() - t0) * 1000
    with RssSampler(interval_s=0.05) as s_load:
        time.sleep(0.2)
    rss_after_load_mb = round(s_load.peak_bytes / 1024**2, 1)

    prompts = [
        (f"req-{i:02d}-p{plen}", token_ids_for_length(tok, plen), args.gen_tokens)
        for i, plen in enumerate(prompt_lens)
    ]

    # Warmup HF generate once
    pad_id = tok.eos_token_id if tok.eos_token_id is not None else 0
    _ = model.generate(
        input_ids=torch.tensor([prompts[0][1][:16]], dtype=torch.long),
        attention_mask=torch.ones((1, 16), dtype=torch.long),
        max_new_tokens=2,
        min_new_tokens=2,
        do_sample=False,
        repetition_penalty=1.0,
        use_cache=True,
        eos_token_id=None,
        pad_token_id=pad_id,
    )

    print(
        f"[run] model={args.model} dtype={args.dtype} threads={torch.get_num_threads()} "
        f"workload={prompt_lens} gen={args.gen_tokens}",
        flush=True,
    )
    hf_res = run_hf_generate_b1(model, tok, prompts)
    ref_generated = hf_res.pop("generated_map")
    print(
        f"[hf_generate_b1] wall={hf_res['wall_ms']:.0f}ms "
        f"tput={hf_res['system_throughput_tok_s']:.2f} tok/s "
        f"svc_ttft_p50={hf_res['service_ttft_p50_ms']:.1f}ms burst_ttft_p50={hf_res['burst_ttft_p50_ms']:.1f}ms "
        f"tpot_p50={hf_res['tpot_p50_ms']:.1f}ms peak_rss={hf_res['peak_rss_mb']:.0f}MiB",
        flush=True,
    )

    cb_results: list[dict[str, Any]] = []
    max_seq = max(prompt_lens) + args.gen_tokens
    for bs in batch_sizes:
        # Tight pool sized to max_batch_size concurrent sequences so block recycling is exercised
        blocks_per_seq = (max_seq + args.block_size - 1) // args.block_size
        num_blocks = bs * blocks_per_seq
        cb_res = run_paged_cb(
            model=model,
            prompts=prompts,
            max_batch_size=bs,
            block_size=args.block_size,
            num_blocks=num_blocks,
            ref_generated=ref_generated,
        )
        cb_results.append(cb_res)
        ps = cb_res["pool_stats"]
        speedup = cb_res["system_throughput_tok_s"] / hf_res["system_throughput_tok_s"]
        print(
            f"[{cb_res['name']}] wall={cb_res['wall_ms']:.0f}ms "
            f"tput={cb_res['system_throughput_tok_s']:.2f} tok/s ({speedup:.2f}x) "
            f"svc_ttft_p50={cb_res['service_ttft_p50_ms']:.1f}ms burst_ttft_p50={cb_res['burst_ttft_p50_ms']:.1f}ms "
            f"tpot_p50={cb_res['tpot_p50_ms']:.1f}ms match={cb_res['exact_req_match']} "
            f"pool_reuse={ps['blocks_reused']}/{ps['total_allocs']} ({ps['reuse_ratio']*100:.1f}%) "
            f"peak_rss={cb_res['peak_rss_mb']:.0f}MiB",
            flush=True,
        )

    run_id = new_run_id("compare_hf_vs_paged_cb")
    out_dir = Path(args.out) if args.out else REPO / "logs" / run_id
    payload = {
        "run_id": run_id,
        "started_at_utc": now_iso(),
        "env": env,
        "config": {
            "model": args.model,
            "dtype": args.dtype,
            "threads": torch.get_num_threads(),
            "prompt_dist": prompt_lens,
            "num_requests": len(prompts),
            "gen_tokens": args.gen_tokens,
            "block_size": args.block_size,
            "batch_sizes": batch_sizes,
            "decoding": "greedy (do_sample=False), EOS ignored, fixed gen_tokens",
            "cpu_only_note": "CPU-only host RAM benchmark: Paged KV benefit is host RAM block reuse and continuous-batching weight-read amortization, NOT GPU VRAM fragmentation.",
        },
        "load_ms": round(load_ms, 1),
        "rss_after_load_mb": rss_after_load_mb,
        "hf_generate_b1": hf_res,
        "paged_cb_runs": cb_results,
    }
    write_json(out_dir / "compare.json", payload)
    print(f"\nwrote {out_dir / 'compare.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
