"""Naive decode baseline: plain PyTorch/HF per-request KV cache, no paging, no batching.

This is the reference point that Paged KV + continuous batching must beat.
Two modes:
  sequential   - one request at a time (concurrency 1)
  static_batch - N identical-length requests padded into one batch (naive batching)

Greedy decoding with EOS ignored so output length is exact and comparable.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from bench.env_probe import probe
from bench.metrics import (
    RequestRecord,
    RssSampler,
    RunResult,
    kv_cache_bytes,
    new_run_id,
    now_iso,
    write_csv,
    write_json,
)
from bench.prompts import token_ids_for_length

REPO = Path(__file__).resolve().parents[1]


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    p.add_argument("--dtype", default="float32", choices=["float32", "bfloat16"])
    p.add_argument("--threads", type=int, default=0, help="0 = torch default")
    p.add_argument("--mode", default="sequential", choices=["sequential", "static_batch", "both"])
    p.add_argument("--prompt-lens", default="32,128,256")
    p.add_argument("--gen-lens", default="32,64")
    p.add_argument("--batch-sizes", default="1,2,4", help="static_batch only")
    p.add_argument("--reps", type=int, default=3)
    p.add_argument("--warmup", type=int, default=1)
    p.add_argument("--out", default="", help="output dir (default logs/<run_id>)")
    return p.parse_args(argv)


def load_model(name: str, dtype: str):
    torch_dtype = getattr(torch, dtype)
    tok = AutoTokenizer.from_pretrained(name)
    t0 = time.perf_counter()
    model = AutoModelForCausalLM.from_pretrained(name, dtype=torch_dtype)
    model.eval()
    load_ms = (time.perf_counter() - t0) * 1000
    return tok, model, load_ms


@torch.inference_mode()
def decode_once(model, input_ids: torch.Tensor, gen_tokens: int):
    """Run one request and return (timings, cache, token ids, sample text ids).

    TTFT = prefill call until the first token is available.
    TPOT = mean gap between consecutive decode steps.
    """
    t0 = time.perf_counter()
    out = model(input_ids=input_ids, use_cache=True)
    cache = out.past_key_values
    next_id = out.logits[:, -1, :].argmax(dim=-1, keepdim=True)
    t_first = time.perf_counter()

    step_times = [t_first]
    generated = [next_id]
    for _ in range(gen_tokens - 1):
        out = model(input_ids=next_id, past_key_values=cache, use_cache=True)
        cache = out.past_key_values
        next_id = out.logits[:, -1, :].argmax(dim=-1, keepdim=True)
        generated.append(next_id)
        step_times.append(time.perf_counter())

    t_end = step_times[-1]
    ttft_ms = (t_first - t0) * 1000
    decode_ms = (t_end - t_first) * 1000
    tpot_ms = decode_ms / (gen_tokens - 1) if gen_tokens > 1 else float("nan")
    latencies = [ttft_ms] + [
        (step_times[i] - step_times[i - 1]) * 1000 for i in range(1, len(step_times))
    ]
    return {
        "ttft_ms": ttft_ms,
        "tpot_ms": tpot_ms,
        "decode_ms": decode_ms,
        "prefill_ms": ttft_ms,
        "e2e_ms": (t_end - t0) * 1000,
        "latencies": latencies,
        "cache": cache,
        "tokens": torch.cat(generated, dim=1),
    }


def run_sequential(model, tok, prompt_lens, gen_lens, reps, warmup, records, sample_holder):
    for plen in prompt_lens:
        ids = torch.tensor([token_ids_for_length(tok, plen)], dtype=torch.long)
        for glen in gen_lens:
            for rep in range(-warmup, reps):
                with RssSampler() as rss:
                    res = decode_once(model, ids, glen)
                if rep < 0:
                    continue
                rec = RequestRecord(
                    request_id=f"seq-p{plen}-g{glen}-r{rep}",
                    mode="sequential",
                    batch_size=1,
                    prompt_tokens=plen,
                    gen_tokens=glen,
                    ttft_ms=res["ttft_ms"],
                    tpot_ms=res["tpot_ms"],
                    e2e_ms=res["e2e_ms"],
                    prefill_ms=res["prefill_ms"],
                    decode_ms=res["decode_ms"],
                    token_latencies_ms=res["latencies"],
                    kv_cache_bytes=kv_cache_bytes(res["cache"]),
                    peak_rss_mb=rss.peak_bytes / 1024**2,
                    rep=rep,
                )
                records.append(rec)
                print(
                    f"[seq] p={plen} g={glen} rep={rep} "
                    f"ttft={rec.ttft_ms:.1f}ms tpot={rec.tpot_ms:.1f}ms "
                    f"kv={rec.kv_cache_bytes/1024**2:.2f}MiB rss={rec.peak_rss_mb:.0f}MiB"
                )
                if sample_holder.get("text") is None:
                    full = torch.cat([ids, res["tokens"]], dim=1)
                    sample_holder["text"] = tok.decode(full[0], skip_special_tokens=True)
                    sample_holder["prompt"] = tok.decode(ids[0], skip_special_tokens=True)


def run_static_batch(model, tok, prompt_len, gen_len, batch_sizes, reps, warmup, records):
    ids1 = token_ids_for_length(tok, prompt_len)
    for bs in batch_sizes:
        ids = torch.tensor([ids1] * bs, dtype=torch.long)
        for rep in range(-warmup, reps):
            with RssSampler() as rss:
                res = decode_once(model, ids, gen_len)
            if rep < 0:
                continue
            decode_ms = res["decode_ms"]
            tpot = decode_ms / (gen_len - 1) if gen_len > 1 else float("nan")
            e2e = res["e2e_ms"]
            for i in range(bs):
                rec = RequestRecord(
                    request_id=f"batch-b{bs}-p{prompt_len}-g{gen_len}-r{rep}-{i}",
                    mode="static_batch",
                    batch_size=bs,
                    prompt_tokens=prompt_len,
                    gen_tokens=gen_len,
                    ttft_ms=res["ttft_ms"],
                    tpot_ms=tpot,
                    e2e_ms=e2e,
                    prefill_ms=res["prefill_ms"],
                    decode_ms=decode_ms,
                    token_latencies_ms=[],
                    kv_cache_bytes=kv_cache_bytes(res["cache"]) // bs,
                    peak_rss_mb=rss.peak_bytes / 1024**2,
                    rep=rep,
                )
                records.append(rec)
            throughput = bs * gen_len / (e2e / 1000)
            print(
                f"[batch] b={bs} p={prompt_len} g={gen_len} rep={rep} "
                f"ttft={res['ttft_ms']:.1f}ms step={tpot:.1f}ms "
                f"throughput={throughput:.2f} tok/s rss={rss.peak_bytes/1024**2:.0f}MiB"
            )


def main(argv: list[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    args = parse_args(argv)
    if args.threads:
        torch.set_num_threads(args.threads)

    prompt_lens = [int(x) for x in args.prompt_lens.split(",") if x]
    gen_lens = [int(x) for x in args.gen_lens.split(",") if x]
    batch_sizes = [int(x) for x in args.batch_sizes.split(",") if x]

    env = probe()
    env["torch_num_threads"] = torch.get_num_threads()
    tok, model, load_ms = load_model(args.model, args.dtype)
    with RssSampler(interval_s=0.05) as sampler:
        time.sleep(1.0)
    rss_after_load = sampler.peak_bytes / 1024**2

    config = {
        "model": args.model,
        "dtype": args.dtype,
        "threads": torch.get_num_threads(),
        "prompt_lens": prompt_lens,
        "gen_lens": gen_lens,
        "batch_sizes": batch_sizes,
        "reps": args.reps,
        "warmup": args.warmup,
        "decoding": "greedy, EOS ignored, fixed output length",
        "mode": args.mode,
    }
    run_id = new_run_id("naive_" + args.mode)
    out_dir = Path(args.out) if args.out else REPO / "logs" / run_id

    records: list[RequestRecord] = []
    sample_holder: dict[str, str] = {"text": None}

    if args.mode in ("sequential", "both"):
        run_sequential(model, tok, prompt_lens, gen_lens, args.reps, args.warmup, records, sample_holder)
    if args.mode in ("static_batch", "both"):
        run_static_batch(
            model, tok, prompt_lens[len(prompt_lens) // 2], gen_lens[0],
            batch_sizes, args.reps, args.warmup, records,
        )

    result = RunResult(
        run_id=run_id,
        started_at_utc=now_iso(),
        env=env,
        config=config,
        load_ms=load_ms,
        rss_after_load_mb=rss_after_load,
        records=records,
    )
    payload = result.to_dict()
    payload["sample"] = sample_holder
    write_json(out_dir / "records.json", payload)
    write_csv(out_dir / "summary.csv", records)
    print(f"\nwrote {out_dir}")
    print(json.dumps({k: v for k, v in payload.items() if k != "records"}, indent=2)[:1500])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
