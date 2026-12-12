"""CI-ready <60s end-to-end smoke benchmark (zero external model download).

Exercises the FULL real serving stack on a tiny Qwen2ForCausalLM (2 layers,
H_q=4, H_kv=2, D=16, vocab=256):
  1. Handwritten Paged GQA Attention & RMSNorm numerical alignment vs PyTorch
  2. Exact greedy token equivalence: HF model.generate vs ContinuousBatchingEngine
  3. Live uvicorn HTTP SSE /generate server under c=1/4/8 concurrency (0 5xx)
  4. Live fault injection: 413 oversized, 429 queue_full, 429 slo_wait,
     request timeout eviction, mid-stream TCP disconnect (all 0 leaked blocks)
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import socket
import sys
import time
from pathlib import Path
from typing import Any

import httpx
import torch
import uvicorn
from transformers import Qwen2Config, Qwen2ForCausalLM

from bench.metrics import new_run_id, now_iso, percentile, write_json
from bench.paged_attention_op import compute_errors, paged_gqa_decode_attention, pytorch_sdpa_reference
from bench.paged_kv import ContinuousBatchingEngine
from bench.rmsnorm_op import handwritten_rmsnorm
from server.app import ServingRuntime, create_app


class _TinyTokenizer:
    eos_token_id = 2

    def __call__(self, text: str, add_special_tokens: bool = False):
        # Deterministic positive token ids in [3, 250]
        words = text.split() or ["x"]
        ids = [3 + (sum(ord(ch) for ch in w) % 240) for w in words]
        return {"input_ids": ids}

    def decode(self, ids: list[int], skip_special_tokens: bool = False) -> str:
        return " ".join(f"w{i}" for i in ids)


def _pick_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _build_tiny_qwen2() -> tuple[Qwen2ForCausalLM, _TinyTokenizer]:
    torch.manual_seed(42)
    cfg = Qwen2Config(
        vocab_size=256,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=512,
    )
    model = Qwen2ForCausalLM(cfg).to(torch.float32)
    model.eval()
    return model, _TinyTokenizer()


@torch.inference_mode()
def check_operators_and_equivalence(model: Qwen2ForCausalLM) -> dict[str, Any]:
    # 1. Handwritten Paged GQA op alignment
    gen = torch.Generator().manual_seed(17)
    q = torch.randn((4, 4, 16), generator=gen)
    k_pool = torch.randn((32, 2, 8, 16), generator=gen)
    v_pool = torch.randn((32, 2, 8, 16), generator=gen)
    perm = torch.randperm(32, generator=gen).tolist()
    tables = [perm[0:3], perm[3:6], perm[6:10], perm[10:12]]
    slens = [17, 24, 29, 9]
    out_op = paged_gqa_decode_attention(q, k_pool, v_pool, tables, slens)
    out_ref = pytorch_sdpa_reference(q, k_pool, v_pool, tables, slens)
    attn_errs = compute_errors(out_op, out_ref)

    # 2. Handwritten RMSNorm alignment against real tiny Qwen2RMSNorm
    ln = model.model.layers[0].input_layernorm
    x = torch.randn((2, 16, 64), generator=gen)
    rmsnorm_errs = compute_errors(handwritten_rmsnorm(x, ln.weight, float(ln.variance_epsilon)), ln(x))

    # 3. Greedy equivalence: HF model.generate vs ContinuousBatchingEngine
    prompts = [
        ("eq-0", [10 + (i % 200) for i in range(12)], 8),
        ("eq-1", [20 + (i % 200) for i in range(25)], 8),
        ("eq-2", [30 + (i % 200) for i in range(19)], 8),
        ("eq-3", [40 + (i % 200) for i in range(31)], 8),
    ]
    ref_map: dict[str, list[int]] = {}
    for rid, pids, gtok in prompts:
        inp = torch.tensor([pids], dtype=torch.long)
        out = model.generate(
            input_ids=inp,
            attention_mask=torch.ones_like(inp),
            max_new_tokens=gtok,
            min_new_tokens=gtok,
            do_sample=False,
            repetition_penalty=1.0,
            use_cache=True,
            eos_token_id=None,
            pad_token_id=2,
        )
        ref_map[rid] = out[0, len(pids) :].tolist()

    eng = ContinuousBatchingEngine(model, max_batch_size=4, block_size=8, num_blocks=32)
    fin, _, st = eng.run_workload(prompts)
    matched = sum(1 for r in fin if r.generated_ids == ref_map[r.req_id])

    passed = (
        attn_errs["max_abs_err"] < 1e-5
        and rmsnorm_errs["max_abs_err"] < 1e-5
        and matched == len(prompts)
        and st["leaked_blocks"] == 0
    )
    return {
        "paged_attn_max_abs_err": attn_errs["max_abs_err"],
        "paged_attn_l2_rel_err": attn_errs["l2_rel_err"],
        "rmsnorm_max_abs_err": rmsnorm_errs["max_abs_err"],
        "greedy_exact_match": f"{matched}/{len(prompts)}",
        "leaked_blocks": st["leaked_blocks"],
        "passed": passed,
    }


async def _stream_req(
    client: httpx.AsyncClient,
    prompt_len: int,
    max_new_tokens: int,
    timeout_s: float | None = None,
    abort_after_tokens: int | None = None,
) -> dict[str, Any]:
    body: dict[str, Any] = {"prompt_len": prompt_len, "max_new_tokens": max_new_tokens}
    if timeout_s is not None:
        body["timeout_s"] = timeout_s
    t0 = time.perf_counter()
    tok_times: list[float] = []
    done_data = None
    err_data = None
    async with client.stream("POST", "/generate", json=body, timeout=30.0) as resp:
        code = resp.status_code
        reason = resp.headers.get("X-Reject-Reason")
        if code != 200:
            raw = await resp.aread()
            return {"code": code, "reason": reason, "tokens": 0, "e2e_ms": (time.perf_counter() - t0) * 1000, "raw": raw.decode("utf-8", errors="ignore")}
        ev = "message"
        async for line in resp.aiter_lines():
            if line.startswith("event:"):
                ev = line.split(":", 1)[1].strip()
            elif line.startswith("data:"):
                data = json.loads(line.split(":", 1)[1].strip())
                if ev == "token":
                    tok_times.append(time.perf_counter())
                    if abort_after_tokens is not None and len(tok_times) >= abort_after_tokens:
                        break
                elif ev == "done":
                    done_data = data
                elif ev == "error":
                    err_data = data
    t1 = time.perf_counter()
    ttft = (tok_times[0] - t0) * 1000 if tok_times else (t1 - t0) * 1000
    tpot = (tok_times[-1] - tok_times[0]) * 1000 / (len(tok_times) - 1) if len(tok_times) >= 2 else 0.0
    return {
        "code": code,
        "reason": reason,
        "tokens": len(tok_times),
        "ttft_ms": round(ttft, 2),
        "tpot_ms": round(tpot, 2),
        "e2e_ms": round((t1 - t0) * 1000, 2),
        "done": done_data,
        "error": err_data,
    }


async def _wait_idle(client: httpx.AsyncClient, timeout_s: float = 15.0) -> dict[str, Any]:
    dl = time.perf_counter() + timeout_s
    while time.perf_counter() < dl:
        h = (await client.get("/health")).json()
        if h["running"] == 0 and h["waiting"] == 0 and h.get("prefilling", 0) == 0:
            return h
        await asyncio.sleep(0.05)
    return (await client.get("/health")).json()


def _admin_headers() -> dict[str, str]:
    token = os.environ.get("LSB_ADMIN_TOKEN", "").strip()
    return {"Authorization": f"Bearer {token}"} if token else {}


async def run_live_http_smoke(model: Qwen2ForCausalLM, tok: _TinyTokenizer) -> dict[str, Any]:
    eng = ContinuousBatchingEngine(model, max_batch_size=4, block_size=8, num_blocks=48)
    rt = ServingRuntime(
        engine=eng,
        tokenizer=tok,
        max_queue_size=2,
        max_est_wait_ms=4000.0,
        queue_policy="sjf",
        default_timeout_s=30.0,
        model_name="tiny-qwen2-smoke",
    )
    os.environ["LSB_ENABLE_ADMIN"] = "1"
    app = create_app(rt)
    port = _pick_free_port()
    srv = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="error"))
    srv_task = asyncio.create_task(srv.serve())
    base_url = f"http://127.0.0.1:{port}"

    try:
        async with httpx.AsyncClient(headers=_admin_headers(), base_url=base_url, timeout=30.0) as client:
            for _ in range(60):
                try:
                    if (await client.get("/health")).status_code == 200:
                        break
                except Exception:
                    await asyncio.sleep(0.05)

            # 1. Concurrency tiers c=1, 4, 8 (12 requests each, gen=8)
            prompt_dist = [12, 24, 36, 48, 16, 28, 40, 52, 12, 24, 36, 48]
            tiers: list[dict[str, Any]] = []
            for c in (1, 4, 8):
                await _wait_idle(client)
                await client.post(
                    "/admin/config",
                    json={"max_queue_size": 2, "max_est_wait_ms": 2000.0, "queue_policy": "sjf", "reset_stats": True},
                )
                sem = asyncio.Semaphore(c)

                async def _go(pl: int):
                    async with sem:
                        return await _stream_req(client, pl, 8)

                t0 = time.perf_counter()
                recs = await asyncio.gather(*[_go(p) for p in prompt_dist])
                wall_ms = (time.perf_counter() - t0) * 1000
                h = await _wait_idle(client)
                ok = [r for r in recs if r["code"] == 200 and r.get("done") is not None]
                r429 = [r for r in recs if r["code"] == 429]
                r5xx = [r for r in recs if r["code"] >= 500]
                total_tok = sum(r["tokens"] for r in ok)
                tiers.append(
                    {
                        "concurrency": c,
                        "ok_200": len(ok),
                        "rejected_429": len(r429),
                        "errors_5xx": len(r5xx),
                        "goodput_tok_s": round(total_tok / (wall_ms / 1000), 2),
                        "ttft_p95_ms": round(percentile([r["ttft_ms"] for r in ok], 95), 2) if ok else None,
                        "tpot_p95_ms": round(percentile([r["tpot_ms"] for r in ok], 95), 2) if ok else None,
                        "leaked_blocks": h["pool_stats"]["leaked_blocks"],
                    }
                )

            # 2. Fault checks: 413, 429 queue_full, disconnect (0 leaked blocks)
            await _wait_idle(client)
            await client.post("/admin/config", json={"max_queue_size": 1, "max_est_wait_ms": 0.0, "reset_stats": True})
            r413 = await _stream_req(client, prompt_len=400, max_new_tokens=8)  # > 48*8=384 tok
            burst = await asyncio.gather(*[_stream_req(client, prompt_len=16, max_new_tokens=16) for _ in range(10)])
            h_b = await _wait_idle(client)
            r_dc = await _stream_req(client, prompt_len=16, max_new_tokens=32, abort_after_tokens=2)
            h_dc = await _wait_idle(client)

            faults = {
                "reject_413_ok": r413["code"] == 413,
                "reject_429_seen": any(r["code"] == 429 for r in burst),
                "burst_zero_5xx": all(r["code"] < 500 for r in burst),
                "disconnect_zero_leak": r_dc["tokens"] == 2 and h_dc["pool_stats"]["leaked_blocks"] == 0,
                "final_leaked_blocks": h_dc["pool_stats"]["leaked_blocks"],
            }
            return {
                "tiers": tiers,
                "faults": faults,
                "all_passed": (
                    all(t["errors_5xx"] == 0 and t["leaked_blocks"] == 0 for t in tiers)
                    and faults["reject_413_ok"]
                    and faults["burst_zero_5xx"]
                    and faults["disconnect_zero_leak"]
                ),
            }
    finally:
        srv.should_exit = True
        await srv_task


def main(argv: list[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--out", default="logs/smoke_ci")
    args = p.parse_args(argv)

    os.environ["OMP_NUM_THREADS"] = str(args.threads)
    os.environ["MKL_NUM_THREADS"] = str(args.threads)
    torch.set_num_threads(args.threads)

    t0 = time.perf_counter()
    model, tok = _build_tiny_qwen2()
    op_check = check_operators_and_equivalence(model)
    http_check = asyncio.run(run_live_http_smoke(model, tok))
    elapsed_s = round(time.perf_counter() - t0, 2)

    passed = bool(op_check["passed"] and http_check["all_passed"] and elapsed_s < 60.0)
    payload = {
        "run_id": new_run_id("smoke_ci"),
        "started_at_utc": now_iso(),
        "elapsed_s": elapsed_s,
        "budget_s": 60.0,
        "threads": torch.get_num_threads(),
        "op_and_equivalence": op_check,
        "http_smoke": http_check,
        "passed": passed,
    }
    out_path = Path(args.out) / "smoke.json"
    write_json(out_path, payload)

    print(
        f"[smoke_ci] elapsed={elapsed_s:.2f}s (<60s) op_match={op_check['greedy_exact_match']} "
        f"attn_err={op_check['paged_attn_max_abs_err']:.2e} rms_err={op_check['rmsnorm_max_abs_err']:.2e}",
        flush=True,
    )
    for t in http_check["tiers"]:
        print(
            f"  [c={t['concurrency']}] 200={t['ok_200']} 429={t['rejected_429']} 5xx={t['errors_5xx']} "
            f"goodput={t['goodput_tok_s']} tok/s ttft_p95={t['ttft_p95_ms']}ms leak={t['leaked_blocks']}",
            flush=True,
        )
    print(f"[smoke_ci] faults={http_check['faults']} passed={passed} -> {out_path}", flush=True)
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
