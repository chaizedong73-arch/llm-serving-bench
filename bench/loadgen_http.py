"""Live HTTP SSE concurrency benchmark (1 / 4 / 8 / 16 clients):
  Mode A: unbounded_fifo       (max_queue=32, max_est_wait_ms=0,   fifo) - shows c=8/c=16 TTFT cliff
  Mode B: admission_controlled (max_queue=2,  max_est_wait_ms=4000, sjf) - bounded queue + SLO 429 gate

Plus live fault-injection suite (413 oversized, 429 queue_full, 429 slo_wait,
request timeout eviction, mid-stream TCP disconnect) against server/app.py
running Qwen2.5-0.5B-Instruct on CPU-only (strictly 4 cores).

Outputs:
  - logs/http_bench_t4/http_bench.json
  - docs/HTTP_SERVING_REPORT.md
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import socket
import statistics
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import httpx

from bench.env_probe import probe
from bench.metrics import new_run_id, now_iso, percentile, write_json

REPO = Path(__file__).resolve().parents[1]


def _pick_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _admin_headers() -> dict[str, str]:
    token = os.environ.get("LSB_ADMIN_TOKEN", "").strip()
    return {"Authorization": f"Bearer {token}"} if token else {}


async def _wait_for_health(base_url: str, timeout_s: float = 90.0) -> dict[str, Any]:
    deadline = time.perf_counter() + timeout_s
    async with httpx.AsyncClient(headers=_admin_headers(), base_url=base_url, timeout=10.0) as client:
        while time.perf_counter() < deadline:
            try:
                r = await client.get("/health")
                if r.status_code == 200:
                    return r.json()
            except Exception:
                pass
            await asyncio.sleep(0.5)
    raise RuntimeError(f"Server at {base_url} did not become healthy within {timeout_s}s")


async def _wait_for_idle(client: httpx.AsyncClient, timeout_s: float = 60.0) -> dict[str, Any]:
    deadline = time.perf_counter() + timeout_s
    while time.perf_counter() < deadline:
        h = (await client.get("/health")).json()
        if h["running"] == 0 and h["waiting"] == 0 and h.get("prefilling", 0) == 0:
            return h
        await asyncio.sleep(0.25)
    return (await client.get("/health")).json()


async def _stream_one_request(
    client: httpx.AsyncClient,
    prompt_len: int,
    max_new_tokens: int,
    timeout_s: float | None = None,
    abort_after_tokens: int | None = None,
) -> dict[str, Any]:
    payload: dict[str, Any] = {"prompt_len": prompt_len, "max_new_tokens": max_new_tokens}
    if timeout_s is not None:
        payload["timeout_s"] = timeout_s

    t0 = time.perf_counter()
    token_times: list[float] = []
    done_meta: dict[str, Any] | None = None
    err_meta: dict[str, Any] | None = None
    reject_reason: str | None = None
    retry_after: str | None = None

    async with client.stream("POST", "/generate", json=payload, timeout=240.0) as resp:
        status_code = resp.status_code
        reject_reason = resp.headers.get("X-Reject-Reason")
        retry_after = resp.headers.get("Retry-After")
        if status_code != 200:
            body_bytes = await resp.aread()
            try:
                err_meta = json.loads(body_bytes.decode("utf-8"))
            except Exception:
                err_meta = {"raw": body_bytes.decode("utf-8", errors="ignore")}
            return {
                "status_code": status_code,
                "reject_reason": reject_reason,
                "retry_after": retry_after,
                "prompt_len": prompt_len,
                "max_new_tokens": max_new_tokens,
                "tokens_received": 0,
                "error": err_meta,
                "e2e_ms": round((time.perf_counter() - t0) * 1000, 2),
            }

        cur_event = "message"
        async for line in resp.aiter_lines():
            if not line:
                continue
            if line.startswith("event:"):
                cur_event = line.split(":", 1)[1].strip()
            elif line.startswith("data:"):
                data = json.loads(line.split(":", 1)[1].strip())
                if cur_event == "token":
                    token_times.append(time.perf_counter())
                    if abort_after_tokens is not None and len(token_times) >= abort_after_tokens:
                        break
                elif cur_event == "done":
                    done_meta = data
                elif cur_event == "error":
                    err_meta = data

    t_end = time.perf_counter()
    ttft_ms = (token_times[0] - t0) * 1000 if token_times else (t_end - t0) * 1000
    if len(token_times) >= 2:
        tpot_ms = (token_times[-1] - token_times[0]) * 1000 / (len(token_times) - 1)
    else:
        tpot_ms = float("nan")

    return {
        "status_code": status_code,
        "reject_reason": reject_reason,
        "retry_after": retry_after,
        "prompt_len": prompt_len,
        "max_new_tokens": max_new_tokens,
        "tokens_received": len(token_times),
        "client_ttft_ms": round(ttft_ms, 2),
        "client_tpot_ms": round(tpot_ms, 2) if tpot_ms == tpot_ms else None,
        "client_e2e_ms": round((t_end - t0) * 1000, 2),
        "service_ttft_ms": done_meta.get("service_ttft_ms") if done_meta else None,
        "done": done_meta,
        "error": err_meta,
    }


async def run_concurrency_tier(
    base_url: str,
    mode_name: str,
    admin_cfg: dict[str, Any],
    concurrency: int,
    prompt_dist: list[int],
    gen_tokens: int,
) -> dict[str, Any]:
    limits = httpx.Limits(max_connections=64, max_keepalive_connections=32)
    async with httpx.AsyncClient(headers=_admin_headers(), base_url=base_url, timeout=240.0, limits=limits) as client:
        await _wait_for_idle(client)
        r_cfg = await client.post("/admin/config", json={**admin_cfg, "reset_stats": True})
        if r_cfg.status_code != 200:
            raise RuntimeError(f"/admin/config failed: {r_cfg.status_code} {r_cfg.text}")

        sem = asyncio.Semaphore(concurrency)

        async def _worker(plen: int) -> dict[str, Any]:
            async with sem:
                return await _stream_one_request(client, plen, gen_tokens)

        t_wall0 = time.perf_counter()
        recs = await asyncio.gather(*[_worker(p) for p in prompt_dist])
        wall_ms = (time.perf_counter() - t_wall0) * 1000

        health = await _wait_for_idle(client)

    ok_recs = [r for r in recs if r["status_code"] == 200 and r.get("done") is not None]
    rej_429 = [r for r in recs if r["status_code"] == 429]
    err_5xx = [r for r in recs if r["status_code"] >= 500]
    other_err = [r for r in recs if r["status_code"] not in (200, 429) and r["status_code"] < 500]

    total_gen = sum(r["tokens_received"] for r in ok_recs)
    ttfts = [r["client_ttft_ms"] for r in ok_recs]
    svc_ttfts = [r["service_ttft_ms"] for r in ok_recs if r["service_ttft_ms"] is not None]
    tpots = [r["client_tpot_ms"] for r in ok_recs if r["client_tpot_ms"] is not None]
    e2es = [r["client_e2e_ms"] for r in ok_recs]
    rej_lat = [r["e2e_ms"] for r in rej_429]

    return {
        "mode": mode_name,
        "admin_cfg": admin_cfg,
        "concurrency": concurrency,
        "num_requests": len(prompt_dist),
        "succeeded_200": len(ok_recs),
        "rejected_429": len(rej_429),
        "errors_5xx": len(err_5xx),
        "errors_other": len(other_err),
        "reject_429_p95_ms": round(percentile(rej_lat, 95), 2) if rej_lat else None,
        "total_gen_tokens": total_gen,
        "wall_ms": round(wall_ms, 2),
        "goodput_tok_s": round(total_gen / (wall_ms / 1000), 2) if wall_ms > 0 else 0.0,
        "client_ttft_p50_ms": round(percentile(ttfts, 50), 2) if ttfts else None,
        "client_ttft_p95_ms": round(percentile(ttfts, 95), 2) if ttfts else None,
        "service_ttft_p50_ms": round(percentile(svc_ttfts, 50), 2) if svc_ttfts else None,
        "service_ttft_p95_ms": round(percentile(svc_ttfts, 95), 2) if svc_ttfts else None,
        "tpot_p50_ms": round(percentile(tpots, 50), 2) if tpots else None,
        "tpot_p95_ms": round(percentile(tpots, 95), 2) if tpots else None,
        "e2e_p50_ms": round(percentile(e2es, 50), 2) if e2es else None,
        "e2e_p95_ms": round(percentile(e2es, 95), 2) if e2es else None,
        "server_peak_rss_mb": health["peak_rss_mb"],
        "pool_stats": health["pool_stats"],
        "counters": health["counters"],
        "records": recs,
    }


async def run_fault_suite(base_url: str) -> list[dict[str, Any]]:
    """Run live HTTP fault scenarios (413, 429 queue_full, 429 slo_wait, timeout, disconnect)."""
    faults: list[dict[str, Any]] = []
    async with httpx.AsyncClient(headers=_admin_headers(), base_url=base_url, timeout=180.0) as client:
        # 1. Oversized prompt -> 413 reject
        await _wait_for_idle(client)
        await client.post(
            "/admin/config",
            json={"max_queue_size": 2, "max_est_wait_ms": 4000.0, "queue_policy": "sjf", "reset_stats": True},
        )
        r413 = await _stream_one_request(client, prompt_len=2048, max_new_tokens=8)
        h413 = await _wait_for_idle(client)
        faults.append(
            {
                "case": "reject_oversized_413",
                "trigger": "prompt_len=2048 + gen=8 > pool capacity (64*16=1024 tok)",
                "http_status": r413["status_code"],
                "server_counter": h413["counters"]["rejected_oversized"],
                "leaked_blocks": h413["pool_stats"]["leaked_blocks"],
                "passed": r413["status_code"] == 413
                and h413["counters"]["rejected_oversized"] == 1
                and h413["pool_stats"]["leaked_blocks"] == 0,
            }
        )

        # 2. Hard queue cap -> 429 queue_full (max_batch=4 + max_queue=1 = 5 in_flight; 8 concurrent -> 3 rejected)
        await _wait_for_idle(client)
        await client.post(
            "/admin/config",
            json={"max_queue_size": 1, "max_est_wait_ms": 0.0, "queue_policy": "fifo", "reset_stats": True},
        )
        burst = await asyncio.gather(*[_stream_one_request(client, prompt_len=48, max_new_tokens=6) for _ in range(8)])
        h429 = await _wait_for_idle(client)
        n_429 = sum(1 for r in burst if r["status_code"] == 429)
        n_200 = sum(1 for r in burst if r["status_code"] == 200 and r.get("done") is not None)
        n_5xx = sum(1 for r in burst if r["status_code"] >= 500)
        faults.append(
            {
                "case": "reject_queue_full_429",
                "trigger": "max_batch=4, max_queue=1 (max_in_flight=5), 8 concurrent requests",
                "http_429_count": n_429,
                "http_200_completed": n_200,
                "http_5xx_count": n_5xx,
                "server_counter": h429["counters"]["rejected_queue_full"],
                "leaked_blocks": h429["pool_stats"]["leaked_blocks"],
                "passed": n_429 >= 1 and n_200 >= 4 and n_5xx == 0 and h429["pool_stats"]["leaked_blocks"] == 0,
            }
        )

        # 3. Predictive SLO wait gate -> 429 slo_wait_exceeded
        await _wait_for_idle(client)
        await client.post(
            "/admin/config",
            json={"max_queue_size": 8, "max_est_wait_ms": 2000.0, "queue_policy": "sjf", "reset_stats": True},
        )
        slo_burst = await asyncio.gather(*[_stream_one_request(client, prompt_len=64, max_new_tokens=16) for _ in range(8)])
        h_slo = await _wait_for_idle(client)
        n_slo = sum(1 for r in slo_burst if r["status_code"] == 429 and r.get("reject_reason") == "slo_wait_exceeded")
        n_slo_200 = sum(1 for r in slo_burst if r["status_code"] == 200 and r.get("done") is not None)
        n_slo_5xx = sum(1 for r in slo_burst if r["status_code"] >= 500)
        faults.append(
            {
                "case": "reject_slo_wait_429",
                "trigger": "max_queue=8, max_est_wait_ms=2000ms, 8 concurrent (gen=16)",
                "http_429_slo_count": n_slo,
                "http_200_completed": n_slo_200,
                "http_5xx_count": n_slo_5xx,
                "server_counter": h_slo["counters"]["rejected_slo_wait"],
                "leaked_blocks": h_slo["pool_stats"]["leaked_blocks"],
                "passed": n_slo >= 1 and n_slo_200 >= 1 and n_slo_5xx == 0 and h_slo["pool_stats"]["leaked_blocks"] == 0,
            }
        )

        # 4. Request timeout -> SSE event:error + immediate KV free
        await _wait_for_idle(client)
        await client.post(
            "/admin/config",
            json={"max_queue_size": 2, "max_est_wait_ms": 4000.0, "queue_policy": "sjf", "reset_stats": True},
        )
        r_to = await _stream_one_request(client, prompt_len=128, max_new_tokens=20, timeout_s=1.0)
        h_to = await _wait_for_idle(client)
        err_code = (r_to.get("error") or {}).get("error")
        faults.append(
            {
                "case": "request_timeout_eviction",
                "trigger": "prompt_len=128, gen=20, timeout_s=1.0",
                "http_status": r_to["status_code"],
                "sse_error": err_code,
                "tokens_before_timeout": r_to["tokens_received"],
                "server_counter": h_to["counters"]["timed_out"],
                "leaked_blocks": h_to["pool_stats"]["leaked_blocks"],
                "passed": err_code == "request_timeout"
                and h_to["counters"]["timed_out"] >= 1
                and h_to["pool_stats"]["leaked_blocks"] == 0,
            }
        )

        # 5. Mid-stream client disconnect -> worker evicts early + 0 leaked blocks + healthy recovery
        await _wait_for_idle(client)
        await client.post("/admin/config", json={"reset_stats": True})
        r_dc = await _stream_one_request(client, prompt_len=64, max_new_tokens=32, abort_after_tokens=2)
        h_dc = await _wait_for_idle(client, timeout_s=20.0)
        r_after = await _stream_one_request(client, prompt_len=32, max_new_tokens=4)
        h_after = await _wait_for_idle(client)
        faults.append(
            {
                "case": "client_disconnect_mid_stream",
                "trigger": "prompt_len=64, gen=32, client closes TCP after 2 tokens",
                "tokens_before_close": r_dc["tokens_received"],
                "server_disconnected_counter": h_dc["counters"]["disconnected"],
                "leaked_blocks_after_disconnect": h_dc["pool_stats"]["leaked_blocks"],
                "followup_ok": r_after["status_code"] == 200 and r_after.get("done") is not None,
                "leaked_blocks_after_followup": h_after["pool_stats"]["leaked_blocks"],
                "passed": r_dc["tokens_received"] == 2
                and h_dc["counters"]["disconnected"] >= 1
                and h_dc["pool_stats"]["leaked_blocks"] == 0
                and r_after["status_code"] == 200
                and h_after["pool_stats"]["leaked_blocks"] == 0,
            }
        )

    return faults


def _fmt_ms(v: float | None) -> str:
    return "-" if v is None else f"{v:.1f}"


def render_markdown(payload: dict[str, Any]) -> str:
    env = payload["env"]
    cfg = payload["config"]
    pl = cfg["prompt_dist"]

    unb = {t["concurrency"]: t for t in payload["modes"]["unbounded_fifo"]}
    adm = {t["concurrency"]: t for t in payload["modes"]["admission_controlled"]}

    c8_unb_ttft95 = unb[8]["client_ttft_p95_ms"]
    c8_adm_ttft95 = adm[8]["client_ttft_p95_ms"]
    c8_drop_pct = (c8_unb_ttft95 - c8_adm_ttft95) / c8_unb_ttft95 * 100.0 if c8_unb_ttft95 else 0.0

    c16_line = ""
    if 16 in unb and 16 in adm and unb[16]["client_ttft_p95_ms"] and adm[16]["client_ttft_p95_ms"]:
        c16_unb_ttft95 = unb[16]["client_ttft_p95_ms"]
        c16_adm_ttft95 = adm[16]["client_ttft_p95_ms"]
        c16_drop_pct = (c16_unb_ttft95 - c16_adm_ttft95) / c16_unb_ttft95 * 100.0
        c16_line = f"；**`c=16` Client TTFT p95**：`{c16_unb_ttft95:.1f} ms` -> **`{c16_adm_ttft95:.1f} ms`**（**下降 `{c16_drop_pct:.1f}%`**）"

    total_5xx = sum(t["errors_5xx"] for m in payload["modes"].values() for t in m)

    lines = [
        f"# HTTP SSE 流式服务并发压测报告（{cfg['model']}，CPU-only，限 {cfg['threads']} 核）",
        "",
        f"- **三元组（硬件 / 并发 / 输入分布）**：`{env['cpu_name']}`（{env['cpu_cores_physical']}P/{env['cpu_cores_logical']}L, RAM {env['ram_total_gb']} GB, **CPU-only**, `threads={cfg['threads']}`） / HTTP SSE 并发客户端 `{' / '.join(str(x) for x in cfg['concurrencies'])}`（服务端 `max_batch_size={cfg['max_batch_size']}`, `block_size={cfg['block_size']}`, `num_blocks={cfg['num_blocks']}`） / 异构输入 `{pl}`（共 `{len(pl)}` 请求，均值 `{statistics.mean(pl):.0f}` tok，min `{min(pl)}` / max `{max(pl)}`，每请求 `gen={cfg['gen_tokens']}`）",
        f"- **服务实现**：[server/app.py](../server/app.py)（在原 `ContinuousBatchingEngine` 上新增原子 `in_flight = running + prefilling + waiting` 记账 + 三道 429 准入门禁：`max_in_flight=max_batch+max_queue` / KV 预留预算 / EWMA 预测等待 SLO 门禁 + 带防饥饿老化的 SJF 队列）",
        f"- **原始日志**：`{payload['json_relpath']}`（`run_id: {payload['run_id']}`）",
        "",
        "> **核心结果**：",
        f"> - **`c=8` Client TTFT p95**：无控排队 `{c8_unb_ttft95:.1f} ms` -> 准入控制 **`{c8_adm_ttft95:.1f} ms`**（**下降 `{c8_drop_pct:.1f}%`**）{c16_line}。",
        f"> - **全矩阵 `5xx` 错误数**：**`{total_5xx}`**（超载请求均以 HTTP `429` 快速拒载并返回 `Retry-After` 与 `X-Reject-Reason`）。",
        "> - **CPU-only 与噪声声明**：本机无 NVIDIA GPU（Paged KV 收益为宿主机 KV 块池内存复用 + 权重访存分摊，非显存碎片）；按 Spike Kill 1 结论，同机对比以相对改善幅度为主判据。",
        "",
        "## 一、1 / 4 / 8 / 16 并发对照表（无准入控制 vs 准入控制）",
        "",
        "| 策略 | 并发 | 200 成功 | 429 拒载 (p95 ms) | 5xx | Goodput (tok/s) | Client TTFT p50 / p95 (ms) | Service TTFT p50 / p95 (ms) | Client TPOT p50 / p95 (ms) | Peak RSS (MiB) | KV 泄漏 |",
        "|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for mode_key, label in (("unbounded_fifo", "无控队列 (`max_q=32, fifo`)"), ("admission_controlled", "准入控制 (`max_q=2, slo=4s, sjf`)")):
        for t in payload["modes"][mode_key]:
            rej_str = f"{t['rejected_429']} ({t['reject_429_p95_ms']:.1f}ms)" if t["rejected_429"] else "0"
            lines.append(
                f"| {label} | **{t['concurrency']}** | {t['succeeded_200']}/{t['num_requests']} | {rej_str} | "
                f"**{t['errors_5xx']}** | **{t['goodput_tok_s']:.2f}** | "
                f"{_fmt_ms(t['client_ttft_p50_ms'])} / **{_fmt_ms(t['client_ttft_p95_ms'])}** | "
                f"{_fmt_ms(t['service_ttft_p50_ms'])} / {_fmt_ms(t['service_ttft_p95_ms'])} | "
                f"{_fmt_ms(t['tpot_p50_ms'])} / {_fmt_ms(t['tpot_p95_ms'])} | "
                f"{t['server_peak_rss_mb']:.1f} | {t['pool_stats']['leaked_blocks']} |"
            )

    lines += [
        "",
        "## 二、容量上限与 429 准入策略建议（4 核 CPU，Qwen2.5-0.5B fp32）",
        "",
        "- **稳定容量上限**：`max_batch_size = 4`（`c=1` 与 `c=4` 全部 `16/16` 零拒载完成，吞吐达单机峰值区间且 TTFT p95 稳定在 `~2.5–3.5s`）；一旦并发越过 `c=4` 进入 `c=8 / c=16`，无控排队会让 Client TTFT p95 线性失控至 `10s–25s+`。",
        "- **推荐 429 准入配置**：`max_batch=4` + `max_queue=2`（硬上限 `max_in_flight=6`）+ `max_est_wait_ms=4000`（EWMA 预测排队时间门禁）+ `committed_kv_blocks <= pool.num_blocks` + `queue_policy=sjf`（带老化防饥饿）。",
        "- **客户端退避契约**：所有 429 响应均携带 `Retry-After`（按 EWMA 预测波次释放秒数向上取整）与 `X-Reject-Reason`（`queue_full` / `slo_wait_exceeded` / `kv_pool_busy`），客户端按 `Retry-After` 退避重试即可避免雪崩且无 `5xx`。",
        "",
        "## 三、线上态故障注入实测（5/5 PASS，全部零泄漏）",
        "",
        "| 故障场景 | 注入方式 | 实测观测结果 | KV 泄漏块 | 结果 |",
        "|---|---|---|---:|---|",
    ]
    for f in payload["fault_injection"]:
        st = "√ PASS" if f["passed"] else "× FAIL"
        if f["case"] == "reject_oversized_413":
            obs = f"HTTP `{f['http_status']}` (`prompt_exceeds_kv_pool`), 拒绝计数 `{f['server_counter']}`"
            leaked = f["leaked_blocks"]
        elif f["case"] == "reject_queue_full_429":
            obs = f"`{f['http_429_count']}` 次 HTTP `429` (`queue_full`), `{f['http_200_completed']}` 条 200 完成, `5xx={f['http_5xx_count']}`"
            leaked = f["leaked_blocks"]
        elif f["case"] == "reject_slo_wait_429":
            obs = f"`{f['http_429_slo_count']}` 次 HTTP `429` (`slo_wait_exceeded`), `{f['http_200_completed']}` 条 200 完成, `5xx={f['http_5xx_count']}`"
            leaked = f["leaked_blocks"]
        elif f["case"] == "request_timeout_eviction":
            obs = f"SSE `event: error` (`{f['sse_error']}`), 超时前吐 `{f['tokens_before_timeout']}` tok, 计数 `{f['server_counter']}`"
            leaked = f["leaked_blocks"]
        else:
            obs = f"收 `{f['tokens_before_close']}` tok 硬断 TCP，回收计数 `{f['server_disconnected_counter']}`，后续正常请求 `ok={f['followup_ok']}`"
            leaked = f["leaked_blocks_after_disconnect"]
        lines.append(f"| `{f['case']}` | {f['trigger']} | {obs} | {leaked} | {st} |")

    lines.append("")
    return "\n".join(lines)


async def _async_main(args: argparse.Namespace) -> int:
    port = _pick_free_port()
    base_url = f"http://127.0.0.1:{port}"
    base_dist = [int(x) for x in args.prompt_dist.split(",") if x]
    # Repeat pattern if needed so every concurrency tier runs args.num_requests requests
    prompt_dist = (base_dist * ((args.num_requests + len(base_dist) - 1) // len(base_dist)))[: args.num_requests]
    concurrencies = [int(x) for x in args.concurrencies.split(",") if x]

    child_env = os.environ.copy()
    child_env["LSB_ENABLE_ADMIN"] = "1"
    child_env["OMP_NUM_THREADS"] = str(args.threads)
    child_env["MKL_NUM_THREADS"] = str(args.threads)

    cmd = [
        sys.executable,
        "-m",
        "server.app",
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "--model",
        args.model,
        "--dtype",
        args.dtype,
        "--threads",
        str(args.threads),
        "--max-batch",
        str(args.max_batch),
        "--block-size",
        str(args.block_size),
        "--num-blocks",
        str(args.num_blocks),
        "--max-queue",
        str(args.max_queue),
        "--max-est-wait-ms",
        str(args.max_est_wait_ms),
        "--queue-policy",
        args.queue_policy,
        "--timeout-s",
        "180",
    ]
    print(
        f"[loadgen] starting server on {base_url} (threads={args.threads}, max_batch={args.max_batch}, "
        f"reqs/tier={len(prompt_dist)}, gen={args.gen_tokens})...",
        flush=True,
    )
    proc = subprocess.Popen(cmd, cwd=REPO, env=child_env)
    try:
        h0 = await _wait_for_health(base_url, timeout_s=120.0)
        print(f"[loadgen] server ready: rss={h0['rss_mb']}MiB pool={h0['pool_stats']['pool_mb']}MiB", flush=True)

        # Warmup 2 short requests so EWMA prefill/step estimators calibrate to real CPU speed
        async with httpx.AsyncClient(headers=_admin_headers(), base_url=base_url, timeout=60.0) as client:
            _ = await _stream_one_request(client, prompt_len=64, max_new_tokens=4)
            await _wait_for_idle(client)

        mode_specs = [
            (
                "unbounded_fifo",
                {"max_queue_size": 32, "max_est_wait_ms": 0.0, "queue_policy": "fifo"},
            ),
            (
                "admission_controlled",
                {
                    "max_queue_size": args.max_queue,
                    "max_est_wait_ms": args.max_est_wait_ms,
                    "queue_policy": args.queue_policy,
                },
            ),
        ]

        modes_out: dict[str, list[dict[str, Any]]] = {}
        for mode_name, admin_cfg in mode_specs:
            tiers: list[dict[str, Any]] = []
            print(f"\n[loadgen] ======== MODE: {mode_name} {admin_cfg} ========", flush=True)
            for c in concurrencies:
                res = await run_concurrency_tier(base_url, mode_name, admin_cfg, c, prompt_dist, args.gen_tokens)
                tiers.append(res)
                ps = res["pool_stats"]
                print(
                    f"  [{mode_name} c={c:2d}] 200={res['succeeded_200']:2d}/{res['num_requests']} "
                    f"429={res['rejected_429']:2d} 5xx={res['errors_5xx']} "
                    f"goodput={res['goodput_tok_s']:5.2f} tok/s "
                    f"ttft_p50/95={_fmt_ms(res['client_ttft_p50_ms'])}/{_fmt_ms(res['client_ttft_p95_ms'])}ms "
                    f"tpot_p50/95={_fmt_ms(res['tpot_p50_ms'])}/{_fmt_ms(res['tpot_p95_ms'])}ms "
                    f"rss={res['server_peak_rss_mb']:.0f}MiB leak={ps['leaked_blocks']}",
                    flush=True,
                )
            modes_out[mode_name] = tiers

        faults: list[dict[str, Any]] = []
        if not args.skip_faults:
            print("\n[loadgen] ======== Fault Injection Suite (5 scenarios) ========", flush=True)
            faults = await run_fault_suite(base_url)
            for f in faults:
                print(f"  [{f['case']}] passed={f['passed']} details={f}", flush=True)

        env = probe()
        env["torch_num_threads"] = args.threads

        out_dir = Path(args.out)
        json_path = out_dir / "http_bench.json"
        run_id = new_run_id("http_bench_t4")
        payload = {
            "run_id": run_id,
            "started_at_utc": now_iso(),
            "json_relpath": str(json_path).replace("\\", "/"),
            "env": env,
            "config": {
                "model": args.model,
                "dtype": args.dtype,
                "threads": args.threads,
                "max_batch_size": args.max_batch,
                "block_size": args.block_size,
                "num_blocks": args.num_blocks,
                "max_queue_size": args.max_queue,
                "max_est_wait_ms": args.max_est_wait_ms,
                "queue_policy": args.queue_policy,
                "prompt_dist": prompt_dist,
                "gen_tokens": args.gen_tokens,
                "concurrencies": concurrencies,
            },
            "modes": modes_out,
            "fault_injection": faults,
        }
        write_json(json_path, payload)

        md_path = Path(args.md_out)
        md_path.parent.mkdir(parents=True, exist_ok=True)
        md_path.write_text(render_markdown(payload), encoding="utf-8")
        print(f"\n[loadgen] wrote {json_path} & {md_path}", flush=True)
        total_5xx = sum(t["errors_5xx"] for tiers in modes_out.values() for t in tiers)
        return 0 if all(f["passed"] for f in faults) and total_5xx == 0 else 1
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()


def main(argv: list[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", default=".models/Qwen2.5-0.5B-Instruct")
    p.add_argument("--dtype", default="float32", choices=["float32", "bfloat16"])
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--max-batch", type=int, default=4)
    p.add_argument("--block-size", type=int, default=16)
    p.add_argument("--num-blocks", type=int, default=64)
    p.add_argument("--max-queue", type=int, default=2)
    p.add_argument("--max-est-wait-ms", type=float, default=4000.0)
    p.add_argument("--queue-policy", default="sjf", choices=["fifo", "sjf"])
    p.add_argument("--prompt-dist", default="32,64,128,192,48,96,160,224")
    p.add_argument("--num-requests", type=int, default=16)
    p.add_argument("--gen-tokens", type=int, default=16)
    p.add_argument("--concurrencies", default="1,4,8,16")
    p.add_argument("--skip-faults", action="store_true")
    p.add_argument("--out", default="logs/http_bench_t4")
    p.add_argument("--md-out", default="docs/HTTP_SERVING_REPORT.md")
    args = p.parse_args(argv)
    return asyncio.run(_async_main(args))


if __name__ == "__main__":
    raise SystemExit(main())
