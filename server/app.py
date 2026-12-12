"""Minimal FastAPI HTTP SSE streaming server over existing ContinuousBatchingEngine.

Does NOT rewrite the scheduler: reuses bench.paged_kv.ContinuousBatchingEngine's
PagedKVPool, _prefill_one(), and _decode_step() directly inside a single background
inference loop, while FastAPI handles concurrent HTTP streaming clients.

Admission control & fault-handling built in (zero 5xx under overload):
  - 413 Payload Too Large: prompt + max_new_tokens exceeds total KV pool capacity
  - 429 Too Many Requests (queue_full): atomic in_flight = running + prefilling + waiting
    reaches max_batch_size + max_queue_size
  - 429 Too Many Requests (kv_pool_busy): committed KV blocks would exceed pool capacity
  - 429 Too Many Requests (slo_wait_exceeded): EWMA-predicted queue wait > max_est_wait_ms
  - Request timeout: evicts from waiting or running and frees KV blocks immediately
  - Client disconnect: detects disconnect / generator cancel, evicts & frees KV blocks
"""
from __future__ import annotations

import argparse
import asyncio
import json
import hmac
import math
import os
import threading
import time
import uuid
from collections import deque
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from typing import Any, AsyncIterator, Literal

import psutil
import torch
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field
from transformers import AutoModelForCausalLM, AutoTokenizer

from bench.paged_kv import ContinuousBatchingEngine, ScheduledRequest
from bench.prompts import token_ids_for_length


class GenerateRequest(BaseModel):
    prompt: str | None = Field(default=None, description="Raw text prompt")
    prompt_len: int | None = Field(
        default=None, ge=1, le=4096, description="Deterministic corpus prompt length in tokens"
    )
    max_new_tokens: int = Field(default=24, ge=1, le=256)
    timeout_s: float | None = Field(default=None, gt=0.0, le=600.0)


class AdminConfigRequest(BaseModel):
    max_queue_size: int | None = Field(default=None, ge=0, le=1024)
    max_est_wait_ms: float | None = Field(default=None, ge=0.0, le=600000.0)
    queue_policy: Literal["fifo", "sjf"] | None = None
    reset_stats: bool = False


@dataclass
class StreamItem:
    req: ScheduledRequest
    loop: asyncio.AbstractEventLoop
    out_q: asyncio.Queue[tuple[str, dict[str, Any]] | None]
    deadline: float
    reserved_blocks: int = 0
    cancelled: threading.Event = field(default_factory=threading.Event)
    terminal_sent: bool = False
    emitted_tokens: int = 0


def _sse(event: str, data: dict[str, Any]) -> str:
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


class ServingRuntime:
    """Thin async-to-sync bridge driving ContinuousBatchingEngine step-by-step."""

    def __init__(
        self,
        engine: ContinuousBatchingEngine,
        tokenizer,
        max_queue_size: int = 2,
        default_timeout_s: float = 120.0,
        max_est_wait_ms: float = 4000.0,
        queue_policy: Literal["fifo", "sjf"] = "sjf",
        model_name: str = "unknown",
    ) -> None:
        self.engine = engine
        self.tokenizer = tokenizer
        self.max_queue_size = max_queue_size
        self.default_timeout_s = default_timeout_s
        self.max_est_wait_ms = max_est_wait_ms
        self.queue_policy = queue_policy
        self.model_name = model_name

        self._lock = threading.Lock()
        self._cond = threading.Condition(self._lock)
        self._waiting: deque[StreamItem] = deque()
        self._prefilling: list[StreamItem] = []
        self._running: list[StreamItem] = []
        self._stop = threading.Event()
        self._worker = threading.Thread(target=self._run_loop, name="cb-worker", daemon=True)

        # EWMA latency estimators for predictive TTFT SLO admission control
        self._ewma_prefill_ms: float = 750.0
        self._ewma_step_ms: float = 320.0

        self._proc = psutil.Process()
        self._peak_rss_bytes = self._proc.memory_info().rss

        # Counters for observability & fault verification
        self.counters: dict[str, int] = {
            "accepted": 0,
            "completed": 0,
            "rejected_queue_full": 0,
            "rejected_slo_wait": 0,
            "rejected_kv_busy": 0,
            "rejected_oversized": 0,
            "timed_out": 0,
            "disconnected": 0,
        }

    def start(self) -> None:
        if not self._worker.is_alive():
            self._stop.clear()
            self._worker.start()

    def stop(self) -> None:
        self._stop.set()
        with self._cond:
            self._cond.notify_all()
        if self._worker.is_alive():
            self._worker.join(timeout=5.0)

    def _sample_rss(self) -> None:
        try:
            rss = self._proc.memory_info().rss
            if rss > self._peak_rss_bytes:
                self._peak_rss_bytes = rss
        except Exception:
            pass

    def _push(self, item: StreamItem, payload: tuple[str, dict[str, Any]] | None) -> None:
        try:
            item.loop.call_soon_threadsafe(item.out_q.put_nowait, payload)
        except RuntimeError:
            # Event loop already closed
            item.cancelled.set()

    def _decode_token_piece(self, token_id: int) -> str:
        if self.tokenizer is None:
            return f"<{token_id}>"
        try:
            return self.tokenizer.decode([token_id], skip_special_tokens=False)
        except Exception:
            return f"<{token_id}>"

    def encode_request(self, body: GenerateRequest) -> list[int]:
        if body.prompt_len is not None:
            return token_ids_for_length(self.tokenizer, body.prompt_len)
        if body.prompt is not None and body.prompt.strip():
            ids = self.tokenizer(body.prompt, add_special_tokens=False)["input_ids"]
            if ids:
                return ids
        raise HTTPException(status_code=400, detail={"error": "empty_prompt"})

    def _estimate_wait_ms_locked(self) -> float:
        """Predict queueing wait (ms) before a newly submitted request starts prefill.

        Caller must hold self._lock.
        """
        max_b = self.engine.max_batch_size
        active = len(self._running) + len(self._prefilling)
        waiting = len(self._waiting)
        in_flight = active + waiting
        if in_flight < max_b:
            # Fits inside current batch wave; only waits behind in-progress prefills
            return (len(self._prefilling) + waiting) * self._ewma_prefill_ms

        # Must wait for a running slot to finish + queued prefills ahead
        rem_steps = sorted(
            max(1, it.req.gen_tokens - len(it.req.generated_ids))
            for it in (self._running + self._prefilling)
        )
        overflow_idx = in_flight - max_b
        wave_wait_ms = 0.0
        if rem_steps:
            slot_steps = rem_steps[min(overflow_idx, len(rem_steps) - 1)]
            wave_wait_ms = slot_steps * self._ewma_step_ms
        return wave_wait_ms + (overflow_idx + 1) * self._ewma_prefill_ms

    def _committed_blocks_locked(self) -> int:
        return sum(it.reserved_blocks for it in self._running) + sum(
            it.reserved_blocks for it in self._prefilling
        ) + sum(it.reserved_blocks for it in self._waiting)

    def submit(self, body: GenerateRequest, loop: asyncio.AbstractEventLoop) -> StreamItem:
        prompt_ids = self.encode_request(body)
        pool = self.engine.pool
        total_needed_tokens = len(prompt_ids) + body.max_new_tokens
        need_blocks = (total_needed_tokens + pool.block_size - 1) // pool.block_size
        if need_blocks > pool.num_blocks:
            with self._lock:
                self.counters["rejected_oversized"] += 1
            raise HTTPException(
                status_code=413,
                detail={
                    "error": "prompt_exceeds_kv_pool",
                    "prompt_tokens": len(prompt_ids),
                    "max_new_tokens": body.max_new_tokens,
                    "needed_blocks": need_blocks,
                    "pool_blocks": pool.num_blocks,
                    "pool_capacity_tokens": pool.num_blocks * pool.block_size,
                },
            )

        timeout_s = body.timeout_s if body.timeout_s is not None else self.default_timeout_s
        now = time.perf_counter()
        req = ScheduledRequest(
            req_id=f"http-{uuid.uuid4().hex[:10]}",
            prompt_ids=prompt_ids,
            gen_tokens=body.max_new_tokens,
            submit_t=now,
        )
        item = StreamItem(
            req=req,
            loop=loop,
            out_q=asyncio.Queue(),
            deadline=now + timeout_s,
            reserved_blocks=need_blocks,
        )

        with self._cond:
            active = len(self._running) + len(self._prefilling)
            in_flight = active + len(self._waiting)
            max_in_flight = self.engine.max_batch_size + self.max_queue_size

            # Gate 1: hard in-flight capacity (max_batch + max_queue)
            if in_flight >= max_in_flight:
                self.counters["rejected_queue_full"] += 1
                retry_s = max(1, math.ceil(self._ewma_step_ms * 4 / 1000.0))
                raise HTTPException(
                    status_code=429,
                    detail={
                        "error": "queue_full",
                        "in_flight": in_flight,
                        "max_in_flight": max_in_flight,
                        "waiting": len(self._waiting),
                        "running": len(self._running),
                        "prefilling": len(self._prefilling),
                        "max_queue_size": self.max_queue_size,
                    },
                    headers={"Retry-After": str(retry_s), "X-Reject-Reason": "queue_full"},
                )

            # Gate 2: committed KV pool budget protection (prevents mid-decode OOM/5xx)
            committed = self._committed_blocks_locked()
            if committed + need_blocks > pool.num_blocks:
                self.counters["rejected_kv_busy"] += 1
                retry_s = max(1, math.ceil(self._ewma_step_ms * 4 / 1000.0))
                raise HTTPException(
                    status_code=429,
                    detail={
                        "error": "kv_pool_busy",
                        "committed_blocks": committed,
                        "needed_blocks": need_blocks,
                        "pool_blocks": pool.num_blocks,
                    },
                    headers={"Retry-After": str(retry_s), "X-Reject-Reason": "kv_pool_busy"},
                )

            # Gate 3: predictive TTFT wait-time SLO gate
            est_wait_ms = self._estimate_wait_ms_locked()
            if self.max_est_wait_ms > 0 and est_wait_ms > self.max_est_wait_ms:
                self.counters["rejected_slo_wait"] += 1
                retry_s = max(1, math.ceil(est_wait_ms / 1000.0))
                raise HTTPException(
                    status_code=429,
                    detail={
                        "error": "slo_wait_exceeded",
                        "est_wait_ms": round(est_wait_ms, 1),
                        "max_est_wait_ms": self.max_est_wait_ms,
                        "in_flight": in_flight,
                        "max_batch_size": self.engine.max_batch_size,
                    },
                    headers={"Retry-After": str(retry_s), "X-Reject-Reason": "slo_wait_exceeded"},
                )

            self._waiting.append(item)
            self.counters["accepted"] += 1
            self._cond.notify()
        return item

    def _finish_error(self, item: StreamItem, err_code: str, stage: str, free_kv: bool) -> None:
        if free_kv:
            self.engine.pool.free_request(item.req.req_id)
        if not item.terminal_sent:
            item.terminal_sent = True
            self._push(
                item,
                (
                    "error",
                    {
                        "req_id": item.req.req_id,
                        "error": err_code,
                        "stage": stage,
                        "generated_so_far": len(item.req.generated_ids),
                    },
                ),
            )
            self._push(item, None)

    def _finish_done(self, item: StreamItem) -> None:
        self.engine.pool.free_request(item.req.req_id)
        req = item.req
        ttft_ms = (req.first_token_t - req.submit_t) * 1000
        svc_ttft_ms = (req.first_token_t - req.admit_t) * 1000
        e2e_ms = (req.step_times[-1] - req.submit_t) * 1000
        if len(req.step_times) >= 2:
            tpot_ms = (req.step_times[-1] - req.step_times[0]) * 1000 / (len(req.step_times) - 1)
        else:
            tpot_ms = 0.0
        if not item.terminal_sent:
            item.terminal_sent = True
            self._push(
                item,
                (
                    "done",
                    {
                        "req_id": req.req_id,
                        "prompt_tokens": len(req.prompt_ids),
                        "gen_tokens": len(req.generated_ids),
                        "service_ttft_ms": round(svc_ttft_ms, 2),
                        "burst_ttft_ms": round(ttft_ms, 2),
                        "tpot_ms": round(tpot_ms, 2),
                        "e2e_ms": round(e2e_ms, 2),
                    },
                ),
            )
            self._push(item, None)

    def _emit_latest_token(self, item: StreamItem) -> None:
        req = item.req
        step = len(req.generated_ids)
        tid = req.generated_ids[-1]
        ts_ms = round((req.step_times[-1] - req.submit_t) * 1000, 2)
        item.emitted_tokens = step
        self._push(
            item,
            (
                "token",
                {
                    "req_id": req.req_id,
                    "step": step,
                    "token_id": tid,
                    "text": self._decode_token_piece(tid),
                    "ts_ms": ts_ms,
                },
            ),
        )

    def _pop_next_waiting_locked(self, now: float) -> StreamItem | None:
        """Select next waiting item to prefill (FIFO or SJF with anti-starvation aging)."""
        if not self._waiting:
            return None
        if self.queue_policy == "fifo" or len(self._waiting) == 1:
            return self._waiting.popleft()

        # SJF with aging: any item waiting > 2 * ewma_prefill_ms gets priority
        aging_s = max(0.5, 2.0 * self._ewma_prefill_ms / 1000.0)
        best_idx = 0
        best_key: tuple[int, int, float] | None = None
        for idx, it in enumerate(self._waiting):
            waited = now - it.req.submit_t
            aged = 0 if waited >= aging_s else 1
            key = (aged, len(it.req.prompt_ids), it.req.submit_t)
            if best_key is None or key < best_key:
                best_key = key
                best_idx = idx
        items = list(self._waiting)
        chosen = items.pop(best_idx)
        self._waiting = deque(items)
        return chosen

    def _run_loop(self) -> None:
        orig_impl = getattr(self.engine.model.config, "_attn_implementation", None)
        if orig_impl is not None:
            self.engine.model.config._attn_implementation = "paged_kv"
        try:
            while not self._stop.is_set():
                # 1. Wait until there is work
                with self._cond:
                    if not self._waiting and not self._running:
                        self._cond.wait(timeout=0.1)
                        continue

                    # Purge cancelled or timed-out items still in waiting queue
                    now = time.perf_counter()
                    kept_waiting: deque[StreamItem] = deque()
                    while self._waiting:
                        w = self._waiting.popleft()
                        if w.cancelled.is_set():
                            self.counters["disconnected"] += 1
                            self._push(w, None)
                        elif now >= w.deadline:
                            self.counters["timed_out"] += 1
                            self._finish_error(w, "request_timeout", "queue", free_kv=False)
                        else:
                            kept_waiting.append(w)
                    self._waiting = kept_waiting

                    # Admit waiting requests while batch slots & KV blocks allow
                    to_prefill: list[StreamItem] = []
                    while (
                        self._waiting
                        and (len(self._running) + len(to_prefill)) < self.engine.max_batch_size
                    ):
                        # Peek candidate; check pool capacity before moving to _prefilling
                        cand = self._pop_next_waiting_locked(now)
                        if cand is None:
                            break
                        if not self.engine.pool.can_allocate(len(cand.req.prompt_ids) + 1):
                            self._waiting.appendleft(cand)
                            break
                        to_prefill.append(cand)
                    self._prefilling = list(to_prefill)

                # 2. Prefill newly admitted requests (outside lock so /generate accepts concurrently)
                for item in to_prefill:
                    if item.cancelled.is_set():
                        with self._lock:
                            if item in self._prefilling:
                                self._prefilling.remove(item)
                            self.counters["disconnected"] += 1
                        self._push(item, None)
                        continue
                    if time.perf_counter() >= item.deadline:
                        with self._lock:
                            if item in self._prefilling:
                                self._prefilling.remove(item)
                            self.counters["timed_out"] += 1
                        self._finish_error(item, "request_timeout", "admit", free_kv=False)
                        continue

                    t_pf0 = time.perf_counter()
                    self.engine._prefill_one(item.req)
                    pf_ms = (time.perf_counter() - t_pf0) * 1000.0
                    self._sample_rss()
                    with self._lock:
                        self._ewma_prefill_ms = 0.7 * self._ewma_prefill_ms + 0.3 * pf_ms
                        if item in self._prefilling:
                            self._prefilling.remove(item)

                    if item.cancelled.is_set():
                        self.engine.pool.free_request(item.req.req_id)
                        with self._lock:
                            self.counters["disconnected"] += 1
                        self._push(item, None)
                        continue
                    self._emit_latest_token(item)

                    if len(item.req.generated_ids) >= item.req.gen_tokens:
                        self._finish_done(item)
                        with self._lock:
                            self.counters["completed"] += 1
                    elif time.perf_counter() >= item.deadline:
                        with self._lock:
                            self.counters["timed_out"] += 1
                        self._finish_error(item, "request_timeout", "prefill", free_kv=True)
                    else:
                        with self._lock:
                            self._running.append(item)

                # 3. Check running requests for cancellation / timeout before decode
                with self._lock:
                    active: list[StreamItem] = []
                    now = time.perf_counter()
                    for item in self._running:
                        if item.cancelled.is_set():
                            self.engine.pool.free_request(item.req.req_id)
                            self.counters["disconnected"] += 1
                            self._push(item, None)
                        elif now >= item.deadline:
                            self.counters["timed_out"] += 1
                            self._finish_error(item, "request_timeout", "running", free_kv=True)
                        else:
                            active.append(item)
                    self._running = active
                    step_batch = list(self._running)

                if not step_batch:
                    continue

                # 4. Run ONE continuous-batched decode step via existing scheduler
                t_dec0 = time.perf_counter()
                self.engine._decode_step([it.req for it in step_batch])
                dec_ms = (time.perf_counter() - t_dec0) * 1000.0
                self._sample_rss()
                with self._lock:
                    self._ewma_step_ms = 0.7 * self._ewma_step_ms + 0.3 * dec_ms

                # 5. Stream newly generated tokens & evict completed / timed-out / disconnected
                still_running: list[StreamItem] = []
                now = time.perf_counter()
                for item in step_batch:
                    if item.cancelled.is_set():
                        self.engine.pool.free_request(item.req.req_id)
                        with self._lock:
                            self.counters["disconnected"] += 1
                        self._push(item, None)
                        continue

                    self._emit_latest_token(item)

                    if len(item.req.generated_ids) >= item.req.gen_tokens:
                        self._finish_done(item)
                        with self._lock:
                            self.counters["completed"] += 1
                    elif now >= item.deadline:
                        with self._lock:
                            self.counters["timed_out"] += 1
                        self._finish_error(item, "request_timeout", "decode", free_kv=True)
                    else:
                        still_running.append(item)

                with self._lock:
                    self._running = still_running
        finally:
            # Drain any remaining running requests on shutdown
            with self._lock:
                for item in self._running + self._prefilling:
                    self.engine.pool.free_request(item.req.req_id)
                    self._push(item, None)
                self._running.clear()
                self._prefilling.clear()
                for item in self._waiting:
                    self._push(item, None)
                self._waiting.clear()
            if orig_impl is not None:
                self.engine.model.config._attn_implementation = orig_impl

    def health(self) -> dict[str, Any]:
        self._sample_rss()
        with self._lock:
            in_flight = len(self._running) + len(self._prefilling) + len(self._waiting)
            return {
                "status": "ok",
                "model": self.model_name,
                "torch_num_threads": torch.get_num_threads(),
                "max_batch_size": self.engine.max_batch_size,
                "max_queue_size": self.max_queue_size,
                "max_in_flight": self.engine.max_batch_size + self.max_queue_size,
                "max_est_wait_ms": self.max_est_wait_ms,
                "queue_policy": self.queue_policy,
                "waiting": len(self._waiting),
                "prefilling": len(self._prefilling),
                "running": len(self._running),
                "in_flight": in_flight,
                "ewma_prefill_ms": round(self._ewma_prefill_ms, 1),
                "ewma_step_ms": round(self._ewma_step_ms, 1),
                "rss_mb": round(self._proc.memory_info().rss / 1024**2, 1),
                "peak_rss_mb": round(self._peak_rss_bytes / 1024**2, 1),
                "counters": dict(self.counters),
                "pool_stats": self.engine.pool.stats(),
            }

    def configure(self, cfg: AdminConfigRequest) -> dict[str, Any]:
        with self._lock:
            if cfg.max_queue_size is not None:
                self.max_queue_size = cfg.max_queue_size
            if cfg.max_est_wait_ms is not None:
                self.max_est_wait_ms = cfg.max_est_wait_ms
            if cfg.queue_policy is not None:
                self.queue_policy = cfg.queue_policy
            if cfg.reset_stats:
                if self._waiting or self._running or self._prefilling:
                    raise HTTPException(status_code=409, detail={"error": "server_busy"})
                for k in self.counters:
                    self.counters[k] = 0
                pool = self.engine.pool
                pool.total_allocs = 0
                pool.total_frees = 0
                pool.blocks_reused = 0
                pool.peak_blocks_used = 0
                pool.never_used = set(range(pool.num_blocks))
                self._peak_rss_bytes = self._proc.memory_info().rss
        return self.health()


def create_app(runtime: ServingRuntime) -> FastAPI:
    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        runtime.start()
        try:
            yield
        finally:
            runtime.stop()

    app = FastAPI(title="LLM Serving Bench (CPU-only Paged KV + CB)", lifespan=lifespan)
    app.state.runtime = runtime

    @app.get("/health")
    async def get_health():
        return runtime.health()

    @app.post("/admin/config")
    async def post_admin_config(cfg: AdminConfigRequest, request: Request):
        if os.environ.get("LSB_ENABLE_ADMIN", "").strip().lower() not in ("1", "true", "yes"):
            raise HTTPException(status_code=403, detail="admin endpoint disabled")
        token = os.environ.get("LSB_ADMIN_TOKEN", "")
        if token:
            authorization = request.headers.get("authorization", "")
            scheme, _, supplied = authorization.partition(" ")
            if scheme.lower() != "bearer" or not hmac.compare_digest(
                supplied.encode("utf-8"), token.encode("utf-8")
            ):
                raise HTTPException(status_code=401, detail="invalid admin token", headers={"WWW-Authenticate": "Bearer"})
        elif request.client is None or request.client.host not in ("127.0.0.1", "::1", "localhost", "testclient"):
            raise HTTPException(status_code=403, detail="admin endpoint requires loopback client")
        return runtime.configure(cfg)

    @app.post("/generate")
    async def post_generate(body: GenerateRequest):
        loop = asyncio.get_running_loop()
        item = runtime.submit(body, loop)

        async def event_stream() -> AsyncIterator[str]:
            try:
                while True:
                    msg = await item.out_q.get()
                    if msg is None:
                        break
                    ev, payload = msg
                    yield _sse(ev, payload)
                    if ev in ("done", "error"):
                        break
            except asyncio.CancelledError:
                item.cancelled.set()
                raise
            finally:
                if not item.terminal_sent:
                    item.cancelled.set()

        return StreamingResponse(
            event_stream(),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    return app


def _build_tiny_smoke_model():
    from transformers import Qwen2Config, Qwen2ForCausalLM

    class _SmokeTokenizer:
        eos_token_id = 2

        def __call__(self, text: str, add_special_tokens: bool = False):
            words = text.split() or ["x"]
            return {"input_ids": [3 + (sum(ord(ch) for ch in w) % 240) for w in words]}

        def decode(self, ids: list[int], skip_special_tokens: bool = False) -> str:
            return " ".join(f"w{i}" for i in ids)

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
    return model, _SmokeTokenizer()


def build_runtime_from_env() -> ServingRuntime:
    tiny_smoke = os.environ.get("LSB_TINY_SMOKE", "").strip().lower() in ("1", "true", "yes")
    model_path = os.environ.get("LSB_MODEL", ".models/Qwen2.5-0.5B-Instruct")
    dtype_name = os.environ.get("LSB_DTYPE", "float32")
    threads = int(os.environ.get("LSB_THREADS", "4"))
    max_batch_size = int(os.environ.get("LSB_MAX_BATCH", "4"))
    block_size = int(os.environ.get("LSB_BLOCK_SIZE", "16"))
    num_blocks = int(os.environ.get("LSB_NUM_BLOCKS", "64"))
    max_queue_size = int(os.environ.get("LSB_MAX_QUEUE", "2"))
    default_timeout_s = float(os.environ.get("LSB_TIMEOUT_S", "120"))
    max_est_wait_ms = float(os.environ.get("LSB_MAX_EST_WAIT_MS", "4000"))
    queue_policy = os.environ.get("LSB_QUEUE_POLICY", "sjf")

    os.environ["OMP_NUM_THREADS"] = str(threads)
    os.environ["MKL_NUM_THREADS"] = str(threads)
    torch.set_num_threads(threads)

    if tiny_smoke:
        model, tok = _build_tiny_smoke_model()
        model_label = "tiny-qwen2-smoke"
    else:
        tok = AutoTokenizer.from_pretrained(model_path)
        model = AutoModelForCausalLM.from_pretrained(model_path, dtype=getattr(torch, dtype_name))
        model.eval()
        model_label = model_path

    engine = ContinuousBatchingEngine(
        model=model,
        max_batch_size=max_batch_size,
        block_size=block_size,
        num_blocks=num_blocks,
    )
    return ServingRuntime(
        engine=engine,
        tokenizer=tok,
        max_queue_size=max_queue_size,
        default_timeout_s=default_timeout_s,
        max_est_wait_ms=max_est_wait_ms,
        queue_policy="fifo" if queue_policy == "fifo" else "sjf",
        model_name=model_label,
    )


def main(argv: list[str] | None = None) -> int:
    import uvicorn

    p = argparse.ArgumentParser(description="Run minimal FastAPI SSE server over Paged KV + CB")
    p.add_argument("--host", default=os.environ.get("LSB_HOST", "127.0.0.1"))
    p.add_argument("--port", type=int, default=int(os.environ.get("LSB_PORT", "8000")))
    p.add_argument("--model", default=os.environ.get("LSB_MODEL", ".models/Qwen2.5-0.5B-Instruct"))
    p.add_argument(
        "--tiny-smoke",
        action="store_true",
        default=os.environ.get("LSB_TINY_SMOKE", "").strip().lower() in ("1", "true", "yes"),
        help="serve tiny in-memory Qwen2 for Docker/CI smoke",
    )
    p.add_argument("--dtype", default=os.environ.get("LSB_DTYPE", "float32"), choices=["float32", "bfloat16"])
    p.add_argument("--threads", type=int, default=int(os.environ.get("LSB_THREADS", "4")))
    p.add_argument("--max-batch", type=int, default=int(os.environ.get("LSB_MAX_BATCH", "4")))
    p.add_argument("--block-size", type=int, default=int(os.environ.get("LSB_BLOCK_SIZE", "16")))
    p.add_argument("--num-blocks", type=int, default=int(os.environ.get("LSB_NUM_BLOCKS", "64")))
    p.add_argument("--max-queue", type=int, default=int(os.environ.get("LSB_MAX_QUEUE", "2")))
    p.add_argument("--max-est-wait-ms", type=float, default=float(os.environ.get("LSB_MAX_EST_WAIT_MS", "4000")))
    p.add_argument("--queue-policy", default=os.environ.get("LSB_QUEUE_POLICY", "sjf"), choices=["fifo", "sjf"])
    p.add_argument("--timeout-s", type=float, default=float(os.environ.get("LSB_TIMEOUT_S", "120")))
    args = p.parse_args(argv)

    os.environ["LSB_TINY_SMOKE"] = "1" if args.tiny_smoke else "0"
    os.environ["LSB_MODEL"] = args.model
    os.environ["LSB_DTYPE"] = args.dtype
    os.environ["LSB_THREADS"] = str(args.threads)
    os.environ["LSB_MAX_BATCH"] = str(args.max_batch)
    os.environ["LSB_BLOCK_SIZE"] = str(args.block_size)
    os.environ["LSB_NUM_BLOCKS"] = str(args.num_blocks)
    os.environ["LSB_MAX_QUEUE"] = str(args.max_queue)
    os.environ["LSB_MAX_EST_WAIT_MS"] = str(args.max_est_wait_ms)
    os.environ["LSB_QUEUE_POLICY"] = args.queue_policy
    os.environ["LSB_TIMEOUT_S"] = str(args.timeout_s)

    runtime = build_runtime_from_env()
    app = create_app(runtime)
    uvicorn.run(app, host=args.host, port=args.port, log_level="warning")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
