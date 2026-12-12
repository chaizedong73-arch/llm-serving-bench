"""Fast integration tests for FastAPI SSE /generate + reject / timeout / disconnect handling.

Uses a lightweight fake ContinuousBatchingEngine backed by a REAL PagedKVPool so
we verify block allocation, recycling, backpressure, timeout eviction, and mid-stream
disconnect cleanup in <1s without loading 2 GB weights.
"""
from __future__ import annotations

import asyncio
import json
import time
import types
import unittest

import httpx
import torch

from bench.paged_kv import PagedKVPool, ScheduledRequest
from server.app import ServingRuntime, create_app


class _DummyTokenizer:
    def __call__(self, text: str, add_special_tokens: bool = False):
        return {"input_ids": list(range(1, len(text.split()) + 1))}

    def decode(self, ids: list[int], skip_special_tokens: bool = False) -> str:
        return f"t{ids[0]}"


class _StubEngine:
    """Drives a real PagedKVPool with configurable step latency to test all fault paths."""

    def __init__(self, max_batch_size: int = 2, block_size: int = 8, num_blocks: int = 8, step_delay_s: float = 0.03):
        self.max_batch_size = max_batch_size
        self.block_size = block_size
        self.step_delay_s = step_delay_s
        self.model = types.SimpleNamespace(config=types.SimpleNamespace(_attn_implementation="sdpa"))
        self.pool = PagedKVPool(
            num_layers=1,
            num_blocks=num_blocks,
            num_kv_heads=1,
            block_size=block_size,
            head_dim=4,
            dtype=torch.float32,
        )

    def _prefill_one(self, req: ScheduledRequest) -> None:
        req.admit_t = time.perf_counter()
        self.pool.allocate_request(req.req_id, len(req.prompt_ids))
        time.sleep(self.step_delay_s)
        t_now = time.perf_counter()
        req.cur_len = len(req.prompt_ids)
        self.pool.seq_lens[req.req_id] = req.cur_len
        req.last_token_id = 100
        req.generated_ids.append(100)
        req.first_token_t = t_now
        req.step_times.append(t_now)

    def _decode_step(self, running: list[ScheduledRequest]) -> None:
        for r in running:
            self.pool.ensure_capacity(r.req_id, r.cur_len + 1)
        time.sleep(self.step_delay_s)
        t_now = time.perf_counter()
        for r in running:
            r.cur_len += 1
            self.pool.seq_lens[r.req_id] = r.cur_len
            nxt = 100 + len(r.generated_ids)
            r.last_token_id = nxt
            r.generated_ids.append(nxt)
            r.step_times.append(t_now)


def _parse_sse(body: str) -> list[tuple[str, dict]]:
    events: list[tuple[str, dict]] = []
    cur_event = "message"
    for line in body.splitlines():
        if line.startswith("event:"):
            cur_event = line.split(":", 1)[1].strip()
        elif line.startswith("data:"):
            events.append((cur_event, json.loads(line.split(":", 1)[1].strip())))
    return events


class TestFastAPIServingFaults(unittest.IsolatedAsyncioTestCase):
    async def _run_with_runtime(self, runtime: ServingRuntime, fn):
        app = create_app(runtime)
        runtime.start()
        try:
            transport = httpx.ASGITransport(app=app)
            async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
                return await fn(client)
        finally:
            runtime.stop()

    async def test_sse_streaming_and_zero_leak(self):
        eng = _StubEngine(max_batch_size=2, block_size=8, num_blocks=8, step_delay_s=0.01)
        rt = ServingRuntime(eng, _DummyTokenizer(), max_queue_size=4, default_timeout_s=5.0, model_name="stub")

        async def _check(client: httpx.AsyncClient):
            resp = await client.post("/generate", json={"prompt_len": 12, "max_new_tokens": 5})
            self.assertEqual(resp.status_code, 200)
            evs = _parse_sse(resp.text)
            toks = [e for e in evs if e[0] == "token"]
            dones = [e for e in evs if e[0] == "done"]
            self.assertEqual(len(toks), 5)
            self.assertEqual(len(dones), 1)
            self.assertEqual(dones[0][1]["gen_tokens"], 5)
            h = (await client.get("/health")).json()
            self.assertEqual(h["pool_stats"]["leaked_blocks"], 0)
            self.assertEqual(h["counters"]["completed"], 1)

        await self._run_with_runtime(rt, _check)

    async def test_reject_oversized_413(self):
        # Pool capacity = 4 blocks * 8 = 32 tokens
        eng = _StubEngine(max_batch_size=2, block_size=8, num_blocks=4, step_delay_s=0.01)
        rt = ServingRuntime(eng, _DummyTokenizer(), max_queue_size=4, default_timeout_s=5.0, model_name="stub")

        async def _check(client: httpx.AsyncClient):
            resp = await client.post("/generate", json={"prompt_len": 40, "max_new_tokens": 4})
            self.assertEqual(resp.status_code, 413)
            self.assertEqual(resp.json()["detail"]["error"], "prompt_exceeds_kv_pool")
            h = (await client.get("/health")).json()
            self.assertEqual(h["counters"]["rejected_oversized"], 1)
            self.assertEqual(h["pool_stats"]["leaked_blocks"], 0)

        await self._run_with_runtime(rt, _check)

    async def test_reject_queue_full_429(self):
        # max_batch=1, max_queue=1 -> max_in_flight=2; disable SLO gate to test hard queue cap
        eng = _StubEngine(max_batch_size=1, block_size=8, num_blocks=16, step_delay_s=0.05)
        rt = ServingRuntime(
            eng,
            _DummyTokenizer(),
            max_queue_size=1,
            max_est_wait_ms=0.0,
            default_timeout_s=10.0,
            model_name="stub",
        )

        async def _check(client: httpx.AsyncClient):
            tasks = [
                asyncio.create_task(client.post("/generate", json={"prompt_len": 8, "max_new_tokens": 4}))
                for _ in range(5)
            ]
            resps = await asyncio.gather(*tasks)
            codes = [r.status_code for r in resps]
            self.assertIn(429, codes)
            self.assertIn(200, codes)
            self.assertTrue(all(c in (200, 429) for c in codes))
            h = (await client.get("/health")).json()
            self.assertGreaterEqual(h["counters"]["rejected_queue_full"], 1)
            self.assertEqual(h["pool_stats"]["leaked_blocks"], 0)

        await self._run_with_runtime(rt, _check)

    async def test_reject_slo_wait_429(self):
        # max_batch=1, max_queue=4, tight max_est_wait_ms=50ms -> 2nd concurrent req rejected by SLO gate
        eng = _StubEngine(max_batch_size=1, block_size=8, num_blocks=16, step_delay_s=0.05)
        rt = ServingRuntime(
            eng,
            _DummyTokenizer(),
            max_queue_size=4,
            max_est_wait_ms=50.0,
            default_timeout_s=10.0,
            model_name="stub",
        )

        async def _check(client: httpx.AsyncClient):
            resps = await asyncio.gather(
                *[client.post("/generate", json={"prompt_len": 8, "max_new_tokens": 6}) for _ in range(4)]
            )
            codes = [r.status_code for r in resps]
            self.assertIn(429, codes)
            self.assertTrue(all(c in (200, 429) for c in codes))
            slo_429s = [r for r in resps if r.status_code == 429 and r.headers.get("X-Reject-Reason") == "slo_wait_exceeded"]
            self.assertGreaterEqual(len(slo_429s), 1)
            h = (await client.get("/health")).json()
            self.assertGreaterEqual(h["counters"]["rejected_slo_wait"], 1)
            self.assertEqual(h["pool_stats"]["leaked_blocks"], 0)

        await self._run_with_runtime(rt, _check)

    async def test_reject_kv_pool_busy_429(self):
        # Pool has 6 blocks (48 tok); each req needs 4 blocks (28 tok) -> 2nd concurrent hits kv_pool_busy
        eng = _StubEngine(max_batch_size=4, block_size=8, num_blocks=6, step_delay_s=0.04)
        rt = ServingRuntime(
            eng,
            _DummyTokenizer(),
            max_queue_size=4,
            max_est_wait_ms=0.0,
            default_timeout_s=10.0,
            model_name="stub",
        )

        async def _check(client: httpx.AsyncClient):
            resps = await asyncio.gather(
                *[client.post("/generate", json={"prompt_len": 24, "max_new_tokens": 4}) for _ in range(3)]
            )
            codes = [r.status_code for r in resps]
            self.assertIn(429, codes)
            self.assertTrue(all(c in (200, 429) for c in codes))
            h = (await client.get("/health")).json()
            self.assertGreaterEqual(h["counters"]["rejected_kv_busy"], 1)
            self.assertEqual(h["pool_stats"]["leaked_blocks"], 0)

        await self._run_with_runtime(rt, _check)

    async def test_c16_overload_zero_5xx_and_zero_leak(self):
        eng = _StubEngine(max_batch_size=4, block_size=8, num_blocks=32, step_delay_s=0.03)
        rt = ServingRuntime(
            eng,
            _DummyTokenizer(),
            max_queue_size=2,
            max_est_wait_ms=500.0,
            default_timeout_s=10.0,
            model_name="stub",
        )

        async def _check(client: httpx.AsyncClient):
            resps = await asyncio.gather(
                *[client.post("/generate", json={"prompt_len": 16, "max_new_tokens": 6}) for _ in range(16)]
            )
            codes = [r.status_code for r in resps]
            self.assertFalse(any(c >= 500 for c in codes), f"unexpected 5xx in {codes}")
            self.assertIn(200, codes)
            self.assertIn(429, codes)
            h = (await client.get("/health")).json()
            self.assertEqual(h["pool_stats"]["leaked_blocks"], 0)

        await self._run_with_runtime(rt, _check)

    async def test_timeout_eviction_and_zero_leak(self):
        # Each step takes 0.06s; 10 tokens needs ~0.6s > 0.12s timeout
        eng = _StubEngine(max_batch_size=2, block_size=8, num_blocks=8, step_delay_s=0.06)
        rt = ServingRuntime(eng, _DummyTokenizer(), max_queue_size=4, default_timeout_s=5.0, model_name="stub")

        async def _check(client: httpx.AsyncClient):
            resp = await client.post("/generate", json={"prompt_len": 8, "max_new_tokens": 10, "timeout_s": 0.12})
            self.assertEqual(resp.status_code, 200)
            evs = _parse_sse(resp.text)
            errs = [e for e in evs if e[0] == "error"]
            self.assertEqual(len(errs), 1)
            self.assertEqual(errs[0][1]["error"], "request_timeout")
            await asyncio.sleep(0.1)
            h = (await client.get("/health")).json()
            self.assertEqual(h["counters"]["timed_out"], 1)
            self.assertEqual(h["pool_stats"]["leaked_blocks"], 0)

        await self._run_with_runtime(rt, _check)

    async def test_disconnect_cleanup_and_zero_leak(self):
        # Verify real TCP mid-stream disconnect over uvicorn frees KV blocks immediately
        import socket
        import uvicorn

        eng = _StubEngine(max_batch_size=2, block_size=8, num_blocks=8, step_delay_s=0.05)
        rt = ServingRuntime(eng, _DummyTokenizer(), max_queue_size=4, default_timeout_s=5.0, model_name="stub")
        app = create_app(rt)

        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            s.bind(("127.0.0.1", 0))
            port = int(s.getsockname()[1])

        cfg = uvicorn.Config(app, host="127.0.0.1", port=port, log_level="error")
        server = uvicorn.Server(cfg)
        srv_task = asyncio.create_task(server.serve())
        base_url = f"http://127.0.0.1:{port}"
        try:
            async with httpx.AsyncClient(base_url=base_url, timeout=5.0) as client:
                for _ in range(40):
                    try:
                        if (await client.get("/health")).status_code == 200:
                            break
                    except Exception:
                        await asyncio.sleep(0.05)

                got_tokens = 0
                async with client.stream("POST", "/generate", json={"prompt_len": 8, "max_new_tokens": 20}) as resp:
                    self.assertEqual(resp.status_code, 200)
                    async for line in resp.aiter_lines():
                        if line.startswith("event: token"):
                            got_tokens += 1
                            if got_tokens >= 2:
                                break  # abrupt TCP close mid-stream

                await asyncio.sleep(0.25)
                h = (await client.get("/health")).json()
                self.assertEqual(got_tokens, 2)
                self.assertGreaterEqual(h["counters"]["disconnected"], 1)
                self.assertEqual(h["running"], 0)
                self.assertEqual(h["pool_stats"]["leaked_blocks"], 0)
        finally:
            server.should_exit = True
            await srv_task


if __name__ == "__main__":
    unittest.main()
