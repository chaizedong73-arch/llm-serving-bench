"""Paged KV Block Pool + Continuous Batching Scheduler (CPU-only, PyTorch).

On CPU-only machines there is no GPU VRAM fragmentation; the memory benefit of
Paged KV here comes from host RAM reuse (a fixed pre-allocated block pool that
recycles physical blocks immediately on request completion, avoiding per-step
torch.cat reallocations) combined with continuous batching weight-read
amortization across heterogeneous-length active requests.
"""
from __future__ import annotations

import time
from collections import deque
from dataclasses import dataclass, field
from typing import Any

import torch
import torch.nn.functional as F
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

from bench.paged_attention_op import paged_gqa_decode_attention


@dataclass
class ActiveBatchContext:
    pool: "PagedKVPool"
    req_ids: list[str]
    prev_lens: list[int]
    new_lens: list[int]
    is_prefill: bool


_ACTIVE_CTX: ActiveBatchContext | None = None


class PagedKVPool:
    """Fixed pre-allocated KV block pool in host RAM with immediate block recycling."""

    def __init__(
        self,
        num_layers: int,
        num_blocks: int,
        num_kv_heads: int,
        block_size: int,
        head_dim: int,
        dtype: torch.dtype = torch.float32,
        device: torch.device | str = "cpu",
    ) -> None:
        self.num_layers = num_layers
        self.num_blocks = num_blocks
        self.num_kv_heads = num_kv_heads
        self.block_size = block_size
        self.head_dim = head_dim
        self.dtype = dtype
        self.device = torch.device(device)

        # Allocated ONCE at startup: reused across all requests with zero reallocation
        shape = (num_layers, num_blocks, num_kv_heads, block_size, head_dim)
        self.k_pool = torch.empty(shape, dtype=dtype, device=self.device)
        self.v_pool = torch.empty(shape, dtype=dtype, device=self.device)

        self.free_blocks: deque[int] = deque(range(num_blocks))
        self.never_used: set[int] = set(range(num_blocks))
        self.block_tables: dict[str, list[int]] = {}
        self.seq_lens: dict[str, int] = {}

        # Pool memory-reuse telemetry
        self.total_allocs: int = 0
        self.total_frees: int = 0
        self.blocks_reused: int = 0
        self.peak_blocks_used: int = 0

    @property
    def pool_bytes(self) -> int:
        return (
            int(self.k_pool.numel()) * int(self.k_pool.element_size())
            + int(self.v_pool.numel()) * int(self.v_pool.element_size())
        )

    @property
    def used_blocks(self) -> int:
        return self.num_blocks - len(self.free_blocks)

    def can_allocate(self, num_tokens: int) -> bool:
        need = (num_tokens + self.block_size - 1) // self.block_size
        return len(self.free_blocks) >= need

    def allocate_request(self, req_id: str, initial_tokens: int) -> None:
        if req_id in self.block_tables:
            raise ValueError(f"request {req_id} already allocated")
        self.block_tables[req_id] = []
        self.seq_lens[req_id] = 0
        self.ensure_capacity(req_id, initial_tokens)

    def ensure_capacity(self, req_id: str, total_tokens: int) -> None:
        table = self.block_tables[req_id]
        need = (total_tokens + self.block_size - 1) // self.block_size
        while len(table) < need:
            if not self.free_blocks:
                raise RuntimeError(
                    f"PagedKVPool exhausted (num_blocks={self.num_blocks}, "
                    f"block_size={self.block_size})"
                )
            pid = self.free_blocks.popleft()
            table.append(pid)
            self.total_allocs += 1
            if pid in self.never_used:
                self.never_used.remove(pid)
            else:
                self.blocks_reused += 1
        self.peak_blocks_used = max(self.peak_blocks_used, self.used_blocks)

    def free_request(self, req_id: str) -> None:
        table = self.block_tables.pop(req_id, None)
        self.seq_lens.pop(req_id, None)
        if not table:
            return
        for pid in table:
            self.free_blocks.append(pid)
            self.total_frees += 1

    def write_layer_kv(
        self,
        layer_idx: int,
        req_ids: list[str],
        prev_lens: list[int],
        k: torch.Tensor,
        v: torch.Tensor,
    ) -> None:
        """Write [B, H_kv, T, D] K/V tensors into each request's physical blocks."""
        bsz, _, seq_t, _ = k.shape
        bs = self.block_size
        k_layer = self.k_pool[layer_idx]
        v_layer = self.v_pool[layer_idx]

        if seq_t == 1:
            # Fast decode path: single slot write per request
            for b, rid in enumerate(req_ids):
                pos = prev_lens[b]
                pid = self.block_tables[rid][pos // bs]
                off = pos % bs
                k_layer[pid, :, off, :] = k[b, :, 0, :]
                v_layer[pid, :, off, :] = v[b, :, 0, :]
        else:
            # Prefill path: slice-copy block-by-block
            for b, rid in enumerate(req_ids):
                pos = prev_lens[b]
                written = 0
                table = self.block_tables[rid]
                while written < seq_t:
                    cur = pos + written
                    pid = table[cur // bs]
                    off = cur % bs
                    take = min(bs - off, seq_t - written)
                    k_layer[pid, :, off : off + take, :] = k[b, :, written : written + take, :]
                    v_layer[pid, :, off : off + take, :] = v[b, :, written : written + take, :]
                    written += take

    def stats(self) -> dict[str, Any]:
        return {
            "num_blocks": self.num_blocks,
            "block_size": self.block_size,
            "pool_mb": round(self.pool_bytes / 1024**2, 3),
            "peak_blocks_used": self.peak_blocks_used,
            "peak_logical_mb": round(
                self.peak_blocks_used * (self.pool_bytes / self.num_blocks) / 1024**2, 3
            ),
            "total_allocs": self.total_allocs,
            "total_frees": self.total_frees,
            "blocks_reused": self.blocks_reused,
            "reuse_ratio": round(self.blocks_reused / max(self.total_allocs, 1), 4),
            "leaked_blocks": self.used_blocks,
        }


class PagedKVCacheAdapter:
    """Minimal cache adapter compatible with transformers 5.x Qwen2Model.forward."""

    def __init__(self, ctx: ActiveBatchContext) -> None:
        self.ctx = ctx

    def get_seq_length(self, layer_idx: int = 0) -> int:
        return max(self.ctx.prev_lens) if self.ctx.prev_lens else 0

    def update(
        self,
        key_states: torch.Tensor,
        value_states: torch.Tensor,
        layer_idx: int,
        kwargs: dict[str, Any] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        self.ctx.pool.write_layer_kv(
            layer_idx=layer_idx,
            req_ids=self.ctx.req_ids,
            prev_lens=self.ctx.prev_lens,
            k=key_states,
            v=value_states,
        )
        return key_states, value_states


def _paged_attention_forward(
    module,
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    attention_mask: torch.Tensor | None,
    scaling: float,
    dropout: float = 0.0,
    **kwargs,
):
    """Transformers ALL_ATTENTION_FUNCTIONS backend backed by our handwritten operator."""
    ctx = _ACTIVE_CTX
    if ctx is None:
        raise RuntimeError("paged_kv attention called outside ActiveBatchContext")

    if ctx.is_prefill:
        # Prefill: causal SDPA over the single prompt's contiguous Q/K/V
        n_q = query.shape[1]
        n_kv = key.shape[1]
        if n_q != n_kv:
            rep = n_q // n_kv
            key_exp = key.repeat_interleave(rep, dim=1)
            val_exp = value.repeat_interleave(rep, dim=1)
        else:
            key_exp, val_exp = key, value
        attn_out = F.scaled_dot_product_attention(
            query, key_exp, val_exp, attn_mask=None, dropout_p=0.0, is_causal=True, scale=scaling
        )
        return attn_out.transpose(1, 2).contiguous(), None

    # Decode (T == 1): call our handwritten online-softmax paged GQA operator
    q_dec = query.squeeze(2)  # [B, H_q, D]
    block_tables = [ctx.pool.block_tables[rid] for rid in ctx.req_ids]
    out = paged_gqa_decode_attention(
        q=q_dec,
        k_pool=ctx.pool.k_pool[module.layer_idx],
        v_pool=ctx.pool.v_pool[module.layer_idx],
        block_tables=block_tables,
        seq_lens=ctx.new_lens,
        scale=scaling,
    )
    # Qwen2Attention expects [B, T=1, H_q, D] before reshape(*input_shape, -1)
    return out.unsqueeze(1), None


def register_paged_attention() -> None:
    ALL_ATTENTION_FUNCTIONS["paged_kv"] = _paged_attention_forward


@dataclass
class ScheduledRequest:
    req_id: str
    prompt_ids: list[int]
    gen_tokens: int
    submit_t: float = 0.0
    admit_t: float = 0.0
    first_token_t: float = 0.0
    step_times: list[float] = field(default_factory=list)
    generated_ids: list[int] = field(default_factory=list)
    cur_len: int = 0
    last_token_id: int = 0


class ContinuousBatchingEngine:
    """Iteration-level continuous batching engine over a shared PagedKVPool.

    - Variable-length prompts are admitted as soon as a batch slot and KV blocks
      are free (no static padding across heterogeneous prompt lengths).
    - Decode batches all currently running requests regardless of their lengths.
    - Finished requests are evicted immediately and their KV blocks returned to
      the pool for reuse on the very next iteration.
    """

    def __init__(
        self,
        model,
        max_batch_size: int = 4,
        block_size: int = 16,
        num_blocks: int | None = None,
    ) -> None:
        register_paged_attention()
        self.model = model
        self.max_batch_size = max_batch_size
        self.block_size = block_size

        cfg = model.config
        num_layers = int(cfg.num_hidden_layers)
        num_kv_heads = int(cfg.num_key_value_heads)
        head_dim = int(getattr(cfg, "head_dim", cfg.hidden_size // cfg.num_attention_heads))
        dtype = next(model.parameters()).dtype
        device = next(model.parameters()).device

        if num_blocks is None:
            # Enough blocks for max_batch_size concurrent sequences up to 512 tokens each
            num_blocks = max_batch_size * (512 // block_size + 2)

        self.pool = PagedKVPool(
            num_layers=num_layers,
            num_blocks=num_blocks,
            num_kv_heads=num_kv_heads,
            block_size=block_size,
            head_dim=head_dim,
            dtype=dtype,
            device=device,
        )

    @torch.inference_mode()
    def _prefill_one(self, req: ScheduledRequest) -> None:
        global _ACTIVE_CTX
        req.admit_t = time.perf_counter()
        plen = len(req.prompt_ids)
        self.pool.allocate_request(req.req_id, plen)

        input_ids = torch.tensor([req.prompt_ids], dtype=torch.long, device=self.pool.device)
        position_ids = torch.arange(plen, dtype=torch.long, device=self.pool.device).unsqueeze(0)
        ctx = ActiveBatchContext(
            pool=self.pool,
            req_ids=[req.req_id],
            prev_lens=[0],
            new_lens=[plen],
            is_prefill=True,
        )
        adapter = PagedKVCacheAdapter(ctx)
        _ACTIVE_CTX = ctx
        try:
            out = self.model(
                input_ids=input_ids,
                attention_mask={"full_attention": None},
                position_ids=position_ids,
                cache=adapter,
                use_cache=True,
            )
        finally:
            _ACTIVE_CTX = None

        next_id = int(out.logits[0, -1, :].argmax(dim=-1).item())
        t_now = time.perf_counter()
        req.cur_len = plen
        self.pool.seq_lens[req.req_id] = plen
        req.last_token_id = next_id
        req.generated_ids.append(next_id)
        req.first_token_t = t_now
        req.step_times.append(t_now)

    @torch.inference_mode()
    def _decode_step(self, running: list[ScheduledRequest]) -> None:
        global _ACTIVE_CTX
        req_ids = [r.req_id for r in running]
        prev_lens = [r.cur_len for r in running]
        new_lens = [l + 1 for l in prev_lens]

        for r, nlen in zip(running, new_lens):
            self.pool.ensure_capacity(r.req_id, nlen)

        input_ids = torch.tensor(
            [[r.last_token_id] for r in running], dtype=torch.long, device=self.pool.device
        )
        position_ids = torch.tensor(
            [[l] for l in prev_lens], dtype=torch.long, device=self.pool.device
        )
        ctx = ActiveBatchContext(
            pool=self.pool,
            req_ids=req_ids,
            prev_lens=prev_lens,
            new_lens=new_lens,
            is_prefill=False,
        )
        adapter = PagedKVCacheAdapter(ctx)
        _ACTIVE_CTX = ctx
        try:
            out = self.model(
                input_ids=input_ids,
                attention_mask={"full_attention": None},
                position_ids=position_ids,
                cache=adapter,
                use_cache=True,
            )
        finally:
            _ACTIVE_CTX = None

        next_ids = out.logits[:, -1, :].argmax(dim=-1).tolist()
        t_now = time.perf_counter()
        for r, nlen, nid in zip(running, new_lens, next_ids):
            r.cur_len = nlen
            self.pool.seq_lens[r.req_id] = nlen
            r.last_token_id = int(nid)
            r.generated_ids.append(int(nid))
            r.step_times.append(t_now)

    def run_workload(
        self,
        prompts: list[tuple[str, list[int], int]],
    ) -> tuple[list[ScheduledRequest], float, dict[str, Any]]:
        """Execute a workload of (req_id, prompt_ids, gen_tokens) under continuous batching.

        All requests enter the waiting queue at t0 (burst arrival, matching
        queued batch=1 sequential execution on the same workload).
        """
        orig_impl = self.model.config._attn_implementation
        self.model.config._attn_implementation = "paged_kv"
        try:
            t_start = time.perf_counter()
            waiting: deque[ScheduledRequest] = deque(
                ScheduledRequest(
                    req_id=rid,
                    prompt_ids=pids,
                    gen_tokens=gtok,
                    submit_t=t_start,
                )
                for rid, pids, gtok in prompts
            )
            running: list[ScheduledRequest] = []
            finished: list[ScheduledRequest] = []

            while waiting or running:
                # 1. Admit waiting requests whenever batch capacity & pool blocks allow
                while waiting and len(running) < self.max_batch_size:
                    nxt = waiting[0]
                    # Reserve blocks for prompt + at least 1 decode token
                    if not self.pool.can_allocate(len(nxt.prompt_ids) + 1):
                        break
                    req = waiting.popleft()
                    self._prefill_one(req)
                    if len(req.generated_ids) >= req.gen_tokens:
                        self.pool.free_request(req.req_id)
                        finished.append(req)
                    else:
                        running.append(req)

                if not running:
                    if waiting:
                        raise RuntimeError("Deadlock: waiting request exceeds total KV pool capacity")
                    break

                # 2. Run one continuous-batched decode iteration across all active requests
                self._decode_step(running)

                # 3. Immediately evict finished requests and recycle their KV blocks
                still_running: list[ScheduledRequest] = []
                for req in running:
                    if len(req.generated_ids) >= req.gen_tokens:
                        self.pool.free_request(req.req_id)
                        finished.append(req)
                    else:
                        still_running.append(req)
                running = still_running

            wall_ms = (time.perf_counter() - t_start) * 1000
            # Restore original order for clean per-request comparison
            order = {rid: i for i, (rid, _, _) in enumerate(prompts)}
            finished.sort(key=lambda r: order[r.req_id])
            return finished, wall_ms, self.pool.stats()
        finally:
            self.model.config._attn_implementation = orig_impl
