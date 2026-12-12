"""Handwritten Paged GQA Decode Attention operator (online-softmax over KV blocks)
and numerical alignment harness against PyTorch scaled_dot_product_attention.

CPU-only implementation: demonstrates block-table indirect addressing, GQA head
grouping without KV materialization, and numerically stable online softmax across
variable-length paged KV blocks. CUDA/Triton port is deferred to optional Colab T4.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

from bench.env_probe import probe
from bench.metrics import new_run_id, now_iso, write_json

REPO = Path(__file__).resolve().parents[1]


def paged_gqa_decode_attention(
    q: torch.Tensor,
    k_pool: torch.Tensor,
    v_pool: torch.Tensor,
    block_tables: list[list[int]],
    seq_lens: list[int],
    scale: float | None = None,
) -> torch.Tensor:
    """Handwritten single-token decode attention over a shared paged KV block pool.

    Args:
        q:            [B, H_q, D] query tensor for the current decode token.
        k_pool:       [num_blocks, H_kv, block_size, D] pre-allocated key block pool.
        v_pool:       [num_blocks, H_kv, block_size, D] pre-allocated value block pool.
        block_tables: length-B list of physical block id lists per sequence.
        seq_lens:     length-B list of valid KV lengths (including current token).
        scale:        attention scaling factor (default 1 / sqrt(D)).

    Returns:
        out: [B, H_q, D] tensor in q.dtype.
    """
    bsz, n_q_heads, head_dim = q.shape
    _, n_kv_heads, block_size, pool_dim = k_pool.shape
    if pool_dim != head_dim:
        raise ValueError(f"head_dim mismatch: q={head_dim}, pool={pool_dim}")
    if n_q_heads % n_kv_heads != 0:
        raise ValueError(f"H_q ({n_q_heads}) must be divisible by H_kv ({n_kv_heads})")
    if len(block_tables) != bsz or len(seq_lens) != bsz:
        raise ValueError("block_tables and seq_lens must match batch size")

    group_size = n_q_heads // n_kv_heads
    inv_scale = (1.0 / math.sqrt(head_dim)) if scale is None else float(scale)
    out = torch.empty((bsz, n_q_heads, head_dim), dtype=q.dtype, device=q.device)

    for b in range(bsz):
        slen = int(seq_lens[b])
        if slen <= 0:
            raise ValueError(f"seq_len must be positive, got {slen}")
        blocks = block_tables[b]
        need_blocks = (slen + block_size - 1) // block_size
        if len(blocks) < need_blocks:
            raise ValueError(f"seq {b} needs {need_blocks} blocks, got {len(blocks)}")

        # [H_kv, G, D] in fp32 for FlashDecoding-style block-wise online-softmax
        q_b = q[b].view(n_kv_heads, group_size, head_dim).float()
        phys_ids = blocks[:need_blocks]
        # Gather physical blocks in one indexed op: [N_blk, H_kv, block_size, D]
        k_blks = k_pool[phys_ids].float()
        v_blks = v_pool[phys_ids].float()

        # Block-wise scaled scores: [N_blk, H_kv, G, block_size]
        scores = torch.matmul(q_b.unsqueeze(0), k_blks.transpose(-1, -2)) * inv_scale

        # Mask invalid tail slots in the final partially filled block
        tail_valid = slen - (need_blocks - 1) * block_size
        if tail_valid < block_size:
            scores[-1, :, :, tail_valid:] = -float("inf")

        # FlashDecoding two-stage online-softmax reduction across blocks:
        #   Stage 1: per-block local max, local exp sum, local weighted V
        blk_max = scores.max(dim=-1, keepdim=True).values          # [N_blk, H_kv, G, 1]
        blk_exp = torch.exp(scores - blk_max)                      # [N_blk, H_kv, G, block_size]
        blk_l = blk_exp.sum(dim=-1, keepdim=True)                  # [N_blk, H_kv, G, 1]
        blk_o = torch.matmul(blk_exp, v_blks)                      # [N_blk, H_kv, G, D]

        #   Stage 2: rescale across blocks using global max (exact online-softmax combine)
        global_max = blk_max.max(dim=0).values                     # [H_kv, G, 1]
        rescale = torch.exp(blk_max - global_max.unsqueeze(0))     # [N_blk, H_kv, G, 1]
        total_l = (blk_l * rescale).sum(dim=0)                     # [H_kv, G, 1]
        total_o = (blk_o * rescale).sum(dim=0)                     # [H_kv, G, D]

        out[b] = (total_o / total_l).view(n_q_heads, head_dim).to(q.dtype)

    return out


def pytorch_sdpa_reference(
    q: torch.Tensor,
    k_pool: torch.Tensor,
    v_pool: torch.Tensor,
    block_tables: list[list[int]],
    seq_lens: list[int],
    scale: float | None = None,
) -> torch.Tensor:
    """Reference implementation using contiguous gather + PyTorch F.scaled_dot_product_attention."""
    bsz, n_q_heads, head_dim = q.shape
    _, n_kv_heads, block_size, _ = k_pool.shape
    group_size = n_q_heads // n_kv_heads
    outs = []
    for b in range(bsz):
        slen = int(seq_lens[b])
        need_blocks = (slen + block_size - 1) // block_size
        k_chunks = []
        v_chunks = []
        rem = slen
        for blk_idx in range(need_blocks):
            valid = block_size if rem >= block_size else rem
            rem -= valid
            pid = block_tables[b][blk_idx]
            k_chunks.append(k_pool[pid, :, :valid, :])
            v_chunks.append(v_pool[pid, :, :valid, :])
        k_cat = torch.cat(k_chunks, dim=1)  # [H_kv, slen, D]
        v_cat = torch.cat(v_chunks, dim=1)
        if group_size > 1:
            k_cat = k_cat.repeat_interleave(group_size, dim=0)
            v_cat = v_cat.repeat_interleave(group_size, dim=0)
        q_b = q[b].unsqueeze(0).unsqueeze(2)  # [1, H_q, 1, D]
        k_b = k_cat.unsqueeze(0)              # [1, H_q, slen, D]
        v_b = v_cat.unsqueeze(0)
        res = F.scaled_dot_product_attention(q_b, k_b, v_b, scale=scale, is_causal=False)
        outs.append(res.squeeze(0).squeeze(1))
    return torch.stack(outs, dim=0)


def compute_errors(actual: torch.Tensor, ref: torch.Tensor, sig_thresh: float = 1e-2) -> dict[str, float]:
    a = actual.float()
    r = ref.float()
    diff = (a - r).abs()
    max_abs = float(diff.max().item())
    mean_abs = float(diff.mean().item())
    denom = r.abs().clamp_min(1e-6)
    max_rel = float((diff / denom).max().item())
    sig_mask = r.abs() >= sig_thresh
    if bool(sig_mask.any()):
        max_rel_sig = float((diff[sig_mask] / r.abs()[sig_mask]).max().item())
    else:
        max_rel_sig = 0.0
    l2_rel = float(torch.linalg.vector_norm(diff).item() / max(torch.linalg.vector_norm(r).item(), 1e-12))
    return {
        "max_abs_err": max_abs,
        "mean_abs_err": mean_abs,
        "max_rel_err": max_rel,
        "max_rel_err_sig": max_rel_sig,
        "l2_rel_err": l2_rel,
    }


def run_alignment_suite(seed: int = 42, iters: int = 20) -> list[dict[str, Any]]:
    """Run alignment across Qwen2.5-0.5B head geometry (H_q=14, H_kv=2, D=64)."""
    cases = [
        {"name": "qwen05b_fp32_hetero_b4_blk16", "dtype": "float32", "h_q": 14, "h_kv": 2, "d": 64, "block_size": 16, "seq_lens": [17, 64, 129, 255], "scale_mult": 1.0},
        {"name": "qwen05b_fp32_hetero_b4_blk32", "dtype": "float32", "h_q": 14, "h_kv": 2, "d": 64, "block_size": 32, "seq_lens": [1, 32, 97, 320], "scale_mult": 1.0},
        {"name": "qwen05b_fp32_large_logits_blk16", "dtype": "float32", "h_q": 14, "h_kv": 2, "d": 64, "block_size": 16, "seq_lens": [48, 192], "scale_mult": 8.0},
        {"name": "qwen05b_bf16_hetero_b4_blk16", "dtype": "bfloat16", "h_q": 14, "h_kv": 2, "d": 64, "block_size": 16, "seq_lens": [17, 64, 129, 255], "scale_mult": 1.0},
    ]

    results: list[dict[str, Any]] = []
    for idx, c in enumerate(cases):
        gen = torch.Generator().manual_seed(seed + idx)
        dtype = getattr(torch, c["dtype"])
        bsz = len(c["seq_lens"])
        block_size = c["block_size"]
        blocks_per_seq = [(s + block_size - 1) // block_size for s in c["seq_lens"]]
        total_blocks = sum(blocks_per_seq) + 8  # extra slack blocks to test non-contiguous allocation

        q = torch.randn((bsz, c["h_q"], c["d"]), generator=gen, dtype=torch.float32) * c["scale_mult"]
        k_pool = torch.randn((total_blocks, c["h_kv"], block_size, c["d"]), generator=gen, dtype=torch.float32)
        v_pool = torch.randn((total_blocks, c["h_kv"], block_size, c["d"]), generator=gen, dtype=torch.float32)
        q = q.to(dtype)
        k_pool = k_pool.to(dtype)
        v_pool = v_pool.to(dtype)

        # Permute physical block ids so every sequence spans non-contiguous blocks
        perm = torch.randperm(total_blocks, generator=gen).tolist()
        cursor = 0
        block_tables: list[list[int]] = []
        for nb in blocks_per_seq:
            block_tables.append(perm[cursor : cursor + nb])
            cursor += nb

        with torch.inference_mode():
            out_op = paged_gqa_decode_attention(q, k_pool, v_pool, block_tables, c["seq_lens"])
            out_ref = pytorch_sdpa_reference(q, k_pool, v_pool, block_tables, c["seq_lens"])
            errs = compute_errors(out_op, out_ref)

            # Warmup + micro-timing
            for _ in range(3):
                paged_gqa_decode_attention(q, k_pool, v_pool, block_tables, c["seq_lens"])
                pytorch_sdpa_reference(q, k_pool, v_pool, block_tables, c["seq_lens"])

            t0 = time.perf_counter()
            for _ in range(iters):
                paged_gqa_decode_attention(q, k_pool, v_pool, block_tables, c["seq_lens"])
            op_ms = (time.perf_counter() - t0) * 1000 / iters

            t0 = time.perf_counter()
            for _ in range(iters):
                pytorch_sdpa_reference(q, k_pool, v_pool, block_tables, c["seq_lens"])
            ref_ms = (time.perf_counter() - t0) * 1000 / iters

        atol = 1e-5 if c["dtype"] == "float32" else 2e-2
        rtol = 1e-4 if c["dtype"] == "float32" else 2e-2
        passed = bool(torch.allclose(out_op.float(), out_ref.float(), atol=atol, rtol=rtol))

        results.append(
            {
                **c,
                **errs,
                "atol": atol,
                "rtol": rtol,
                "passed": passed,
                "op_ms": round(op_ms, 4),
                "ref_ms": round(ref_ms, 4),
            }
        )
    return results


def main(argv: list[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--iters", type=int, default=20)
    p.add_argument("--out", default="")
    args = p.parse_args(argv)

    env = probe()
    cases = run_alignment_suite(seed=args.seed, iters=args.iters)
    run_id = new_run_id("op_align")
    out_dir = Path(args.out) if args.out else REPO / "logs" / run_id
    payload = {
        "run_id": run_id,
        "started_at_utc": now_iso(),
        "operator": "paged_gqa_decode_attention (online-softmax over non-contiguous KV blocks)",
        "reference": "torch.nn.functional.scaled_dot_product_attention (contiguous gather)",
        "env": env,
        "cases": cases,
    }
    write_json(out_dir / "align.json", payload)

    print("| case | dtype | blk | seq_lens | max_abs_err | max_rel_err | l2_rel_err | op_ms | ref_ms | pass |")
    print("|---|---|---|---|---|---|---|---|---|---|")
    for r in cases:
        status = "PASS" if r["passed"] else "FAIL"
        print(
            f"| {r['name']} | {r['dtype']} | {r['block_size']} | {r['seq_lens']} | "
            f"{r['max_abs_err']:.3e} | {r['max_rel_err']:.3e} | {r['l2_rel_err']:.3e} | "
            f"{r['op_ms']:.3f} | {r['ref_ms']:.3f} | {status} |"
        )
    print(f"\nwrote {out_dir / 'align.json'}")
    return 0 if all(r["passed"] for r in cases) else 1


if __name__ == "__main__":
    raise SystemExit(main())
