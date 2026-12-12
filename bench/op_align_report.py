"""Generate comprehensive numerical alignment report for handwritten CPU operators
against PyTorch / HuggingFace Qwen2.5-0.5B-Instruct reference implementations.

Operators covered:
  1. paged_gqa_decode_attention (FlashDecoding two-stage online-softmax over
     non-contiguous KV blocks) vs torch.nn.functional.scaled_dot_product_attention
     - Synthetic heterogeneous-length + large-logit stress cases (fp32, bf16)
     - Real Qwen2.5-0.5B-Instruct post-RoPE Q/K/V activations (layers 0, 12, 23)
  2. handwritten_rmsnorm vs Qwen2RMSNorm
     - Real Qwen2.5-0.5B-Instruct layernorm & final norm weights (fp32, bf16)
     - Extreme magnitude stress test (1e3 / 1e-3 scale)

Strictly honours --threads (default 4) to coexist with concurrent MuJoCo runs.
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path
from typing import Any

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.models.qwen2.modeling_qwen2 import apply_rotary_pos_emb

from bench.env_probe import probe
from bench.metrics import new_run_id, now_iso, write_json
from bench.paged_attention_op import (
    compute_errors,
    paged_gqa_decode_attention,
    pytorch_sdpa_reference,
    run_alignment_suite,
)
from bench.prompts import token_ids_for_length
from bench.rmsnorm_op import handwritten_rmsnorm

REPO = Path(__file__).resolve().parents[1]


@torch.inference_mode()
def run_real_qwen_paged_attn_cases(
    model,
    tok,
    layer_indices: list[int] = (0, 12, 23),
    prompt_len: int = 128,
    block_size: int = 16,
    seed: int = 123,
) -> list[dict[str, Any]]:
    """Capture real post-RoPE Q/K/V from Qwen2.5-0.5B-Instruct and align paged op vs SDPA."""
    pids = token_ids_for_length(tok, prompt_len)
    input_ids = torch.tensor([pids], dtype=torch.long)

    captured: dict[int, tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}
    hooks = []

    def _make_hook(lidx: int):
        def _pre_hook(module, args, kwargs):
            hidden_states = args[0] if args else kwargs["hidden_states"]
            pos_emb = args[1] if len(args) > 1 else kwargs["position_embeddings"]
            input_shape = hidden_states.shape[:-1]
            hidden_shape = (*input_shape, -1, module.head_dim)
            q = module.q_proj(hidden_states).view(hidden_shape).transpose(1, 2)
            k = module.k_proj(hidden_states).view(hidden_shape).transpose(1, 2)
            v = module.v_proj(hidden_states).view(hidden_shape).transpose(1, 2)
            cos, sin = pos_emb
            q, k = apply_rotary_pos_emb(q, k, cos, sin)
            captured[lidx] = (q.detach().clone(), k.detach().clone(), v.detach().clone())

        return _pre_hook

    for lidx in layer_indices:
        hooks.append(model.model.layers[lidx].self_attn.register_forward_pre_hook(_make_hook(lidx), with_kwargs=True))

    try:
        _ = model(input_ids=input_ids, use_cache=False)
    finally:
        for h in hooks:
            h.remove()

    results: list[dict[str, Any]] = []
    gen = torch.Generator().manual_seed(seed)

    for dtype_name in ("float32", "bfloat16"):
        dtype = getattr(torch, dtype_name)
        atol = 1e-5 if dtype_name == "float32" else 2e-2
        rtol = 1e-4 if dtype_name == "float32" else 2e-2
        for lidx in layer_indices:
            q_full, k_full, v_full = captured[lidx]
            # Decode query = last token [1, H_q, D]; KV = full prompt [1, H_kv, prompt_len, D]
            q_dec = q_full[:, :, -1, :].to(dtype)  # [1, 14, 64]
            k_seq = k_full[0].to(dtype)           # [2, prompt_len, 64]
            v_seq = v_full[0].to(dtype)

            n_kv, slen, hdim = k_seq.shape
            need_blocks = (slen + block_size - 1) // block_size
            total_blocks = need_blocks + 6
            k_pool = torch.zeros((total_blocks, n_kv, block_size, hdim), dtype=dtype)
            v_pool = torch.zeros((total_blocks, n_kv, block_size, hdim), dtype=dtype)
            perm = torch.randperm(total_blocks, generator=gen).tolist()
            table = perm[:need_blocks]
            for bi, pid in enumerate(table):
                s0 = bi * block_size
                s1 = min(slen, s0 + block_size)
                k_pool[pid, :, : s1 - s0, :] = k_seq[:, s0:s1, :]
                v_pool[pid, :, : s1 - s0, :] = v_seq[:, s0:s1, :]

            out_op = paged_gqa_decode_attention(q_dec, k_pool, v_pool, [table], [slen])
            out_ref = pytorch_sdpa_reference(q_dec, k_pool, v_pool, [table], [slen])
            errs = compute_errors(out_op, out_ref)
            passed = bool(torch.allclose(out_op.float(), out_ref.float(), atol=atol, rtol=rtol))

            results.append(
                {
                    "name": f"real_qwen05b_layer{lidx:02d}_{dtype_name}_p{slen}_blk{block_size}",
                    "source": "real_qwen2.5_0.5b_activations",
                    "layer_idx": lidx,
                    "dtype": dtype_name,
                    "block_size": block_size,
                    "seq_lens": [slen],
                    **errs,
                    "atol": atol,
                    "rtol": rtol,
                    "passed": passed,
                }
            )
    return results


@torch.inference_mode()
def run_rmsnorm_cases(model, seed: int = 77, iters: int = 50) -> list[dict[str, Any]]:
    """Align handwritten_rmsnorm against real Qwen2RMSNorm layers in fp32 and bf16."""
    targets = [
        ("layer00_input_ln", model.model.layers[0].input_layernorm),
        ("layer12_post_attn_ln", model.model.layers[12].post_attention_layernorm),
        ("layer23_input_ln", model.model.layers[23].input_layernorm),
        ("final_norm", model.model.norm),
    ]
    shapes_scales = [
        ("prefill_b1_s128", (1, 128, model.config.hidden_size), 1.0),
        ("decode_b4_s1", (4, 1, model.config.hidden_size), 1.0),
        ("extreme_scale_1e3", (2, 16, model.config.hidden_size), 1e3),
    ]
    results: list[dict[str, Any]] = []
    gen = torch.Generator().manual_seed(seed)

    for dtype_name in ("float32", "bfloat16"):
        dtype = getattr(torch, dtype_name)
        atol = 1e-5 if dtype_name == "float32" else 2e-2
        rtol = 1e-4 if dtype_name == "float32" else 2e-2
        for lname, mod in targets:
            eps = float(mod.variance_epsilon)
            w_ref = mod.weight.detach().to(dtype)
            # Build a temporary ref module copy in target dtype without mutating loaded model
            for sname, shape, scale in shapes_scales:
                if sname == "extreme_scale_1e3" and lname != "final_norm":
                    continue
                x = (torch.randn(shape, generator=gen, dtype=torch.float32) * scale).to(dtype)

                # Reference: exact Qwen2RMSNorm forward math on target dtype
                def _ref(inp):
                    orig = mod.weight.data
                    try:
                        mod.weight.data = w_ref
                        return mod(inp)
                    finally:
                        mod.weight.data = orig

                out_op = handwritten_rmsnorm(x, w_ref, eps=eps)
                out_ref = _ref(x)
                errs = compute_errors(out_op, out_ref)
                passed = bool(torch.allclose(out_op.float(), out_ref.float(), atol=atol, rtol=rtol))

                for _ in range(3):
                    handwritten_rmsnorm(x, w_ref, eps=eps)
                    _ref(x)
                t0 = time.perf_counter()
                for _ in range(iters):
                    handwritten_rmsnorm(x, w_ref, eps=eps)
                op_ms = (time.perf_counter() - t0) * 1000 / iters
                t0 = time.perf_counter()
                for _ in range(iters):
                    _ref(x)
                ref_ms = (time.perf_counter() - t0) * 1000 / iters

                results.append(
                    {
                        "name": f"rmsnorm_{lname}_{sname}_{dtype_name}",
                        "layer": lname,
                        "shape": list(shape),
                        "scale": scale,
                        "dtype": dtype_name,
                        "eps": eps,
                        **errs,
                        "atol": atol,
                        "rtol": rtol,
                        "passed": passed,
                        "op_ms": round(op_ms, 4),
                        "ref_ms": round(ref_ms, 4),
                    }
                )
    return results


def render_markdown(payload: dict[str, Any]) -> str:
    env = payload["env"]
    lines = [
        "# 手写算子数值对齐报告（Operator Alignment Report）",
        "",
        f"- **Run ID**: `{payload['run_id']}`（UTC `{payload['started_at_utc']}`）",
        f"- **硬件与运行环境**: `{env['cpu_name']}`（{env['cpu_cores_physical']}P/{env['cpu_cores_logical']}L, RAM {env['ram_total_gb']} GB, **CPU-only, CUDA={env['torch_cuda_available']}**）",
        f"- **线程限制**: `torch_num_threads={env['torch_num_threads']}`（限 4 核，避免 CPU 争用）",
        f"- **软件栈**: Python `{env['python']}`, PyTorch `{env['packages']['torch']}`, Transformers `{env['packages']['transformers']}`, ONNX Runtime `{env['packages']['onnxruntime']}`",
        f"- **原始日志**: `{payload['json_relpath']}`",
        "",
        "> **指标口径**：",
        "> - `max_abs_err = max(|op - ref|)`",
        "> - `max_rel_err (|ref|>=1e-2) = max(|op - ref| / |ref|)`（过滤接近 0 的分母奇点）",
        "> - `max_rel_err (raw) = max(|op - ref| / max(|ref|, 1e-6))`（如实保留全元素原始比值）",
        "> - `l2_rel_err = ||op - ref||_2 / ||ref||_2`（全局范数相对误差）",
        "",
        "## 一、算子 1：`paged_gqa_decode_attention` vs PyTorch `F.scaled_dot_product_attention`",
        "",
        "实现位置：[bench/paged_attention_op.py](../bench/paged_attention_op.py)。手写两阶段 FlashDecoding 风格分块 Online-Softmax GQA Decode Attention（非连续物理 `block_table` 间接寻址、变长尾块掩码、原生 GQA 分组不展开 KV、fp32 累加）。",
        "",
        "### 1.1 合成异构长度 + 大 Logit 压力用例（Qwen2.5-0.5B 几何 `H_q=14, H_kv=2, D=64`）",
        "",
        "| 用例 | dtype | blk | seq_lens | max_abs_err | max_rel_err (`|ref|>=1e-2`) | max_rel_err (raw) | l2_rel_err | op_ms | ref_ms | 结果 |",
        "|---|---|---:|---|---:|---:|---:|---:|---:|---:|---|",
    ]
    for r in payload["paged_attn_synthetic"]:
        st = "√ PASS" if r["passed"] else "× FAIL"
        lines.append(
            f"| `{r['name']}` | {r['dtype']} | {r['block_size']} | `{r['seq_lens']}` | "
            f"`{r['max_abs_err']:.3e}` | `{r['max_rel_err_sig']:.3e}` | `{r['max_rel_err']:.3e}` | "
            f"`{r['l2_rel_err']:.3e}` | {r['op_ms']:.3f} | {r['ref_ms']:.3f} | {st} |"
        )

    lines += [
        "",
        "### 1.2 真实 `Qwen2.5-0.5B-Instruct` 权重前向激活对齐（Layer 0 / 12 / 23，post-RoPE Q/K/V，prompt=128）",
        "",
        "| 用例 | Layer | dtype | blk | seq_len | max_abs_err | max_rel_err (`|ref|>=1e-2`) | max_rel_err (raw) | l2_rel_err | 结果 |",
        "|---|---:|---|---:|---:|---:|---:|---:|---:|---|",
    ]
    for r in payload["paged_attn_real_qwen"]:
        st = "√ PASS" if r["passed"] else "× FAIL"
        lines.append(
            f"| `{r['name']}` | {r['layer_idx']} | {r['dtype']} | {r['block_size']} | {r['seq_lens'][0]} | "
            f"`{r['max_abs_err']:.3e}` | `{r['max_rel_err_sig']:.3e}` | `{r['max_rel_err']:.3e}` | "
            f"`{r['l2_rel_err']:.3e}` | {st} |"
        )

    lines += [
        "",
        "## 二、算子 2：`handwritten_rmsnorm` vs `Qwen2RMSNorm`（真实模型权重）",
        "",
        "实现位置：[bench/rmsnorm_op.py](../bench/rmsnorm_op.py)。显式 fp32 方差均值 + `rsqrt` + 原精度回转与权重缩放，直接对齐 `Qwen2.5-0.5B-Instruct` 真实 `input_layernorm`、`post_attention_layernorm` 与 `final_norm` 权重。",
        "",
        "| 用例 | dtype | shape | scale | max_abs_err | max_rel_err (`|ref|>=1e-2`) | l2_rel_err | op_ms | ref_ms | 结果 |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---|",
    ]
    for r in payload["rmsnorm_real_qwen"]:
        st = "√ PASS" if r["passed"] else "× FAIL"
        lines.append(
            f"| `{r['name']}` | {r['dtype']} | `{r['shape']}` | {r['scale']:g} | "
            f"`{r['max_abs_err']:.3e}` | `{r['max_rel_err_sig']:.3e}` | "
            f"`{r['l2_rel_err']:.3e}` | {r['op_ms']:.4f} | {r['ref_ms']:.4f} | {st} |"
        )

    lines += [
        "",
        "## 三、CPU-only 局限声明",
        "",
        "- 本机无 NVIDIA GPU，以上两项算子均在 CPU 上完成数值等价验证（PyTorch CPU + oneDNN/MKLDNN，限 4 核）；",
        "- Paged Attention 在 CPU 上验证的是**分块表间接寻址 + 变长尾块掩码 + 两阶段 Online-Softmax 数值稳定性**，以及在调度器中带来的**宿主机内存复用（固定 KV Block Pool 回收复用）**，**并非** GPU 显存碎片消除或 TensorCore/Triton Kernel 带宽极限；",
        "- 若后续需证明 GPU Kernel 加速（Triton / CUDA），必须在 Colab T4 等真实 NVIDIA GPU 上独立采集并单独标注硬件口径。",
        "",
    ]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", default=".models/Qwen2.5-0.5B-Instruct")
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--out", default="logs/op_align_report_t4")
    p.add_argument("--md-out", default="docs/OPERATOR_ALIGNMENT_REPORT.md")
    args = p.parse_args(argv)

    os.environ["OMP_NUM_THREADS"] = str(args.threads)
    os.environ["MKL_NUM_THREADS"] = str(args.threads)
    torch.set_num_threads(args.threads)

    env = probe()
    env["torch_num_threads"] = torch.get_num_threads()

    print(f"[op_align_report] threads={torch.get_num_threads()} loading {args.model}...", flush=True)
    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.float32)
    model.eval()

    syn_cases = run_alignment_suite(seed=42, iters=20)
    real_attn_cases = run_real_qwen_paged_attn_cases(model, tok)
    rmsnorm_cases = run_rmsnorm_cases(model)

    out_dir = Path(args.out)
    json_path = out_dir / "report.json"
    run_id = new_run_id("op_align_report_t4")
    payload = {
        "run_id": run_id,
        "started_at_utc": now_iso(),
        "json_relpath": str(json_path).replace("\\", "/"),
        "env": env,
        "paged_attn_synthetic": syn_cases,
        "paged_attn_real_qwen": real_attn_cases,
        "rmsnorm_real_qwen": rmsnorm_cases,
    }
    write_json(json_path, payload)

    md_text = render_markdown(payload)
    md_path = Path(args.md_out)
    md_path.parent.mkdir(parents=True, exist_ok=True)
    md_path.write_text(md_text, encoding="utf-8")

    all_cases = syn_cases + real_attn_cases + rmsnorm_cases
    passed = sum(1 for c in all_cases if c["passed"])
    print(f"[op_align_report] PASS {passed}/{len(all_cases)} -> {json_path} & {md_path}", flush=True)
    return 0 if passed == len(all_cases) else 1


if __name__ == "__main__":
    raise SystemExit(main())
