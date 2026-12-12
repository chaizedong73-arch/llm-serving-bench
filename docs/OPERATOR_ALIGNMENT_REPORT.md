# 手写算子数值对齐报告（Operator Alignment Report）

- **Run ID**: `op_align_report_t4_20261212T101927Z`（UTC `2026-12-12T10:19:27+00:00`）
- **硬件与运行环境**: `AMD Ryzen 7 8745HS w/ Radeon 780M Graphics`（8P/16L, RAM 15.3 GB, **CPU-only, CUDA=False**）
- **线程限制**: `torch_num_threads=4`（限 4 核，避免 CPU 争用）
- **软件栈**: Python `3.13.9`, PyTorch `2.15.0+cpu`, Transformers `5.27.1`, ONNX Runtime `1.32.0`
- **原始日志**: `logs/op_align_report_t4/report.json`

> **指标口径**：
> - `max_abs_err = max(|op - ref|)`
> - `max_rel_err (|ref|>=1e-2) = max(|op - ref| / |ref|)`（过滤接近 0 的分母奇点）
> - `max_rel_err (raw) = max(|op - ref| / max(|ref|, 1e-6))`（如实保留全元素原始比值）
> - `l2_rel_err = ||op - ref||_2 / ||ref||_2`（全局范数相对误差）

## 一、算子 1：`paged_gqa_decode_attention` vs PyTorch `F.scaled_dot_product_attention`

实现位置：[bench/paged_attention_op.py](../bench/paged_attention_op.py)。手写两阶段 FlashDecoding 风格分块 Online-Softmax GQA Decode Attention（非连续物理 `block_table` 间接寻址、变长尾块掩码、原生 GQA 分组不展开 KV、fp32 累加）。

### 1.1 合成异构长度 + 大 Logit 压力用例（Qwen2.5-0.5B 几何 `H_q=14, H_kv=2, D=64`）

| 用例 | dtype | blk | seq_lens | max_abs_err | max_rel_err (`|ref|>=1e-2`) | max_rel_err (raw) | l2_rel_err | op_ms | ref_ms | 结果 |
|---|---|---:|---|---:|---:|---:|---:|---:|---:|---|
| `qwen05b_fp32_hetero_b4_blk16` | float32 | 16 | `[17, 64, 129, 255]` | `6.557e-07` | `1.880e-05` | `3.780e-04` | `3.086e-07` | 7.021 | 2.243 | √ PASS |
| `qwen05b_fp32_hetero_b4_blk32` | float32 | 32 | `[1, 32, 97, 320]` | `5.364e-07` | `1.185e-05` | `1.442e-03` | `9.133e-08` | 3.950 | 2.826 | √ PASS |
| `qwen05b_fp32_large_logits_blk16` | float32 | 16 | `[48, 192]` | `2.742e-06` | `7.972e-05` | `2.538e-02` | `6.525e-07` | 0.969 | 0.970 | √ PASS |
| `qwen05b_bf16_hetero_b4_blk16` | bfloat16 | 16 | `[17, 64, 129, 255]` | `3.906e-03` | `7.182e-02` | `1.099e+02` | `2.259e-03` | 2.465 | 2.071 | √ PASS |

### 1.2 真实 `Qwen2.5-0.5B-Instruct` 权重前向激活对齐（Layer 0 / 12 / 23，post-RoPE Q/K/V，prompt=128）

| 用例 | Layer | dtype | blk | seq_len | max_abs_err | max_rel_err (`|ref|>=1e-2`) | max_rel_err (raw) | l2_rel_err | 结果 |
|---|---:|---|---:|---:|---:|---:|---:|---:|---|
| `real_qwen05b_layer00_float32_p128_blk16` | 0 | float32 | 16 | 128 | `1.424e-06` | `1.493e-05` | `1.693e-02` | `7.422e-06` | √ PASS |
| `real_qwen05b_layer12_float32_p128_blk16` | 12 | float32 | 16 | 128 | `1.311e-06` | `2.211e-05` | `8.194e-04` | `4.373e-07` | √ PASS |
| `real_qwen05b_layer23_float32_p128_blk16` | 23 | float32 | 16 | 128 | `1.192e-06` | `2.546e-05` | `2.991e-03` | `2.178e-07` | √ PASS |
| `real_qwen05b_layer00_bfloat16_p128_blk16` | 0 | bfloat16 | 16 | 128 | `4.883e-04` | `7.092e-03` | `9.239e-02` | `1.520e-03` | √ PASS |
| `real_qwen05b_layer12_bfloat16_p128_blk16` | 12 | bfloat16 | 16 | 128 | `7.812e-03` | `2.326e-02` | `2.011e-01` | `1.497e-03` | √ PASS |
| `real_qwen05b_layer23_bfloat16_p128_blk16` | 23 | bfloat16 | 16 | 128 | `7.812e-03` | `2.745e-02` | `7.326e-01` | `9.157e-04` | √ PASS |

## 二、算子 2：`handwritten_rmsnorm` vs `Qwen2RMSNorm`（真实模型权重）

实现位置：[bench/rmsnorm_op.py](../bench/rmsnorm_op.py)。显式 fp32 方差均值 + `rsqrt` + 原精度回转与权重缩放，直接对齐 `Qwen2.5-0.5B-Instruct` 真实 `input_layernorm`、`post_attention_layernorm` 与 `final_norm` 权重。

| 用例 | dtype | shape | scale | max_abs_err | max_rel_err (`|ref|>=1e-2`) | l2_rel_err | op_ms | ref_ms | 结果 |
|---|---|---|---:|---:|---:|---:|---:|---:|---|
| `rmsnorm_layer00_input_ln_prefill_b1_s128_float32` | float32 | `[1, 128, 896]` | 1 | `0.000e+00` | `0.000e+00` | `0.000e+00` | 0.2626 | 0.1595 | √ PASS |
| `rmsnorm_layer00_input_ln_decode_b4_s1_float32` | float32 | `[4, 1, 896]` | 1 | `0.000e+00` | `0.000e+00` | `0.000e+00` | 0.0435 | 0.0506 | √ PASS |
| `rmsnorm_layer12_post_attn_ln_prefill_b1_s128_float32` | float32 | `[1, 128, 896]` | 1 | `0.000e+00` | `0.000e+00` | `0.000e+00` | 0.1237 | 0.0995 | √ PASS |
| `rmsnorm_layer12_post_attn_ln_decode_b4_s1_float32` | float32 | `[4, 1, 896]` | 1 | `0.000e+00` | `0.000e+00` | `0.000e+00` | 0.0319 | 0.0417 | √ PASS |
| `rmsnorm_layer23_input_ln_prefill_b1_s128_float32` | float32 | `[1, 128, 896]` | 1 | `0.000e+00` | `0.000e+00` | `0.000e+00` | 0.1176 | 0.1365 | √ PASS |
| `rmsnorm_layer23_input_ln_decode_b4_s1_float32` | float32 | `[4, 1, 896]` | 1 | `0.000e+00` | `0.000e+00` | `0.000e+00` | 0.0442 | 0.0504 | √ PASS |
| `rmsnorm_final_norm_prefill_b1_s128_float32` | float32 | `[1, 128, 896]` | 1 | `0.000e+00` | `0.000e+00` | `0.000e+00` | 0.1185 | 0.1134 | √ PASS |
| `rmsnorm_final_norm_decode_b4_s1_float32` | float32 | `[4, 1, 896]` | 1 | `0.000e+00` | `0.000e+00` | `0.000e+00` | 0.0352 | 0.0528 | √ PASS |
| `rmsnorm_final_norm_extreme_scale_1e3_float32` | float32 | `[2, 16, 896]` | 1000 | `0.000e+00` | `0.000e+00` | `0.000e+00` | 0.1141 | 0.1062 | √ PASS |
| `rmsnorm_layer00_input_ln_prefill_b1_s128_bfloat16` | bfloat16 | `[1, 128, 896]` | 1 | `0.000e+00` | `0.000e+00` | `0.000e+00` | 0.2644 | 0.2479 | √ PASS |
| `rmsnorm_layer00_input_ln_decode_b4_s1_bfloat16` | bfloat16 | `[4, 1, 896]` | 1 | `0.000e+00` | `0.000e+00` | `0.000e+00` | 0.0453 | 0.0575 | √ PASS |
| `rmsnorm_layer12_post_attn_ln_prefill_b1_s128_bfloat16` | bfloat16 | `[1, 128, 896]` | 1 | `0.000e+00` | `0.000e+00` | `0.000e+00` | 1.2550 | 0.2203 | √ PASS |
| `rmsnorm_layer12_post_attn_ln_decode_b4_s1_bfloat16` | bfloat16 | `[4, 1, 896]` | 1 | `0.000e+00` | `0.000e+00` | `0.000e+00` | 0.0566 | 0.0776 | √ PASS |
| `rmsnorm_layer23_input_ln_prefill_b1_s128_bfloat16` | bfloat16 | `[1, 128, 896]` | 1 | `0.000e+00` | `0.000e+00` | `0.000e+00` | 0.1807 | 0.1920 | √ PASS |
| `rmsnorm_layer23_input_ln_decode_b4_s1_bfloat16` | bfloat16 | `[4, 1, 896]` | 1 | `0.000e+00` | `0.000e+00` | `0.000e+00` | 0.0543 | 0.0993 | √ PASS |
| `rmsnorm_final_norm_prefill_b1_s128_bfloat16` | bfloat16 | `[1, 128, 896]` | 1 | `0.000e+00` | `0.000e+00` | `0.000e+00` | 0.1451 | 0.2447 | √ PASS |
| `rmsnorm_final_norm_decode_b4_s1_bfloat16` | bfloat16 | `[4, 1, 896]` | 1 | `0.000e+00` | `0.000e+00` | `0.000e+00` | 0.0661 | 0.0800 | √ PASS |
| `rmsnorm_final_norm_extreme_scale_1e3_bfloat16` | bfloat16 | `[2, 16, 896]` | 1000 | `0.000e+00` | `0.000e+00` | `0.000e+00` | 0.1110 | 0.1703 | √ PASS |

## 三、CPU-only 局限声明

- 本机无 NVIDIA GPU，以上两项算子均在 CPU 上完成数值等价验证（PyTorch CPU + oneDNN/MKLDNN，限 4 核）；
- Paged Attention 在 CPU 上验证的是**分块表间接寻址 + 变长尾块掩码 + 两阶段 Online-Softmax 数值稳定性**，以及在调度器中带来的**宿主机内存复用（固定 KV Block Pool 回收复用）**，**并非** GPU 显存碎片消除或 TensorCore/Triton Kernel 带宽极限；
- 若后续需证明 GPU Kernel 加速（Triton / CUDA），必须在 Colab T4 等真实 NVIDIA GPU 上独立采集并单独标注硬件口径。
