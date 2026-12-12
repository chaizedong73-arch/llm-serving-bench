# Case Study: Building a Reproducible CPU-Only LLM Serving Benchmark with Paged KV, Admission Control & Runtime Selection Boundaries

> **Repository**: `https://github.com/chaizedong73-arch/llm-serving-bench` ｜ **Hardware**: `AMD Ryzen 7 8745HS` (8P/16L, 15.3 GB RAM, **CPU-only, no NVIDIA GPU**, benchmarked under 4-core cap) ｜ **CI**: GitHub Actions `pytest (15) + <60s smoke (71s) + Docker container smoke (92s)`

---

## 1. Problem: Why Naive LLM Serving Collapses Under Concurrency on Edge CPUs

When serving small LLMs (`0.5B–1.1B`) directly through HuggingFace `model.generate`, three engineering failure modes appear immediately in multi-client workloads:
1. **No continuous batching or KV memory reuse**: every request runs serially (or suffers static left-padding waste) while `DynamicCache` repeatedly reallocates KV tensors step by step.
2. **Unbounded queue tail-latency explosion**: as concurrent HTTP clients exceed the sustainable batch size (`c=8 / c=16` on `max_batch=4`), waiting requests pile up behind full decode waves—driving Client TTFT p95 from `~2–5s` to **`12.3s–15.8s`** on `0.5B` and **`55.1s`** on `1.1B`.
3. **Unverifiable claims**: CPU laptop benchmarks suffer >30% run-to-run thermal/scheduling noise, hidden `generation_config.json` defaults (`repetition_penalty=1.1`), and confusion between **GPU VRAM fragmentation** vs **host RAM reuse**.

Our goal was NOT to claim PyTorch CPU fp32 beats C++ INT4 runtimes—it was to build a **transparent, numerically aligned, stress-testable serving benchmark** that proves Paged KV + continuous batching + SLO admission mechanics and quantifies exact runtime selection boundaries.

---

## 2. Design: Minimal Composable Stack Without Over-Engineering

- **Fixed Host-RAM `PagedKVPool` + `ContinuousBatchingEngine`** (`bench/paged_kv.py`): Pre-allocates `[num_layers, num_blocks, H_kv, block_size, D]` once at startup (`24 MiB` for `0.5B`, `44 MiB` for `1.1B`); evicts finished, timed-out, or disconnected requests on the very next iteration and recycles physical blocks with **0 leaked blocks**. Plugs directly into `transformers 5.x` `ALL_ATTENTION_FUNCTIONS["paged_kv"]`—generalizing cleanly from `Qwen2ForCausalLM` to `LlamaForCausalLM` with zero scheduler changes and **100% greedy token equivalence** (`256/256` on `0.5B`, `6/6` on `1.1B`).
- **Two Handwritten CPU Operators Aligned Against PyTorch** (`bench/paged_attention_op.py`, `bench/rmsnorm_op.py`, **28/28 PASS**):
  - `paged_gqa_decode_attention` (two-stage FlashDecoding online-softmax over non-contiguous physical blocks, native GQA grouping): `fp32 max_abs_err <= 1.42e-6`, `l2_rel_err <= 7.42e-6` on real `Qwen2.5-0.5B` Layer 0/12/23 activations (`1.88 ms` vs `2.09 ms` contiguous-gather SDPA at 8 threads after vectorizing out a `8.58 ms` Python `einsum` loop).
  - `handwritten_rmsnorm` vs real `Qwen2RMSNorm` weights: **18/18 bit-exact (`0.000e+00`)**.
- **FastAPI SSE `/generate` + 3-Gate Atomic Admission Control** (`server/app.py`): Atomic `in_flight = running + prefilling + waiting` accounting (fixing a real prefill lock-gap race that previously mis-rejected `c=4` bursts), enforcing three `429` gates (`max_in_flight = max_batch + max_queue`, `committed_kv_blocks <= num_blocks`, and EWMA predictive wait-time `max_est_wait_ms`) + starvation-free SJF queue + Starlette native disconnect cancellation.

---

## 3. Results: 1 / 4 / 8 / 16 Concurrency & 429 Admission Control (`Qwen2.5-0.5B`, 4 cores)

Fixed triplet: `Ryzen 7 8745HS` (`threads=4`, CPU-only) / HTTP SSE `c=1, 4, 8, 16` (`max_batch=4, num_blocks=64`) / 16 heterogeneous prompts `[32,64,128,192,48,96,160,224]×2` (`gen=16`), log `logs/http_bench_t4/http_bench.json`:

| Policy | Concurrency | 200 OK | 429 (p95 ms) | 5xx | Goodput (tok/s) | Client TTFT p95 (ms) | Client TPOT p50 (ms) | Peak RSS (MiB) |
|---|---:|---:|---|---:|---:|---:|---:|---:|
| Unbounded (`max_q=32, fifo`) | 1 / 4 | 16 · 16 | 0 · 0 | **0** | 3.79 · 6.07 | 1,976.5 · 4,967.7 | 203.7 · 535.0 | 2473 · 2114 |
| Unbounded (`max_q=32, fifo`) | **8 / 16** | 15 · 10 | 1 · 6* | **0** | 7.14 · 8.77 | **12,302.0 · 15,750.7** | 452.0 · 378.0 | 2153 · 2136 |
| Admission (`max_q=2, slo=4s, sjf`) | 1 / 4 | 16 · 16 | 0 · 0 | **0** | 5.27 · 7.35 | 1,198.8 · 4,594.4 | 149.7 · 451.1 | 2154 · 2155 |
| Admission (`max_q=2, slo=4s, sjf`) | **8 / 16** | 4 · 4 | 12 (38ms) · 12 (76ms) | **0** | **7.66 · 7.74** | **3,849.4 (-68.7%) · 3,522.3 (-77.6%)** | 433.1 · 432.4 | **2100 · 2102** |

*Unbounded `c=8/16` still triggered `1/6` `429 kv_pool_busy` via the always-on KV block safety guard—preventing 64-block OOM from becoming `5xx`. All **5 live fault scenarios** (`413`, `429 queue_full`, `429 slo_wait`, `1.0s` timeout eviction, mid-stream TCP disconnect after 2 tokens) passed with **0 leaked KV blocks**.

---

## 4. Model-Size Capacity Scaling: `Qwen2.5-0.5B` (`0.49B`) → `TinyLlama-1.1B` (`1.10B`)

Running the same 4-core `1 / 4 / 8` matrix on `TinyLlama-1.1B` (`2.23x` params, `LlamaForCausalLM`, `logs/http_bench_tinyllama_t4/http_bench.json`) exposes a sharp **DDR-bandwidth scaling law**:
- **Memory scales linearly**: Peak RSS `2.15 → 4.11 GiB` (`1.91x`), KV pool `24 → 44 MiB` (`1.83x`, `H_kv: 2→4`).
- **Throughput drops super-linearly**: peak Goodput `7.74 → 1.50 tok/s` (`0.19x`) as `4.4 GB` fp32 weights spill out of L3 cache onto main DDR.
- **SLO-safe concurrency ceiling halves (`c=4 → c=2`)**: unbounded `c=8` explodes to **`55,138 ms`** TTFT p95 and collapses Goodput to `0.80 tok/s`; with EWMA admission (`slo=8s`), the server self-regulates to effective `c=2`, **slashing `c=8` TTFT p95 by `-87.8%` (`6,725 ms`)** while **lifting Goodput `1.88x` (`1.50 tok/s`)** with `0` `5xx` and `0` leaks.

---

## 5. Three-Way CPU Runtime Boundary: Why Not Just Use an Off-the-Shelf Engine?

Same 4-core machine, `Qwen2.5-0.5B-Instruct`, `[32,64,128,192]`, `gen=20` (`logs/runtime_compare_t4/runtimes.json`):
- **`llama.cpp` (KoboldCpp v1.125.1, `Q4_K_M` 4-bit GGUF, b=1)**: **`6.83 tok/s` (`4.14x`)**, `589 MiB` RSS — **clear winner for single-user offline edge chat** because 4-bit quantization cuts weight bandwidth ~4x, but sacrifices fp32 bit/token alignment and programmable Python-level scheduling/admission observability.
- **`ONNX Runtime 1.32` (`fp32`, b=1)**: **`2.54 tok/s` (`1.54x` vs HF `1.65 tok/s`, `4/4` token-exact)** — beats HF single-stream via graph fusion, but required a 64s 48-tensor dynamic-KV export, used higher RSS (`2,697 MiB`), and ships **no Paged KV pool, continuous batching, or 429 SLO admission**.
- **Our `Paged CB` (`fp32`, b=4)**: **`3.11 tok/s` (`1.88x` vs HF, `1.22x` vs ORT, `4/4` exact)** — demonstrates full serving architecture (scheduling + admission + op alignment) transferable directly to GPU serving engines (`vLLM / SGLang / TRT-LLM`).

---

## 6. Failure Cases & Limitations (What Actually Broke)

1. **Hidden `repetition_penalty=1.1`**: `Qwen2.5-0.5B/generation_config.json` caused `0/8` mismatch against pure greedy until explicitly overridden with `repetition_penalty=1.0`.
2. **Laptop CPU thermal/background variance (Spike Kill 1)**: 3 interleaved 4-core runs showed `35.7%–89.9%` p95 range (`logs/spike_b1_vs_b4_t4/spike.json`), though `b=4` passed `1.45x >= 1.2x`—forcing a protocol shift to **relative paired ratios + variance disclosure**.
3. **Prefill lock-gap race & Docker env clobbering**: popping `to_prefill` out of lock previously caused false 429s under `c=4` (fixed via `_prefilling` atomic tracking); `argparse` defaults previously overwrote Docker `-e LSB_NUM_BLOCKS=32` (caught by `docker-smoke` CI, fixed in `6eb2053`).
4. **CPU-only boundary**: no NVIDIA GPU—Paged KV gains here come from **host RAM block reuse** (up to `57.3%` block reuse at `b=2`) and weight-read amortization, **not GPU VRAM fragmentation**; INT4 serving and Colab T4 Triton kernels remain optional future extensions.
