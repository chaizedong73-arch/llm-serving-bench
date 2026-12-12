# LLM Serving Bench — 一页公开技术报告

> **仓库**：`https://github.com/chaizedong73-arch/llm-serving-bench` ｜ **CI**：`pytest (15) + <60s smoke + Docker 容器冒烟` ｜ **模型**：`Qwen2.5-0.5B` (`0.49B`) + `TinyLlama-1.1B` (`1.10B`, 跨架构 `Qwen2 / Llama`)
>
> **一句话结论**：在无 NVIDIA GPU 的 4 核 CPU 宿主机上，自研 **Paged KV 固定内存池 + 迭代级 Continuous Batching + 三道 429 准入门禁** 与官方 `HF generate` 跨双架构实现 **100% 逐 token 等价**；在 `c=8 / c=16` 超订并发下将 `0.5B` TTFT p95 压降 **`68.7% / 77.6%`**、将 `1.1B` `c=8` TTFT p95 压降 **`87.8%`** 且 Goodput 反升 `1.88x`，全矩阵 **`0` 次 `5xx`、`0` KV 块泄漏**。

---

## 一、方法架构（透明可观测、可对齐、可压测）

1. **Paged KV Block Pool（宿主机内存复用）**（[bench/paged_kv.py](../bench/paged_kv.py)）：预分配固定物理块池（`64×16` 块：`0.5B` `24 MiB` / `1.1B` `44 MiB`）；请求完成、超时或断连当步回收块供后续复用，零 `torch.cat` 重分配。
2. **两项手写算子 + PyTorch 数值对齐**（[OPERATOR_ALIGNMENT_REPORT.md](OPERATOR_ALIGNMENT_REPORT.md)，**28/28 PASS**）：
   - `paged_gqa_decode_attention`（两阶段 FlashDecoding 分块 Online-Softmax，直插 `ALL_ATTENTION_FUNCTIONS["paged_kv"]`）：真实 `Qwen2.5-0.5B` Layer 0/12/23 激活 fp32 `max_abs_err <= 1.42e-6`、`l2_rel_err <= 7.42e-6`（10/10 PASS）。
   - `handwritten_rmsnorm` vs 真实 `Qwen2RMSNorm` 权重：18/18 零误差（`0.000e+00`）。
3. **FastAPI SSE 流式层 + 原子 `in_flight` 三道 429 准入门禁**（[server/app.py](../server/app.py)）：原子记账 `in_flight = running + prefilling + waiting`，三道门禁（`max_in_flight` / KV 预留预算 / EWMA 预测排队 SLO）+ 带老化防饥饿 SJF 队列，实测 5/5 线上态故障场景（`413 / 429 queue_full / 429 slo_wait / timeout / mid-stream TCP disconnect`）全部 0 泄漏。

---

## 二、核心实测表（全部带三元组，源自 `logs/`）

### 2.1 双模型规模扩展：`Qwen2.5-0.5B`（`0.49B`）vs `TinyLlama-1.1B`（`1.10B`，`2.23x`）

- **三元组**：`AMD Ryzen 7 8745HS`（8P/16L, 15.3 GB RAM, **CPU-only**, `threads=4`） / HTTP SSE `c=1/4/8(/16)`（`max_batch=4, block_size=16, num_blocks=64`） / 异构输入 `[32,64,128,192,48,96,160,224]`（均值 118 tok；`0.5B` 16 请求×`gen=16`，`1.1B` 8 请求×`gen=12`）
- **日志**：[Qwen0.5B](../logs/http_bench_t4/http_bench.json) ｜ [TinyLlama-1.1B](../logs/http_bench_tinyllama_t4/http_bench.json)（[MODEL_SCALING_TINYLLAMA.md](MODEL_SCALING_TINYLLAMA.md)）

| 模型（参数 / KV 池） | 策略 | 并发 | 200 成功 | 429 拒载 | 5xx | Goodput (tok/s) | Client TTFT p50 / p95 (ms) | Client TPOT p50 (ms) | Peak RSS (MiB) | 泄漏 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `Qwen2.5-0.5B` (`0.49B` / `24 MiB`) | 无控 (`max_q=32`) | 1 / 4 / **8** / **16** | 16·16·15·10 | 0·0·1·6 | **0** | 3.79 · 6.07 · 7.14 · 8.77 | p95: 1977 · 4968 · **12302** · **15751** | 204 · 535 · 452 · 378 | 2114–2473 | 0 |
| `Qwen2.5-0.5B` (`0.49B` / `24 MiB`) | 准入 (`slo=4s, sjf`) | 1 / 4 / **8** / **16** | 16·16·4·4 | 0·0·12·12 | **0** | 5.27 · 7.35 · **7.66** · **7.74** | p95: 1199 · 4594 · **3849 (-68.7%)** · **3522 (-77.6%)** | 150 · 451 · 433 · 432 | **2100–2155** | 0 |
| `TinyLlama-1.1B` (`1.10B` / `44 MiB`) | 无控 (`max_q=32`) | 1 / 4 / **8** | 8·8·7 | 0·0·1 | **0** | 0.61 · 1.32 · **0.80** | p95: 9552 · 20992 · **55138** | 1220 · 2377 · 3375 | 4040–4112 | 0 |
| `TinyLlama-1.1B` (`1.10B` / `44 MiB`) | 准入 (`slo=8s, sjf`) | 1 / 4 / **8** | 8·2·2 | 0·6·6 | **0** | 0.40 · 1.33 · **1.50 (1.88x)** | p95: 9233 · **6949 (-66.9%)** · **6725 (-87.8%)** | 1451 · 1129 · **983** | **4008–4067** | 0 |

**容量随模型规模变化规律**：参数量放大 **`2.23x`**（`0.49B → 1.10B`，fp32）后，Peak RSS 线性增至 **`1.91x`**（`2.15 → 4.11 GiB`），KV 池因 `H_kv: 2→4` 增至 **`1.83x`**（`24 → 44 MiB`），而 4 核 CPU 峰值 Goodput 受 DDR 带宽瓶颈超线性降至 **`0.19x`**（`7.74 → 1.50 tok/s`）；**SLO 安全并发上限减半**（`0.5B` 在 `<5s` SLO 下稳态并发 **`c=4`**；`1.1B` 在 `<8s` SLO 下被 EWMA 门禁自动收敛到有效并发 **`c=2`**，避免 `c=8` 排队雪崩至 `55.1s`）。

### 2.2 三路 CPU 运行时对照（同机 4 核、同模型 `Qwen2.5-0.5B`、异构 `[32,64,128,192]`, `gen=20`）

日志：[logs/runtime_compare_t4/runtimes.json](../logs/runtime_compare_t4/runtimes.json)（[RUNTIME_COMPARE_REPORT.md](RUNTIME_COMPARE_REPORT.md)，ONNX 导出 `64.38s`）。

| 运行时路径 | 精度 | batch | 吞吐 (tok/s) | 相对 HF b=1 | Service TTFT p50 / p95 (ms) | TPOT p50 (ms) | Peak RSS (MiB) | 与 HF 逐 token 一致 |
|---|---|---:|---:|---:|---:|---:|---:|---|
| `hf_generate_b1_fp32` (PyTorch 2.15) | fp32 | 1 | 1.65 | 1.00x | 1781.4 / 2346.8 | 548.4 | 2110 | 基准 |
| `onnxruntime_b1_fp32` (ORT 1.32 CPU) | fp32 | 1 | **2.54** | **1.54x** | 931.5 / 1443.9 | 363.1 | 2697 | √ 4/4 |
| `paged_cb_b4_fp32` (自研 Paged KV+CB) | fp32 | 4 | **3.11** | **1.88x** | 2003.5 / 3288.8 | 1149.1 | 2258 | √ 4/4 |
| `llamacpp_b1_q4km` (KoboldCpp v1.125.1) | Q4_K_M | 1 | **6.83** | **4.14x** | 841.7 / 998.8 | 107.6 | **589** | N/A (4-bit 量化) |

**为什么不直接用现成框架？**
- **`llama.cpp`（Q4_K_M）** 凭 4-bit 量化将权重访存压至 1/4，在单并发端侧聊天上吞吐（`6.83 tok/s`）与内存（`589 MiB`）最优；但量化不可与 fp32 逐 token 对齐，且 C++ 静态槽位引擎对自定义 Paged 调度、块级复用观测与 EWMA SLO 门禁不透明。
- **`ONNX Runtime`（同 fp32）** 图优化使单路比 HF 快 `1.54x` 且 `4/4` 一致，但动态 KV-cache 导出需手动展平 48 个张量、RSS 更高（`2697 MiB`），且**本身不含 Paged KV 块池、连续批处理与 429 准入控制**；同 fp32 下自研 `Paged CB b=4`（`3.11 tok/s`）反超 ORT 单路 `1.22x`。
- **工程边界**：单人离线端侧选 `llama.cpp`；构建可观测、可对齐、具备 SLO 保护的多并发推理服务并迁移至 GPU 推理研发（vLLM/SGLang/TRT-LLM）需要本项目的完整调度与准入栈。

---

## 三、容量上限、429 策略与局限

| 模型（4 核 CPU fp32） | SLO 安全并发上限 | 推荐准入配置 | 429 响应契约 |
|---|---|---|---|
| `Qwen2.5-0.5B` (`0.49B`) | **`c = 4`**（`<5s` TTFT） | `max_batch=4, max_queue=2, max_est_wait_ms=4000, sjf` | `Retry-After`（EWMA 预测秒数）+ `X-Reject-Reason`（`queue_full` / `slo_wait_exceeded` / `kv_pool_busy`） |
| `TinyLlama-1.1B` (`1.10B`) | **`c = 2`**（`<8s` TTFT） | `max_batch=2, max_queue=1, max_est_wait_ms=8000, sjf` | 同上；超过有效并发即快速 429 保护 Goodput 与 TTFT |

- **局限**：① 本机无 NVIDIA GPU（Paged KV 收益来自宿主机内存复用与权重访存分摊，非 GPU 显存碎片）；② 共享笔记本 CPU 跨轮次 p95 极差 >30%（48h Spike 实测 `1.45x` 过 `1.2x` 线，触发 Kill 1 改相对倍率为主口径）；③ 量化服务化与 Triton GPU Kernel 留作 Colab T4 可选扩展。

---

## 四、一键复现、Docker 与 CI 证据

- **Docker 一条命令启动**（[Dockerfile](../Dockerfile)，已入 CI `docker-smoke` 作业实测构建+SSE+413+0 泄漏）：
  ```bash
  docker build -t llm-serving-bench . && docker run -p 127.0.0.1:8000:8000 -e LSB_TINY_SMOKE=1 llm-serving-bench
  ```
- **干净环境一条命令从零复现**：`git clone https://github.com/chaizedong73-arch/llm-serving-bench.git && cd llm-serving-bench && python scripts/repro.py`
  - GitHub Actions `ubuntu-latest` CI（`pytest 15/15` + `<60s` smoke）：**`65s`**（Run [`#48974475804`](https://github.com/chaizedong73-arch/llm-serving-bench/actions/runs/48974475804)）
  - 本机 Win11 临时目录 fresh clone + 新 `.venv`：**`413.36s`**（`clone 2.31s` + `venv 11.59s` + `pip 364.18s` + `pytest 20.59s` + `smoke_ci 14.57s`，核心 smoke `3.72s`）

POST `/admin/config` is disabled by default. Set `LSB_ENABLE_ADMIN=1` to enable it; without `LSB_ADMIN_TOKEN`, only loopback clients are allowed. Set `LSB_ADMIN_TOKEN` and send `Authorization: Bearer <token>` for authenticated access (Docker: pass these with `-e`).
