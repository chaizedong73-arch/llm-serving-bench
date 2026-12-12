# LLM Serving Bench

[![CI](https://github.com/chaizedong73-arch/llm-serving-bench/actions/workflows/ci.yml/badge.svg)](https://github.com/chaizedong73-arch/llm-serving-bench/actions/workflows/ci.yml)

> **远端仓库**：`https://github.com/chaizedong73-arch/llm-serving-bench` ｜ **一页 Case Study**：[docs/CASE_STUDY.md](docs/CASE_STUDY.md) ｜ **一页公开报告**：[docs/PUBLIC_REPORT.md](docs/PUBLIC_REPORT.md)
> **扩展专题报告**：[双模型规模容量变化（Qwen0.5B vs TinyLlama-1.1B）](docs/MODEL_SCALING_TINYLLAMA.md) ｜ [三路 CPU 运行时对照（HF / ORT / llama.cpp）](docs/RUNTIME_COMPARE_REPORT.md) ｜ [手写算子 28 用例对齐](docs/OPERATOR_ALIGNMENT_REPORT.md)
> **单命令从零复现**：`python scripts/repro.py`（GitHub Actions `ubuntu-latest` **`71s`** + Docker CI **`92s`** / Win11 干净目录 **`413.36s`**）
> **Docker 一条命令启动**：`docker build -t llm-serving-bench . && docker run -p 127.0.0.1:8000:8000 -e LSB_TINY_SMOKE=1 llm-serving-bench`（挂载真实权重加 `-v ./.models:/app/.models`）
> **项目状态**：**已冻结（Frozen v1.0.1）**——所有规格、压测、双模型扩展、三路运行时对照、Docker + CI 与 Case Study 均已收口。

可压测、可对齐、可复现的小模型推理服务基准：**Paged KV Block Pool + Continuous Batching 调度器 + 两项手写算子数值对齐 + FastAPI SSE 流式服务层 + 准入控制与 1/4/8/16 并发压测实测**。

> **CPU-only 局限声明（重要）**：本机无 NVIDIA GPU（`AMD Ryzen 7 8745HS`, 8 物理核 / 16 逻辑核, 15.3 GB RAM, `torch_cuda_available=false`）。
> 1. **本基准中 Paged KV 的收益来自宿主机内存复用（固定预分配 KV Block Pool、请求完成/超时/断连即释放回收复用，避免 HF DynamicCache 逐步 `torch.cat` 重分配）与连续批处理的权重访存分摊，而非 GPU 显存碎片消除。**
> 2. 笔记本 CPU 存在温控/睿频与后台抢占噪声（已在 48h Spike 中实测触发 Kill 1，p95 极差波动 >30%），因此**不再追求单次绝对延迟排名，统一以同机相对倍率与改善幅度为主判据，并附方差与噪声说明**。
> 3. 所有重压测默认限 4 核（`OMP_NUM_THREADS=4` / `MKL_NUM_THREADS=4` / `--threads 4`），避免与其他 CPU 密集任务争用资源。CUDA / Triton 仅作为后续 Colab T4 可选扩展。

---

## 一、HTTP SSE 流式服务：准入控制与 1 / 4 / 8 / 16 并发压测

- **服务架构**：[server/app.py](server/app.py)（FastAPI + uvicorn `POST /generate` SSE 流式输出 + `GET /health` 观测接口），直接复用现有 `ContinuousBatchingEngine`（未重写调度器），在其上新增：
  - **原子在途记账**：`in_flight = running + prefilling + waiting`（消除 prefill 脱离锁窗口的并发漏计）
  - **三道 429 准入门禁（零 `5xx`）**：① 硬上限 `max_in_flight = max_batch + max_queue`（`queue_full`）；② KV 预留块预算 `committed_blocks + need_blocks <= num_blocks`（`kv_pool_busy`）；③ EWMA 预测排队时间 SLO 门禁 `est_wait_ms <= max_est_wait_ms`（`slo_wait_exceeded`），全部返回 `Retry-After` 与 `X-Reject-Reason`
  - **带防饥饿老化的 SJF 队列**：短 prompt 优先进入 prefill，等待超 `2 * ewma_prefill_ms` 自动提权防饥饿
- **三元组（硬件 / 并发 / 输入分布）**：`AMD Ryzen 7 8745HS`（8P/16L, 15.3 GB RAM, **CPU-only**, `threads=4`） / HTTP SSE 并发 `1 / 4 / 8 / 16`（服务端 `max_batch=4, block_size=16, num_blocks=64`, KV 池 `24.0 MiB`） / 异构输入 `[32, 64, 128, 192, 48, 96, 160, 224] × 2`（16 请求，均值 118 tok，min 32 / max 224，`gen=16`）
- **完整报告与原始日志**：[docs/HTTP_SERVING_REPORT.md](docs/HTTP_SERVING_REPORT.md) / [logs/http_bench_t4/http_bench.json](logs/http_bench_t4/http_bench.json)（`run_id: http_bench_t4_20261212T121804Z`）

| 策略 | 并发 | 200 成功 | 429 拒载 (p95 ms) | 5xx | Goodput (tok/s) | Client TTFT p50 / p95 (ms) | Service TTFT p50 / p95 (ms) | Client TPOT p50 / p95 (ms) | Peak RSS (MiB) | KV 泄漏 |
|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 无控队列 (`max_q=32, fifo`) | **1** | 16/16 | 0 | **0** | 3.79 | 965.8 / 1976.5 | 960.5 / 1971.0 | 203.7 / 265.6 | 2472.6 | 0 |
| 无控队列 (`max_q=32, fifo`) | **4** | 16/16 | 0 | **0** | 6.07 | 2357.3 / 4967.7 | 1060.4 / 1948.5 | 535.0 / 723.5 | 2113.6 | 0 |
| 无控队列 (`max_q=32, fifo`) | **8** | 15/16 | 1 (67.8ms)* | **0** | 7.14 | 9914.7 / **12302.0** | 1086.8 / 1543.3 | 452.0 / 548.3 | 2153.1 | 0 |
| 无控队列 (`max_q=32, fifo`) | **16** | 10/16 | 6 (116.1ms)* | **0** | 8.77 | 8676.3 / **15750.7** | 640.0 / 1174.7 | 378.0 / 467.7 | 2135.8 | 0 |
| 准入控制 (`max_q=2, slo=4s, sjf`) | **1** | 16/16 | 0 | **0** | 5.27 | 750.6 / 1198.8 | 747.1 / 1195.5 | 149.7 / 167.2 | 2154.4 | 0 |
| 准入控制 (`max_q=2, slo=4s, sjf`) | **4** | 16/16 | 0 | **0** | 7.35 | 1712.4 / 4594.4 | 920.5 / 1714.9 | 451.1 / 557.8 | 2154.5 | 0 |
| 准入控制 (`max_q=2, slo=4s, sjf`) | **8** | 4/16 | 12 (38.2ms) | **0** | **7.66** | 1857.3 / **3849.4** (**-68.7%**) | 866.6 / 1609.3 | 433.1 / 505.7 | **2099.6** | 0 |
| 准入控制 (`max_q=2, slo=4s, sjf`) | **16** | 4/16 | 12 (75.8ms) | **0** | **7.74** | 1782.7 / **3522.3** (**-77.6%**) | 807.1 / 1401.3 | 432.4 / 500.5 | **2101.5** | 0 |

> *注：无控队列在 `c=8 / c=16` 触发的 `1 / 6` 次 429 来自常开 KV 块预算兜底（`kv_pool_busy`），用于防止 64 块 KV 池 OOM 演化成 5xx。

**容量上限与 429 策略结论**：
- **稳定并发上限 = `max_batch=4`**（`c=1 / c=4` 下 16/16 零拒载，TTFT p95 `1.20–4.59s`）；超订至 `c=8 / c=16` 时，开启准入控制将已准入请求 TTFT p95 从 `12.30s / 15.75s` 压降至 **`3.85s / 3.52s`（-68.7% / -77.6%）**，Goodput 维持 `7.66–7.74 tok/s`，**全矩阵 `5xx = 0`、`leaked_blocks = 0`**。

### 1.1 线上态故障注入实测（5/5 PASS，全部零泄漏）

| 故障场景 | 注入方式 | 实测观测结果 | KV 泄漏块 | 结果 |
|---|---|---|---:|---|
| `reject_oversized_413` | `prompt_len=2048 + gen=8 > 1024`（KV 池容量） | HTTP `413`（`prompt_exceeds_kv_pool`），拒绝计数 `1` | 0 | √ PASS |
| `reject_queue_full_429` | `max_batch=4, max_queue=1`（`max_in_flight=5`），8 并发 | 精确 `5` 条 200 完成、`3` 条 HTTP `429`（`queue_full`），`5xx=0` | 0 | √ PASS |
| `reject_slo_wait_429` | `max_queue=8, max_est_wait_ms=2000ms`，8 并发（`gen=16`） | 精确 `4` 条 200 完成、`4` 条 HTTP `429`（`slo_wait_exceeded`），`5xx=0` | 0 | √ PASS |
| `request_timeout_eviction` | `prompt_len=128, gen=20, timeout_s=1.0` | 收 1 token 后推 SSE `event: error`（`request_timeout`），当步驱逐释放 | 0 | √ PASS |
| `client_disconnect_mid_stream` | `prompt_len=64, gen=32`，收 2 token 后硬断 TCP | 检测断连（`disconnected=1`）提前驱逐回收，后续正常请求 `200 OK` | 0 | √ PASS |

---

## 二、48h Spike 结论（batch=1 vs batch=4，3 次交错重复带方差）

- **三元组**：`AMD Ryzen 7 8745HS`（CPU-only, `threads=4`） / `batch=1` vs `batch=4`（各 3 次交错重复） / `[32, 64, 128, 192]`（均值 104 tok，`gen=24`）
- **报告与日志**：[docs/SPIKE_REPORT.md](docs/SPIKE_REPORT.md) / [logs/spike_b1_vs_b4_t4/spike.json](logs/spike_b1_vs_b4_t4/spike.json)

| 配置 | batch | reps | 吞吐 tokens/s (mean ± std) | 倍率 vs b=1 | Service TTFT p95 (ms, 极差%) | TPOT p95 (ms, 极差%) | Peak RSS (MiB) |
|---|---:|---:|---|---:|---|---|---|
| `hf_generate_b1` | 1 | 3 | **1.68 ± 0.32** | **1.00x** | 2594.2 ± 36.0 (2.6%) | 653.8 ± 33.1 (9.1%) | 2194 ± 99 |
| `paged_cb_b4` | 4 | 3 | **2.43 ± 0.49** | **1.45x** | 4325.9 ± 833.9 (38.1%) | 1672.9 ± 312.2 (35.7%) | **2231 ± 27** |
| `torch_static_b4` | 4 | 3 | **2.56 ± 0.69** | **1.52x** | 10779.5 ± 5534.9 (89.9%) | 1256.8 ± 307.4 (45.6%) | 2310 ± 109 |

- **Kill 1（p95 波动 >30%）**：**! 触发**（`35.7%–89.9%`）→ 统一改同机相对对比 + 噪声说明。
- **Kill 2（batch=4 吞吐 <1.2×）**：**√ 未触发**（`1.45x`，交错配对 `1.50 ± 0.46x`，3 轮均 `4/4` 逐 token 一致）→ 保留 Paged KV 主线。
- 8 核同口径 `HF generate (b=1)` vs `Paged CB (b=2 / b=4)` 8 请求基线日志见 [logs/compare_hf_vs_paged_cb_latest/compare.json](logs/compare_hf_vs_paged_cb_latest/compare.json)（`b=2` 吞吐 `3.83 vs 1.54 tok/s = 2.49x`，`256/256` 逐 token 一致，块复用率 `43/75 = 57.3%`）。

---

## 三、手写算子数值对齐报告（28/28 PASS）

完整 28 用例报告：[docs/OPERATOR_ALIGNMENT_REPORT.md](docs/OPERATOR_ALIGNMENT_REPORT.md) / [logs/op_align_report_t4/report.json](logs/op_align_report_t4/report.json)（`threads=4`）。

| 算子 | 对照参考 | 覆盖范围 | fp32 `max_abs_err` | fp32 `l2_rel_err` | bf16 `max_abs_err` | bf16 `l2_rel_err` | 通过 |
|---|---|---|---:|---:|---:|---:|---|
| `paged_gqa_decode_attention` ([paged_attention_op.py](bench/paged_attention_op.py)) | PyTorch `F.scaled_dot_product_attention` | 合成 4 组 + 真实 `Qwen2.5-0.5B` Layer 0/12/23 激活 6 组 | `5.36e-07 ~ 2.74e-06` | `9.13e-08 ~ 7.42e-06` | `4.88e-04 ~ 7.81e-03` | `9.16e-04 ~ 2.26e-03` | **√ 10/10** |
| `handwritten_rmsnorm` ([rmsnorm_op.py](bench/rmsnorm_op.py)) | 真实 `Qwen2RMSNorm` 权重 | Layer 0/12/23 + `final_norm` × prefill/decode/1e3 极端量级 | `0.000e+00` | `0.000e+00` | `0.000e+00` | `0.000e+00` | **√ 18/18** |

---

## 四、复现命令（默认限 4 核）

```powershell
# 0. 一条命令从零复现（干净目录 fresh clone 后直接执行：建 .venv -> 装 CPU 依赖 -> 15 项 pytest -> <60s HTTP SSE smoke 并记录耗时）
python scripts/repro.py

# --- 以下为完整 Qwen2.5-0.5B-Instruct 实测复现步骤 ---
# 1. 下载权重（ModelScope 直连）
.\.venv\Scripts\python.exe scripts\download_model.py --source modelscope

# 2. 运行 15 项单元与准入控制 / 故障集成测试（pytest）
$env:OMP_NUM_THREADS='4'; $env:MKL_NUM_THREADS='4'
.\.venv\Scripts\python.exe -m pytest -v tests/

# 4. 手写算子 28 用例对齐报告（限 4 核）
.\.venv\Scripts\python.exe -m bench.op_align_report `
  --model .models/Qwen2.5-0.5B-Instruct --threads 4 `
  --out logs/op_align_report_t4 --md-out docs/OPERATOR_ALIGNMENT_REPORT.md

# 5. 48h Spike：batch=1 vs batch=4 三次交错重复带方差（限 4 核）
.\.venv\Scripts\python.exe -m bench.spike_b1_vs_b4 `
  --model .models/Qwen2.5-0.5B-Instruct --dtype float32 --threads 4 `
  --prompt-dist 32,64,128,192 --gen-tokens 24 --reps 3 --block-size 16 `
  --out logs/spike_b1_vs_b4_t4 --md-out docs/SPIKE_REPORT.md

# 6. 单独启动带准入控制的 HTTP SSE 流式服务（限 4 核）
.\.venv\Scripts\python.exe -m server.app `
  --host 127.0.0.1 --port 8000 --threads 4 `
  --max-batch 4 --max-queue 2 --max-est-wait-ms 4000 --queue-policy sjf

# 7. 一键复现 1/4/8/16 并发对照（无控 vs 准入控制）+ 5 项故障注入（限 4 核）
.\.venv\Scripts\python.exe -m bench.loadgen_http `
  --model .models/Qwen2.5-0.5B-Instruct --dtype float32 --threads 4 `
  --max-batch 4 --block-size 16 --num-blocks 64 `
  --max-queue 2 --max-est-wait-ms 4000 --queue-policy sjf `
  --prompt-dist 32,64,128,192,48,96,160,224 --num-requests 16 --gen-tokens 16 `
  --concurrencies 1,4,8,16 `
  --out logs/http_bench_t4 --md-out docs/HTTP_SERVING_REPORT.md

# 8. 第二模型（TinyLlama-1.1B）1/4/8 并发规模扩展矩阵（限 4 核）
.\.venv\Scripts\python.exe -m bench.loadgen_http `
  --model .models/TinyLlama-1.1B-Chat-v1.0 --dtype float32 --threads 4 `
  --max-batch 4 --block-size 16 --num-blocks 64 `
  --max-queue 2 --max-est-wait-ms 8000 --queue-policy sjf `
  --prompt-dist 32,64,128,192,48,96,160,224 --num-requests 8 --gen-tokens 12 `
  --concurrencies 1,4,8 --skip-faults `
  --out logs/http_bench_tinyllama_t4 --md-out docs/MODEL_SCALING_TINYLLAMA.md

# 9. 三路 CPU 运行时同口径对照（HF / Paged CB / ONNX Runtime / llama.cpp，限 4 核）
.\.venv\Scripts\python.exe -m bench.compare_runtimes `
  --threads 4 --prompt-dist 32,64,128,192 --gen-tokens 20 `
  --out logs/runtime_compare_t4 --md-out docs/RUNTIME_COMPARE_REPORT.md

# 10. Docker 一条命令构建并启动（无需外部权重冒烟 / 或挂载 .models 跑真实权重）
docker build -t llm-serving-bench . && docker run -p 127.0.0.1:8000:8000 -e LSB_TINY_SMOKE=1 llm-serving-bench
```

---

## 五、失败案例与排障实录（7 类）

1. **Prefill 锁外窗口并发漏计类：`to_prefill` 脱离锁期间误判 `waiting == max_queue_size`**
   - 现象：初版 `server/app.py` 在 `max_batch=4, max_queue=1` 下突发 7 请求时，仅有 2 条 200、5 条被 429 误杀——因为首条请求已从 `_waiting` 弹出执行 `_prefill_one` 却尚未加入 `_running`，后续并发到达直接把 `_waiting` 占满触发早拒。
   - 修复：新增 `_prefilling` 队列并在锁内原子维护 `in_flight = running + prefilling + waiting` 与 `max_in_flight = max_batch + max_queue`，修复后 `max_batch=4, max_queue=1` 突发 8 请求精确放行 5 条、拒载 3 条，且 `c=4` 全程 16/16 零误杀。
2. **口径污染类：`generation_config.json` 隐藏 `repetition_penalty=1.1` 导致首轮对照 `match=0/8`**
   - 修复：显式传 `repetition_penalty=1.0` 后恢复 100% 逐 token 一致（`8/8`、`4/4`）。
3. **噪声失真类（Spike Kill 1 实测触发）：笔记本 CPU 跨轮次 p95 波动超 30%**
   - 应对：放弃绝对延迟排名，统一采用同机相对倍率/改善幅度 + 方差与噪声说明。
4. **流式断连假阴性类：`httpx.ASGITransport` 缓冲整段响应 + `StreamingResponse` 消费 `receive` 竞态**
   - 修复：改用 Starlette 原生取消机制并在 `finally:` 置位 `item.cancelled`，测试改为真实 `uvicorn` Loopback TCP 验证（中途断连 0 泄漏）。
5. **接口破坏类：`transformers 5.27.1` 移除 `DynamicCache.key_cache / value_cache`**
   - 修复：[bench/metrics.py](bench/metrics.py) 统一兼容 v5 `layers`、v4 `key_cache` 与 legacy tuple。
6. **算子性能退化类：手写 Paged Attention 初版 Python 逐块 `einsum` 慢 4x（`8.58ms` vs `1.71ms`）**
   - 修复：改为一次索引聚合全部物理块 + 两阶段 FlashDecoding Online-Softmax 向量化归约（降至 `1.88ms`）。
7. **并发超订 / 硬件拐点类：`c=8 / c=16` 无控排队致 TTFT p95 飙升至 `12.3s / 15.8s`**
   - 修复：通过三道 429 准入门禁（`max_in_flight=6` / KV 预留预算 / `4s` EWMA SLO 门禁）将 `c=8 / c=16` TTFT p95 压降至 `3.85s / 3.52s`（下降 `68.7% / 77.6%`），全矩阵零 `5xx`。

---

POST `/admin/config` is disabled by default. Set `LSB_ENABLE_ADMIN=1` to enable it; without `LSB_ADMIN_TOKEN`, only loopback clients are allowed. Set `LSB_ADMIN_TOKEN` and send `Authorization: Bearer <token>` for authenticated access (Docker: pass these with `-e`).
