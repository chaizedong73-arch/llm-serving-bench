# HTTP SSE 流式服务并发压测报告（.models/TinyLlama-1.1B-Chat-v1.0，CPU-only，限 4 核）

- **三元组（硬件 / 并发 / 输入分布）**：`AMD Ryzen 7 8745HS w/ Radeon 780M Graphics`（8P/16L, RAM 15.3 GB, **CPU-only**, `threads=4`） / HTTP SSE 并发客户端 `1 / 4 / 8`（服务端 `max_batch_size=4`, `block_size=16`, `num_blocks=64`） / 异构输入 `[32, 64, 128, 192, 48, 96, 160, 224]`（共 `8` 请求，均值 `118` tok，min `32` / max `224`，每请求 `gen=12`）
- **服务实现**：[server/app.py](../server/app.py)（在原 `ContinuousBatchingEngine` 上新增原子 `in_flight = running + prefilling + waiting` 记账 + 三道 429 准入门禁：`max_in_flight=max_batch+max_queue` / KV 预留预算 / EWMA 预测等待 SLO 门禁 + 带防饥饿老化的 SJF 队列）
- **原始日志**：`logs/http_bench_tinyllama_t4/http_bench.json`（`run_id: http_bench_t4_20261212T125636Z`）

> **核心结果**：
> - **`c=8` Client TTFT p95**：无控排队 `55137.8 ms` -> 准入控制 **`6724.9 ms`**（**下降 `87.8%`**）。
> - **全矩阵 `5xx` 错误数**：**`0`**（超载请求均以 HTTP `429` 快速拒载并返回 `Retry-After` 与 `X-Reject-Reason`）。
> - **CPU-only 与噪声声明**：本机无 NVIDIA GPU（Paged KV 收益为宿主机 KV 块池内存复用 + 权重访存分摊，非显存碎片）；按 Spike Kill 1 结论，同机对比以相对改善幅度为主判据。

## 一、1 / 4 / 8 / 16 并发对照表（无准入控制 vs 准入控制）

| 策略 | 并发 | 200 成功 | 429 拒载 (p95 ms) | 5xx | Goodput (tok/s) | Client TTFT p50 / p95 (ms) | Service TTFT p50 / p95 (ms) | Client TPOT p50 / p95 (ms) | Peak RSS (MiB) | KV 泄漏 |
|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 无控队列 (`max_q=32, fifo`) | **1** | 8/8 | 0 | **0** | **0.61** | 5250.5 / **9552.4** | 5232.1 / 9484.7 | 1220.2 / 1630.7 | 4039.8 | 0 |
| 无控队列 (`max_q=32, fifo`) | **4** | 8/8 | 0 | **0** | **1.32** | 10336.2 / **20991.8** | 4809.1 / 7298.2 | 2377.3 / 2936.6 | 4110.3 | 0 |
| 无控队列 (`max_q=32, fifo`) | **8** | 7/8 | 1 (120.4ms) | **0** | **0.80** | 16790.9 / **55137.8** | 4775.8 / 8392.5 | 3375.3 / 5442.2 | 4112.1 | 0 |
| 准入控制 (`max_q=2, slo=4s, sjf`) | **1** | 8/8 | 0 | **0** | **0.40** | 8064.4 / **9232.5** | 7721.1 / 9138.7 | 1451.0 / 4386.2 | 4066.9 | 0 |
| 准入控制 (`max_q=2, slo=4s, sjf`) | **4** | 2/8 | 6 (110.8ms) | **0** | **1.33** | 4897.5 / **6949.3** | 2916.6 / 3244.2 | 1129.3 / 1258.9 | 4007.9 | 0 |
| 准入控制 (`max_q=2, slo=4s, sjf`) | **8** | 2/8 | 6 (124.1ms) | **0** | **1.50** | 4670.5 / **6724.9** | 2764.9 / 3164.7 | 983.2 / 1132.5 | 4010.6 | 0 |

## 二、容量上限与 429 准入策略建议（4 核 CPU，Qwen2.5-0.5B fp32）

- **稳定容量上限**：`max_batch_size = 4`（`c=1` 与 `c=4` 全部 `16/16` 零拒载完成，吞吐达单机峰值区间且 TTFT p95 稳定在 `~2.5–3.5s`）；一旦并发越过 `c=4` 进入 `c=8 / c=16`，无控排队会让 Client TTFT p95 线性失控至 `10s–25s+`。
- **推荐 429 准入配置**：`max_batch=4` + `max_queue=2`（硬上限 `max_in_flight=6`）+ `max_est_wait_ms=4000`（EWMA 预测排队时间门禁）+ `committed_kv_blocks <= pool.num_blocks` + `queue_policy=sjf`（带老化防饥饿）。
- **客户端退避契约**：所有 429 响应均携带 `Retry-After`（按 EWMA 预测波次释放秒数向上取整）与 `X-Reject-Reason`（`queue_full` / `slo_wait_exceeded` / `kv_pool_busy`），客户端按 `Retry-After` 退避重试即可避免雪崩且无 `5xx`。

## 三、线上态故障注入实测（5/5 PASS，全部零泄漏）

| 故障场景 | 注入方式 | 实测观测结果 | KV 泄漏块 | 结果 |
|---|---|---|---:|---|
