# HTTP SSE 流式服务：准入控制 + 1/4/8/16 并发压测与容量上限报告（CPU-only，限 4 核）

- **三元组（硬件 / 并发 / 输入分布）**：`AMD Ryzen 7 8745HS w/ Radeon 780M Graphics`（8P/16L, RAM 15.3 GB, **CPU-only**, `threads=4`） / HTTP SSE 并发客户端 `1 / 4 / 8 / 16`（服务端 `max_batch_size=4`, `block_size=16`, `num_blocks=64`） / 异构输入 `[32, 64, 128, 192, 48, 96, 160, 224, 32, 64, 128, 192, 48, 96, 160, 224]`（共 `16` 请求，均值 `118` tok，min `32` / max `224`，每请求 `gen=16`）
- **服务实现**：[server/app.py](../server/app.py)（在原 `ContinuousBatchingEngine` 上新增原子 `in_flight = running + prefilling + waiting` 记账 + 三道 429 准入门禁：`max_in_flight=max_batch+max_queue` / KV 预留预算 / EWMA 预测等待 SLO 门禁 + 带防饥饿老化的 SJF 队列）
- **原始日志**：`logs/http_bench_t4/http_bench.json`（`run_id: http_bench_t4_20261212T121804Z`）

> **核心结果**：
> - **`c=8` Client TTFT p95**：无控排队 `12302.0 ms` -> 准入控制 **`3849.4 ms`**（**下降 `68.7%`**）；**`c=16` Client TTFT p95**：`15750.7 ms` -> **`3522.3 ms`**（**下降 `77.6%`**）。
> - **全矩阵 `5xx` 错误数**：**`0`**（超载请求均以 HTTP `429` 快速拒载：`c=8` 拒载 p95 `38.2 ms`、`c=16` 拒载 p95 `75.8 ms`，携带 `Retry-After` 与 `X-Reject-Reason`；注：无控组在 `c=8/16` 出现的 `1/6` 次 429 来自常开 KV 块预算兜底 `kv_pool_busy`，用于防止 64 块 KV 池 OOM 演化成 5xx）。
> - **CPU-only 与噪声声明**：本机无 NVIDIA GPU（Paged KV 收益为宿主机 KV 块池内存复用 + 权重访存分摊，非显存碎片）；按 Spike Kill 1 结论，同机对比以相对改善幅度为主判据。

## 一、1 / 4 / 8 / 16 并发对照表（无准入控制 vs 准入控制）

| 策略 | 并发 | 200 成功 | 429 拒载 (p95 ms) | 5xx | Goodput (tok/s) | Client TTFT p50 / p95 (ms) | Service TTFT p50 / p95 (ms) | Client TPOT p50 / p95 (ms) | Peak RSS (MiB) | KV 泄漏 |
|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 无控队列 (`max_q=32, fifo`) | **1** | 16/16 | 0 | **0** | **3.79** | 965.8 / **1976.5** | 960.5 / 1971.0 | 203.7 / 265.6 | 2472.6 | 0 |
| 无控队列 (`max_q=32, fifo`) | **4** | 16/16 | 0 | **0** | **6.07** | 2357.3 / **4967.7** | 1060.4 / 1948.5 | 535.0 / 723.5 | 2113.6 | 0 |
| 无控队列 (`max_q=32, fifo`) | **8** | 15/16 | 1 (67.8ms) | **0** | **7.14** | 9914.7 / **12302.0** | 1086.8 / 1543.3 | 452.0 / 548.3 | 2153.1 | 0 |
| 无控队列 (`max_q=32, fifo`) | **16** | 10/16 | 6 (116.1ms) | **0** | **8.77** | 8676.3 / **15750.7** | 640.0 / 1174.7 | 378.0 / 467.7 | 2135.8 | 0 |
| 准入控制 (`max_q=2, slo=4s, sjf`) | **1** | 16/16 | 0 | **0** | **5.27** | 750.6 / **1198.8** | 747.1 / 1195.5 | 149.7 / 167.2 | 2154.4 | 0 |
| 准入控制 (`max_q=2, slo=4s, sjf`) | **4** | 16/16 | 0 | **0** | **7.35** | 1712.4 / **4594.4** | 920.5 / 1714.9 | 451.1 / 557.8 | 2154.5 | 0 |
| 准入控制 (`max_q=2, slo=4s, sjf`) | **8** | 4/16 | 12 (38.2ms) | **0** | **7.66** | 1857.3 / **3849.4** | 866.6 / 1609.3 | 433.1 / 505.7 | 2099.6 | 0 |
| 准入控制 (`max_q=2, slo=4s, sjf`) | **16** | 4/16 | 12 (75.8ms) | **0** | **7.74** | 1782.7 / **3522.3** | 807.1 / 1401.3 | 432.4 / 500.5 | 2101.5 | 0 |

## 二、容量上限与 429 准入策略建议（4 核 CPU，Qwen2.5-0.5B fp32）

- **稳定容量上限**：`max_batch_size = 4`（`c=1` 与 `c=4` 全部 `16/16` 零拒载完成，`goodput = 5.27 -> 7.35 tok/s`，TTFT p95 控制在 `1.20–4.59s`）；一旦并发越过 `c=4` 进入 `c=8 / c=16`，无控排队会让 Client TTFT p95 失控至 `12.30s / 15.75s`。
- **推荐 429 准入配置**：`max_batch=4` + `max_queue=2`（硬上限 `max_in_flight=6`）+ `max_est_wait_ms=4000`（EWMA 预测排队时间门禁）+ `committed_kv_blocks <= pool.num_blocks` + `queue_policy=sjf`（带老化防饥饿），将 `c=8 / c=16` 已准入请求的 TTFT p95 稳定压在 `3.85s / 3.52s`（下降 `68.7% / 77.6%`），同时保持 Goodput `7.66–7.74 tok/s`、`5xx = 0`、`leaked_blocks = 0`。
- **客户端退避契约**：所有 429 响应均携带 `Retry-After`（按 EWMA 预测波次释放秒数向上取整）与 `X-Reject-Reason`（`queue_full` / `slo_wait_exceeded` / `kv_pool_busy`），客户端按 `Retry-After` 退避重试即可避免雪崩且无 `5xx`。

## 三、线上态故障注入实测（5/5 PASS，全部零泄漏）

| 故障场景 | 注入方式 | 实测观测结果 | KV 泄漏块 | 结果 |
|---|---|---|---:|---|
| `reject_oversized_413` | prompt_len=2048 + gen=8 > pool capacity (64*16=1024 tok) | HTTP `413` (`prompt_exceeds_kv_pool`), 拒绝计数 `1` | 0 | √ PASS |
| `reject_queue_full_429` | max_batch=4, max_queue=1 (max_in_flight=5), 8 concurrent requests | `3` 次 HTTP `429` (`queue_full`), `5` 条 200 完成, `5xx=0` | 0 | √ PASS |
| `reject_slo_wait_429` | max_queue=8, max_est_wait_ms=2000ms, 8 concurrent (gen=16) | `4` 次 HTTP `429` (`slo_wait_exceeded`), `4` 条 200 完成, `5xx=0` | 0 | √ PASS |
| `request_timeout_eviction` | prompt_len=128, gen=20, timeout_s=1.0 | SSE `event: error` (`request_timeout`), 超时前吐 `1` tok, 计数 `1` | 0 | √ PASS |
| `client_disconnect_mid_stream` | prompt_len=64, gen=32, client closes TCP after 2 tokens | 收 `2` tok 硬断 TCP，回收计数 `1`，后续正常请求 `ok=True` | 0 | √ PASS |
