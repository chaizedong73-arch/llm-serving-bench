# 三路 CPU 推理运行时同口径对照报告（HF / ONNX Runtime / llama.cpp vs 自研 Paged CB）

- **三元组（硬件 / 并发 / 输入分布）**：`AMD Ryzen 7 8745HS w/ Radeon 780M Graphics`（8P/16L, RAM 15.3 GB, **CPU-only**, `threads=4`） / 单机同模型 `Qwen2.5-0.5B-Instruct` / 异构输入 `[32, 64, 128, 192]`（4 请求，均值 104 tok，`gen=20`，纯 greedy `temperature=0, repetition_penalty=1.0`）
- **原始日志**：`logs/runtime_compare_t4/runtimes.json`（`run_id: runtime_compare_t4_20261212T124146Z`，ONNX 导出耗时 `64.38s`）

## 一、实测指标对照表

| 运行时路径 | 精度 | batch | 总耗时 (ms) | 系统吞吐 (tok/s) | 相对 HF b=1 | Service TTFT p50 / p95 (ms) | TPOT p50 / p95 (ms) | Peak RSS (MiB) | 与 HF 逐 token 一致 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| `hf_generate_b1_fp32` (PyTorch 2.15.0+cpu / HF) | float32 | 1 | 48625 | **1.65** | **1.00x** | 1781.4 / 2346.8 | 548.4 / 561.5 | 2110 | 基准 |
| `paged_cb_b4_fp32` (Self-built Paged KV + CB) | float32 | 4 | 25750 | **3.11** | **1.88x** | 2003.5 / 3288.8 | 1149.1 / 1282.4 | 2258 | 4/4 |
| `onnxruntime_b1_fp32` (ONNX Runtime 1.32.0 (CPUExecutionProvider)) | float32 | 1 | 31498 | **2.54** | **1.54x** | 931.5 / 1443.9 | 363.1 / 375.0 | 2697 | 4/4 |
| `llamacpp_b1_q4km` (llama.cpp (KoboldCpp v1.125.1 CPU)) | Q4_K_M (4-bit GGUF) | 1 | 10983 | **6.83** | **4.14x** | 841.7 / 998.8 | 107.6 / 121.2 | 589 | N/A (4-bit quantized) |

## 二、关键问题回答：为什么不直接用现成推理框架？

1. **对比 `llama.cpp`（Q4_K_M 4-bit GGUF）**：
   - 优势：4-bit 量化把权重访存从 ~2.0 GB 压至 ~0.49 GB，配合 C++ GGML 算子在单并发端侧聊天上吞吐领先 fp32 数量级且内存仅 ~0.5–0.7 GB；若目标是「单人离线端侧聊天」，直接用 `llama.cpp` 是工程最优解。
   - 局限：GGUF 4-bit 改变了数值精度（无法与 fp32 参考逐 token 严格对齐），且其 C++ 静态槽位引擎对自定义调度策略、块级 KV 复用率观测、EWMA SLO 429 准入门禁与手写 Python/Triton 算子原型实验不够透明。
2. **对比 `ONNX Runtime`（同精度 fp32）**：
   - 优势：同 fp32 精度下与 HF 逐 token 对齐，提供图融合（`ORT_ENABLE_ALL`）与跨平台 C++ 推理会话。
   - 局限：导出动态 KV-cache 计算图需要手动展平 48 个 `past_key_values` 张量并维护 `past_seq=0 -> total_seq` 动态轴；更重要的是 **ONNX Runtime 本身不包含 Paged KV 块池、迭代级连续批处理、SLO 准入控制或中途断连 KV 回收**，多并发服务仍需在其外层重写整套调度器。
3. **对比原生 `HF model.generate`（同精度 fp32）**：
   - 优势：零改造成本、生态默认基准。
   - 局限：无连续批处理、无预分配 KV 复用（每步 `DynamicCache` 重分配）、无队列背压与断连回收，并发到 `c=8/16` 时 TTFT p95 失控至 `12–16s`。
4. **本项目的工程定位**：不是拿 PyTorch CPU fp32 去和 C++ INT4 `llama.cpp` 拼单路绝对 tok/s，而是构建一套**可观测、可对齐、可压测、调度与准入机制与 GPU 引擎（vLLM/SGLang/TRT-LLM）同构的透明基准框架**——既能量化选型边界（何时选 `llama.cpp`、何时选 ORT、何时需要连续批处理+准入控制），也能把这套 Paged KV / 算子对齐 / 429 门禁直接迁移到 GPU 推理研发岗。
