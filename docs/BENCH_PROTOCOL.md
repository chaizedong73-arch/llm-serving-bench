# Benchmark protocol

All numbers in this repo come from logs under `logs/`. Rules that make runs comparable:

## Fixed settings
- **Model**: `Qwen/Qwen2.5-0.5B-Instruct` (fp32). TinyLlama-1.1B is kept as an optional second point.
- **Decoding**: pure greedy (`do_sample=False`, `repetition_penalty=1.0`, `argmax`), EOS ignored, fixed output length.
  Explicitly setting `repetition_penalty=1.0` overrides `generation_config.json` (`1.1`) so `HF model.generate`
  matches custom greedy loops token-for-token.
- **Prompts**: built from a fixed in-repo corpus and truncated to exact token counts
  (`bench/prompts.py`), including heterogeneous prompt-length distributions (`[32,128,64,192,48,160,96,224]`).
- **Warmup**: at least 1 unrecorded request per configuration (page cache and thread pool warm).
- **Threads**: recorded per run (`torch.get_num_threads()`); never compare runs with different counts.

## CPU-only boundary
- This machine has **no NVIDIA GPU** (`torch_cuda_available=false`).
- On CPU-only host RAM, Paged KV gains come from **host memory reuse** (fixed pre-allocated KV block pool recycled immediately upon request completion, avoiding per-step `torch.cat` reallocations) and continuous-batching weight-read amortization — **NOT** GPU VRAM fragmentation elimination.
- Any Triton/CUDA GPU numbers must come from Colab T4 and be labelled separately.

## Metric definitions
| Metric | Definition | Where measured |
|---|---|---|
| TTFT | request start → first generated token available | prefill forward pass, `perf_counter` |
| TPOT | (last token time − first token time) / (gen_tokens − 1) | decode loop |
| token latency list | TTFT + each decode step gap | per request |
| E2E | request start → last token computed | per request |
| throughput | gen_tokens / E2E (per request); ×batch for static batching | derived from log |
| peak RSS | process RSS sampled every 20 ms during the request (psutil) | `RssSampler` |
| KV cache bytes | sum of `numel * element_size` over cache tensors after prefill+decode | `kv_cache_bytes()` |

p50/p95 across repetitions are reported by `bench/summarize.py` (numpy linear interpolation).

## What this baseline is and is not
- `sequential` mode = one request at a time with a standard per-request KV cache. No paging,
  no scheduling, no batching. It is the reference that Paged KV + continuous batching must beat.
- `static_batch` mode = N same-length prompts padded into one batch and decoded together.
  It shows the naive batching ceiling; it cannot admit or evict requests mid-flight.
- CPU-only machine, no NVIDIA GPU. Any Triton/CUDA numbers must come from Colab T4 and be
  labelled as such.
