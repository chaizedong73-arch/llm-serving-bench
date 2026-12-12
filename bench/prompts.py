"""Deterministic prompt construction.

Prompt length is controlled at the token level so that TTFT/TPOT vs sequence
length curves are reproducible. The corpus is fixed text (no network, no
random sampling between runs) and token ids are identical on every run for the
same tokenizer.
"""
from __future__ import annotations

CORPUS = (
    "Serving a language model means turning a prompt into tokens one step at a "
    "time while keeping the key and value tensors of every layer close at hand. "
    "The prefill phase processes the whole prompt in parallel and produces the "
    "first token, so its latency shows up as time to first token. The decode "
    "phase then runs one forward pass per token, and its per-token latency is "
    "what users feel as smooth or janky streaming. Batching amortises weight "
    "reads across sequences, but naive static batching wastes slots on finished "
    "requests and pads variable length prompts, which is why continuous batching "
    "and paged attention were introduced. Memory is the other half of the story: "
    "weights are read once per step, while the key value cache grows with every "
    "token and every concurrent request, so cache layout decides how many "
    "sequences fit in the same footprint. A good benchmark therefore reports "
    "time to first token, time per output token, throughput in tokens per second, "
    "and peak resident memory, all measured on the same machine with the same "
    "tokenizer and the same greedy decoding settings. Numbers that come from a "
    "different prompt, a different batch shape, or a different thread count are "
    "not comparable, so every run log records those settings next to the result."
)


def token_ids_for_length(tokenizer, length: int) -> list[int]:
    """Return exactly ``length`` token ids drawn from the fixed corpus.

    Special tokens are excluded so the prompt length is exact.
    """
    if length <= 0:
        raise ValueError("length must be positive")
    ids = tokenizer(CORPUS, add_special_tokens=False)["input_ids"]
    if not ids:
        raise RuntimeError("tokenizer returned no ids for corpus")
    out: list[int] = []
    while len(out) < length:
        out.extend(ids)
    return out[:length]
