"""Metric collection: TTFT, TPOT, throughput, memory, KV cache footprint.

Every number written by this module comes from a real run on this machine.
"""
from __future__ import annotations

import json
import threading
import time
from dataclasses import dataclass, asdict, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np


def percentile(values: list[float], q: float) -> float:
    """Linear-interpolated percentile (numpy default), returns nan for empty."""
    if not values:
        return float("nan")
    return float(np.percentile(np.asarray(values, dtype=float), q))


class RssSampler:
    """Sample process RSS in a background thread to capture the true peak."""

    def __init__(self, interval_s: float = 0.02) -> None:
        import psutil

        self._proc = psutil.Process()
        self._interval = interval_s
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self.peak_bytes = 0
        self.start_bytes = 0

    def _loop(self) -> None:
        while not self._stop.is_set():
            try:
                rss = self._proc.memory_info().rss
                self.peak_bytes = max(self.peak_bytes, rss)
            except Exception:
                pass
            self._stop.wait(self._interval)

    def __enter__(self) -> "RssSampler":
        import psutil

        self.start_bytes = psutil.Process().memory_info().rss
        self.peak_bytes = self.start_bytes
        self._thread.start()
        return self

    def __exit__(self, *exc: Any) -> None:
        self._stop.set()
        self._thread.join(timeout=2)


def kv_cache_bytes(cache: Any, dtype_bytes: int | None = None) -> int:
    """Total bytes held by the KV cache object (DynamicCache v4/v5 or legacy tuple)."""
    if cache is None:
        return 0
    total = 0
    seen = False

    def _add(t: Any) -> None:
        nonlocal total, seen
        if t is not None and hasattr(t, "numel") and hasattr(t, "element_size"):
            total += int(t.numel()) * int(t.element_size())
            seen = True

    layers = getattr(cache, "layers", None)
    key_cache = getattr(cache, "key_cache", None)
    value_cache = getattr(cache, "value_cache", None)
    if layers is not None:
        for layer in layers:
            k = getattr(layer, "keys", None)
            v = getattr(layer, "values", None)
            if k is not None or v is not None:
                _add(k)
                _add(v)
            elif isinstance(layer, (tuple, list)):
                for t in layer:
                    _add(t)
    elif key_cache is not None:
        for t in list(key_cache) + list(value_cache or []):
            _add(t)
    else:
        # legacy tuple: (layers) of (key, value) or list of tensors
        for layer in cache:
            if isinstance(layer, (tuple, list)):
                for t in layer:
                    _add(t)
            else:
                _add(layer)
    if not seen and dtype_bytes is not None:
        return 0
    return total


@dataclass
class RequestRecord:
    request_id: str
    mode: str
    batch_size: int
    prompt_tokens: int
    gen_tokens: int
    ttft_ms: float
    tpot_ms: float
    e2e_ms: float
    prefill_ms: float
    decode_ms: float
    token_latencies_ms: list[float] = field(default_factory=list)
    kv_cache_bytes: int = 0
    peak_rss_mb: float = 0.0
    rep: int = 0
    meta: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class RunResult:
    run_id: str
    started_at_utc: str
    env: dict[str, Any]
    config: dict[str, Any]
    load_ms: float
    rss_after_load_mb: float
    records: list[RequestRecord]

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["records"] = [r.to_dict() for r in self.records]
        return d


def new_run_id(prefix: str) -> str:
    return f"{prefix}_{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}"


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


def write_csv(path: Path, records: list[RequestRecord]) -> None:
    import csv

    path.parent.mkdir(parents=True, exist_ok=True)
    cols = [
        "request_id",
        "mode",
        "batch_size",
        "prompt_tokens",
        "gen_tokens",
        "ttft_ms",
        "tpot_ms",
        "e2e_ms",
        "prefill_ms",
        "decode_ms",
        "kv_cache_bytes",
        "peak_rss_mb",
        "rep",
    ]
    with path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=cols)
        w.writeheader()
        for r in records:
            row = r.to_dict()
            w.writerow({k: row[k] for k in cols})


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def timed(fn):
    t0 = time.perf_counter()
    out = fn()
    return out, (time.perf_counter() - t0) * 1000
