"""Handwritten RMSNorm operator aligned against Qwen2RMSNorm (CPU-only).

Implements explicit fp32 variance accumulation + rsqrt normalization + affine
scaling without invoking torch.nn.functional.rms_norm.
"""
from __future__ import annotations

import torch


def handwritten_rmsnorm(
    x: torch.Tensor,
    weight: torch.Tensor,
    eps: float = 1e-6,
) -> torch.Tensor:
    """Explicit RMSNorm matching Qwen2RMSNorm's upcast/downcast precision contract."""
    if x.shape[-1] != weight.shape[0]:
        raise ValueError(f"hidden_size mismatch: x={x.shape[-1]}, weight={weight.shape[0]}")
    orig_dtype = x.dtype
    x_f32 = x.to(torch.float32)
    variance = (x_f32 * x_f32).mean(dim=-1, keepdim=True)
    x_norm = x_f32 * torch.rsqrt(variance + eps)
    return weight * x_norm.to(orig_dtype)
