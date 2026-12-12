"""Unit tests for deterministic prompts, metric helpers, KV block pool reuse, and Paged GQA op."""
from __future__ import annotations

import math
import unittest

import torch
from transformers import DynamicCache

from bench.metrics import kv_cache_bytes, percentile
from bench.paged_attention_op import compute_errors, paged_gqa_decode_attention, pytorch_sdpa_reference
from bench.paged_kv import PagedKVPool
from bench.prompts import token_ids_for_length
from bench.rmsnorm_op import handwritten_rmsnorm


class _DummyTokenizer:
    def __call__(self, text: str, add_special_tokens: bool = False):
        words = text.split()
        return {"input_ids": list(range(1, len(words) + 1))}


class TestMetricsAndPrompts(unittest.TestCase):
    def test_percentile_basic(self):
        self.assertTrue(math.isnan(percentile([], 50)))
        self.assertAlmostEqual(percentile([10.0, 20.0, 30.0, 40.0], 50), 25.0)
        self.assertAlmostEqual(percentile([10.0, 20.0, 30.0, 40.0], 95), 38.5)

    def test_kv_cache_bytes_dynamic_cache(self):
        cache = DynamicCache()
        k = torch.zeros((1, 2, 16, 64), dtype=torch.float32)
        v = torch.zeros((1, 2, 16, 64), dtype=torch.float32)
        cache.update(k, v, layer_idx=0)
        cache.update(k, v, layer_idx=1)
        expected = 2 * (k.numel() * 4 + v.numel() * 4)
        self.assertEqual(kv_cache_bytes(cache), expected)

    def test_kv_cache_bytes_legacy_tuple(self):
        k = torch.zeros((2, 2, 8, 64), dtype=torch.float32)
        v = torch.zeros((2, 2, 8, 64), dtype=torch.float32)
        legacy = ((k, v), (k, v))
        self.assertEqual(kv_cache_bytes(legacy), 2 * (k.numel() * 4 + v.numel() * 4))

    def test_token_ids_exact_length(self):
        tok = _DummyTokenizer()
        ids = token_ids_for_length(tok, 512)
        self.assertEqual(len(ids), 512)
        self.assertEqual(ids, token_ids_for_length(tok, 512))
        with self.assertRaises(ValueError):
            token_ids_for_length(tok, 0)

    def test_paged_kv_pool_reuse_and_no_leak(self):
        pool = PagedKVPool(num_layers=2, num_blocks=4, num_kv_heads=2, block_size=8, head_dim=16)
        pool.allocate_request("r1", 16)  # 2 blocks
        pool.allocate_request("r2", 16)  # 2 blocks
        self.assertEqual(pool.used_blocks, 4)
        pool.free_request("r1")
        pool.allocate_request("r3", 16)  # reuses 2 blocks
        pool.free_request("r2")
        pool.free_request("r3")
        st = pool.stats()
        self.assertEqual(st["leaked_blocks"], 0)
        self.assertEqual(st["blocks_reused"], 2)
        self.assertEqual(st["total_allocs"], 6)

    def test_paged_gqa_op_matches_sdpa_fp32(self):
        gen = torch.Generator().manual_seed(7)
        q = torch.randn((3, 14, 64), generator=gen)
        k_pool = torch.randn((24, 2, 16, 64), generator=gen)
        v_pool = torch.randn((24, 2, 16, 64), generator=gen)
        block_tables = [[5, 1, 9], [2, 14, 0, 7, 3], [11]]
        seq_lens = [35, 70, 12]
        out = paged_gqa_decode_attention(q, k_pool, v_pool, block_tables, seq_lens)
        ref = pytorch_sdpa_reference(q, k_pool, v_pool, block_tables, seq_lens)
        errs = compute_errors(out, ref)
        self.assertLess(errs["max_abs_err"], 1e-5)
        self.assertLess(errs["l2_rel_err"], 1e-5)

    def test_handwritten_rmsnorm_matches_reference(self):
        gen = torch.Generator().manual_seed(11)
        x = torch.randn((2, 16, 64), generator=gen, dtype=torch.float32)
        w = torch.randn((64,), generator=gen, dtype=torch.float32)
        out = handwritten_rmsnorm(x, w, eps=1e-6)
        ref = torch.nn.functional.rms_norm(x, (64,), w, 1e-6)
        errs = compute_errors(out, ref)
        self.assertLess(errs["max_abs_err"], 1e-6)
        self.assertLess(errs["l2_rel_err"], 1e-6)


if __name__ == "__main__":
    unittest.main()
