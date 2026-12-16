# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Tests for 4-bit SWAR-FP8 TurboQuant inside Batched RPA (SEQ_ALONG_LANE)."""

from __future__ import annotations

import math
import time

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from vllm_torchtpu.kernels.experimental.batched_rpa import configs
from vllm_torchtpu.kernels.experimental.batched_rpa import wrapper as rpa_batched
from vllm_torchtpu.layers.core import turboquant as tq


def _cosine_and_rel_l2(got: np.ndarray, ref: np.ndarray) -> tuple[float, float]:
    got_f = got.astype(np.float64).reshape(-1)
    ref_f = ref.astype(np.float64).reshape(-1)
    cos = float(
        np.dot(got_f, ref_f) / (np.linalg.norm(got_f) * np.linalg.norm(ref_f) + 1e-12)
    )
    rel_l2 = float(np.linalg.norm(got_f - ref_f) / (np.linalg.norm(ref_f) + 1e-12))
    return cos, rel_l2


def _causal_gqa_ref(
    q: jax.Array,  # [T_q, H_q, D]
    k: jax.Array,  # [T_kv, H_kv, D]
    v: jax.Array,  # [T_kv, H_kv, D]
    q_offset: int,
    sm_scale: float,
) -> jax.Array:
    """Exact fp32 causal GQA attention reference for a single sequence."""
    t_q, h_q, d = q.shape
    t_kv, h_kv, _ = k.shape
    group = h_q // h_kv
    q_g = q.astype(jnp.float32).reshape(t_q, h_kv, group, d)
    k_f = k.astype(jnp.float32)
    v_f = v.astype(jnp.float32)
    scores = jnp.einsum("thgd,shd->hgts", q_g, k_f)
    scores = scores * sm_scale
    q_pos = q_offset + jnp.arange(t_q)[:, None]
    k_pos = jnp.arange(t_kv)[None, :]
    scores = jnp.where(k_pos <= q_pos, scores, -1e30)
    probs = jax.nn.softmax(scores, axis=-1)
    out = jnp.einsum("hgts,shd->thgd", probs, v_f)
    return out.reshape(t_q, h_q, d)


@pytest.mark.parametrize("head_dim", [128, 256])
def test_swar_fp8_roundtrip(head_dim: int) -> None:
    """SWAR-FP8 quantize/dequant preserves outlier-heavy KV vectors accurately."""
    rng = np.random.default_rng(42 + head_dim)
    x = rng.standard_normal((64, 4, head_dim)).astype(np.float32)
    # Inject heavy channel outliers (like RoPE / QK-norm activations).
    x[:, :, 0] *= 25.0
    x[:, :, head_dim // 2] *= 18.0
    tables = tq.make_swar_fp8_tables(head_dim)
    packed, scale = tq.quantize_swar_fp8_per_token(jnp.asarray(x), tables)
    assert packed.dtype == jnp.uint8
    assert packed.shape == (64, 4, head_dim // 2)
    assert scale.dtype == jnp.bfloat16
    assert scale.shape == (64, 4)

    recon = np.asarray(tq.dequant_swar_fp8_per_token_ref(packed, scale, tables))
    cos, rel_l2 = _cosine_and_rel_l2(recon, x)
    assert cos > 0.992, f"head_dim={head_dim}: cos={cos:.6f}"
    assert rel_l2 < 0.13, f"head_dim={head_dim}: rel_l2={rel_l2:.6f}"


@pytest.mark.parametrize(
    ("num_q_heads", "num_kv_heads", "head_dim"),
    [
        (32, 4, 128),  # Qwen3-30B shape
        (4, 1, 256),  # Qwen3.5-397B TP=8 shape
    ],
)
def test_batched_rpa_turboquant_prefill_then_decode(
    num_q_heads: int,
    num_kv_heads: int,
    head_dim: int,
) -> None:
    """Prefill then decode with Batched RPA SWAR-FP8 matches exact dequant ref."""
    if jax.default_backend() != "tpu":
        pytest.skip("Requires TPU")
    page_size = 256
    prefill_len = 300
    decode_len = 1
    num_seqs = 2
    pages_per_seq = 4
    total_pages = num_seqs * pages_per_seq
    sm_scale = 1.0 / math.sqrt(head_dim)
    tables = tq.make_swar_fp8_tables(head_dim)
    h_mat = jnp.asarray(tables.hadamard)

    rng = np.random.default_rng(100 + head_dim)
    q_pre = rng.standard_normal((num_seqs * prefill_len, num_q_heads, head_dim)).astype(
        np.float32
    )
    k_pre = rng.standard_normal(
        (num_seqs * prefill_len, num_kv_heads, head_dim)
    ).astype(np.float32)
    v_pre = rng.standard_normal(
        (num_seqs * prefill_len, num_kv_heads, head_dim)
    ).astype(np.float32)
    # Add outliers to verify Hadamard rotation handles them cleanly.
    k_pre[:, :, 0] *= 15.0
    v_pre[:, :, 1] *= 12.0

    q_dec = rng.standard_normal((num_seqs * decode_len, num_q_heads, head_dim)).astype(
        np.float32
    )
    k_dec = rng.standard_normal((num_seqs * decode_len, num_kv_heads, head_dim)).astype(
        np.float32
    )
    v_dec = rng.standard_normal((num_seqs * decode_len, num_kv_heads, head_dim)).astype(
        np.float32
    )

    kv_cache_shape = rpa_batched.get_kv_cache_shape(
        total_num_pages=total_pages,
        page_size=page_size,
        actual_num_kv_heads=num_kv_heads,
        actual_head_dim=head_dim // 2,
        kv_dtype=jnp.uint8,
        kv_layout=configs.KVLayout.SEQ_ALONG_LANE,
        use_per_token_scale=True,
        scale_dtype=jnp.bfloat16,
    )
    kv_cache = jnp.zeros(kv_cache_shape, dtype=jnp.uint8)
    page_indices = jnp.arange(total_pages, dtype=jnp.int32)

    # Step 1: Prefill both sequences.
    q_pre_j = jnp.asarray(q_pre, dtype=jnp.bfloat16)
    k_pre_u8, k_pre_sc = tq.quantize_swar_fp8_per_token(jnp.asarray(k_pre), tables)
    v_pre_u8, v_pre_sc = tq.quantize_swar_fp8_per_token(jnp.asarray(v_pre), tables)
    q_pre_rot = tq.rotate(q_pre_j, h_mat).astype(jnp.bfloat16)

    out_pre_rot, kv_cache = rpa_batched.ragged_paged_attention(
        q_pre_rot,
        k_pre_u8,
        v_pre_u8,
        kv_cache,
        jnp.array([prefill_len, prefill_len], dtype=jnp.int32),
        page_indices,
        jnp.array([0, prefill_len, 2 * prefill_len], dtype=jnp.int32),
        jnp.array([0, 0, num_seqs], dtype=jnp.int32),
        sm_scale=sm_scale,
        use_per_token_scale=True,
        per_token_scale_dtype=jnp.bfloat16,
        dynamic_k_scale=k_pre_sc,
        dynamic_v_scale=v_pre_sc,
        kv_layout=configs.KVLayout.SEQ_ALONG_LANE,
        turboquant=True,
    )
    out_pre = np.asarray(tq.rotate(out_pre_rot, h_mat).astype(jnp.float32))

    # Step 2: Decode 1 token per sequence reading back from kv_cache.
    q_dec_j = jnp.asarray(q_dec, dtype=jnp.bfloat16)
    k_dec_u8, k_dec_sc = tq.quantize_swar_fp8_per_token(jnp.asarray(k_dec), tables)
    v_dec_u8, v_dec_sc = tq.quantize_swar_fp8_per_token(jnp.asarray(v_dec), tables)
    q_dec_rot = tq.rotate(q_dec_j, h_mat).astype(jnp.bfloat16)

    out_dec_rot, _ = rpa_batched.ragged_paged_attention(
        q_dec_rot,
        k_dec_u8,
        v_dec_u8,
        kv_cache,
        jnp.array([prefill_len + 1, prefill_len + 1], dtype=jnp.int32),
        page_indices,
        jnp.array([0, 1, 2], dtype=jnp.int32),
        jnp.array([num_seqs, num_seqs, num_seqs], dtype=jnp.int32),
        sm_scale=sm_scale,
        use_per_token_scale=True,
        per_token_scale_dtype=jnp.bfloat16,
        dynamic_k_scale=k_dec_sc,
        dynamic_v_scale=v_dec_sc,
        kv_layout=configs.KVLayout.SEQ_ALONG_LANE,
        turboquant=True,
    )
    out_dec = np.asarray(tq.rotate(out_dec_rot, h_mat).astype(jnp.float32))

    # Compare against both exact dequantized ref and unquantized bf16 ref.
    k_pre_dq = tq.dequant_swar_fp8_per_token_ref(k_pre_u8, k_pre_sc, tables)
    v_pre_dq = tq.dequant_swar_fp8_per_token_ref(v_pre_u8, v_pre_sc, tables)
    k_dec_dq = tq.dequant_swar_fp8_per_token_ref(k_dec_u8, k_dec_sc, tables)
    v_dec_dq = tq.dequant_swar_fp8_per_token_ref(v_dec_u8, v_dec_sc, tables)

    for s in range(num_seqs):
        sl = slice(s * prefill_len, (s + 1) * prefill_len)
        ref_pre_dq = np.asarray(
            _causal_gqa_ref(q_pre_j[sl], k_pre_dq[sl], v_pre_dq[sl], 0, sm_scale)
        )
        ref_pre_fp = np.asarray(
            _causal_gqa_ref(
                q_pre_j[sl],
                jnp.asarray(k_pre[sl]),
                jnp.asarray(v_pre[sl]),
                0,
                sm_scale,
            )
        )
        cos_dq, l2_dq = _cosine_and_rel_l2(out_pre[sl], ref_pre_dq)
        cos_fp, _ = _cosine_and_rel_l2(out_pre[sl], ref_pre_fp)
        assert cos_dq > 0.999 and l2_dq < 0.04, (
            f"prefill seq {s} vs dequant ref: cos={cos_dq:.6f}, rel_l2={l2_dq:.6f}"
        )
        assert cos_fp > 0.95, f"prefill seq {s} vs bf16 ref: cos={cos_fp:.6f}"

        k_all_dq = jnp.concatenate([k_pre_dq[sl], k_dec_dq[s : s + 1]], axis=0)
        v_all_dq = jnp.concatenate([v_pre_dq[sl], v_dec_dq[s : s + 1]], axis=0)
        k_all_fp = jnp.concatenate(
            [jnp.asarray(k_pre[sl]), jnp.asarray(k_dec[s : s + 1])], axis=0
        )
        v_all_fp = jnp.concatenate(
            [jnp.asarray(v_pre[sl]), jnp.asarray(v_dec[s : s + 1])], axis=0
        )
        ref_dec_dq = np.asarray(
            _causal_gqa_ref(
                q_dec_j[s : s + 1], k_all_dq, v_all_dq, prefill_len, sm_scale
            )
        )
        ref_dec_fp = np.asarray(
            _causal_gqa_ref(
                q_dec_j[s : s + 1], k_all_fp, v_all_fp, prefill_len, sm_scale
            )
        )
        cos_dq, l2_dq = _cosine_and_rel_l2(out_dec[s : s + 1], ref_dec_dq)
        cos_fp, _ = _cosine_and_rel_l2(out_dec[s : s + 1], ref_dec_fp)
        assert cos_dq > 0.999 and l2_dq < 0.04, (
            f"decode seq {s} vs dequant ref: cos={cos_dq:.6f}, rel_l2={l2_dq:.6f}"
        )
        assert cos_fp > 0.95, f"decode seq {s} vs bf16 ref: cos={cos_fp:.6f}"


def test_batched_rpa_turboquant_decode_latency_benchmark() -> None:
    """Measure Batched RPA FP8 vs SWAR-FP8 TQ decode latency on Qwen3.5 TP=8 shape."""
    if jax.default_backend() != "tpu":
        pytest.skip("Requires TPU")
    batch_size = 32
    kv_len = 8192
    page_size = 256
    num_q_heads = 4
    num_kv_heads = 1
    head_dim = 256
    pages_per_seq = kv_len // page_size
    total_pages = batch_size * pages_per_seq
    sm_scale = 1.0 / math.sqrt(head_dim)

    q = jnp.ones((batch_size, num_q_heads, head_dim), dtype=jnp.bfloat16)
    kv_lens = jnp.full((batch_size,), kv_len, dtype=jnp.int32)
    page_indices = jnp.arange(total_pages, dtype=jnp.int32)
    cu_q_lens = jnp.arange(batch_size + 1, dtype=jnp.int32)
    distribution = jnp.array([batch_size, batch_size, batch_size], dtype=jnp.int32)

    # FP8 baseline (SEQ_ALONG_LANE)
    fp8_shape = rpa_batched.get_kv_cache_shape(
        total_num_pages=total_pages,
        page_size=page_size,
        actual_num_kv_heads=num_kv_heads,
        actual_head_dim=head_dim,
        kv_dtype=jnp.float8_e4m3fn,
        kv_layout=configs.KVLayout.SEQ_ALONG_LANE,
    )
    fp8_cache = jnp.zeros(fp8_shape, dtype=jnp.float8_e4m3fn)
    k_fp8 = jnp.ones((batch_size, num_kv_heads, head_dim), dtype=jnp.float8_e4m3fn)
    v_fp8 = jnp.ones((batch_size, num_kv_heads, head_dim), dtype=jnp.float8_e4m3fn)

    def run_fp8(cache):
        return rpa_batched.ragged_paged_attention(
            q,
            k_fp8,
            v_fp8,
            cache,
            kv_lens,
            page_indices,
            cu_q_lens,
            distribution,
            sm_scale=sm_scale,
            kv_layout=configs.KVLayout.SEQ_ALONG_LANE,
        )

    # Warmup + time FP8
    for _ in range(3):
        out, fp8_cache = run_fp8(fp8_cache)
    out.block_until_ready()
    t0 = time.perf_counter()
    for _ in range(20):
        out, fp8_cache = run_fp8(fp8_cache)
    out.block_until_ready()
    fp8_us = (time.perf_counter() - t0) * 1e6 / 20

    # TQ SWAR-FP8 (SEQ_ALONG_LANE)
    tq_shape = rpa_batched.get_kv_cache_shape(
        total_num_pages=total_pages,
        page_size=page_size,
        actual_num_kv_heads=num_kv_heads,
        actual_head_dim=head_dim // 2,
        kv_dtype=jnp.uint8,
        kv_layout=configs.KVLayout.SEQ_ALONG_LANE,
        use_per_token_scale=True,
        scale_dtype=jnp.bfloat16,
    )
    tq_cache = jnp.zeros(tq_shape, dtype=jnp.uint8)
    k_u8 = jnp.zeros((batch_size, num_kv_heads, head_dim // 2), dtype=jnp.uint8)
    v_u8 = jnp.zeros((batch_size, num_kv_heads, head_dim // 2), dtype=jnp.uint8)
    k_sc = jnp.ones((batch_size, num_kv_heads), dtype=jnp.bfloat16)
    v_sc = jnp.ones((batch_size, num_kv_heads), dtype=jnp.bfloat16)

    def run_tq(cache):
        return rpa_batched.ragged_paged_attention(
            q,
            k_u8,
            v_u8,
            cache,
            kv_lens,
            page_indices,
            cu_q_lens,
            distribution,
            sm_scale=sm_scale,
            use_per_token_scale=True,
            per_token_scale_dtype=jnp.bfloat16,
            dynamic_k_scale=k_sc,
            dynamic_v_scale=v_sc,
            kv_layout=configs.KVLayout.SEQ_ALONG_LANE,
            turboquant=True,
        )

    for _ in range(3):
        out, tq_cache = run_tq(tq_cache)
    out.block_until_ready()
    t0 = time.perf_counter()
    for _ in range(20):
        out, tq_cache = run_tq(tq_cache)
    out.block_until_ready()
    tq_us = (time.perf_counter() - t0) * 1e6 / 20

    print(
        f"\n[Batched RPA Decode B={batch_size} kv_len={kv_len} D={head_dim}] "
        f"FP8={fp8_us:.1f} us, TQ-SWAR-FP8={tq_us:.1f} us "
        f"(ratio={tq_us / fp8_us:.3f}x)"
    )
    assert tq_us > 0 and fp8_us > 0
