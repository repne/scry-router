"""Tests for O(L) tail attention parity, renormalization, v2 bidirectional mask, and vectorized heads."""

from __future__ import annotations

import copy

import numpy as np
import torch

from scry_router.attention import (
    TailAttentionCollector,
    build_cand_bi_4d_mask,
    discover_qwen35_full_attn_layers,
    renormalize_tail_attention,
)
from scry_router.decoders import decode_glr_viterbi_span_multi
from scry_router.heads import compute_head_distribution_stats, pool_candidates_top_m
from tests.conftest import make_tiny_qwen35_lm


def test_tail_attention_matches_native_eager_attention_and_padding() -> None:
    lm = make_tiny_qwen35_lm(num_hidden_layers=4, full_attn_every=4, attn_implementation="eager")
    full_layers = discover_qwen35_full_attn_layers(lm)
    assert [idx for idx, _ in full_layers] == [3]
    attn_ref = copy.deepcopy(full_layers[0][1])

    bsz, seq_len, hidden = 2, 24, lm.config.hidden_size
    tail_positions = torch.tensor([[16, 17, 18, 19], [20, 21, 22, 23]], dtype=torch.long)
    attn_mask_2d = torch.ones((bsz, seq_len), dtype=torch.long)
    attn_mask_2d[0, 20:] = 0  # right-pad row 0

    torch.manual_seed(123)
    h_base = torch.randn(bsz, seq_len, hidden, dtype=torch.float32)
    pos_ids = torch.arange(seq_len, dtype=torch.long).view(1, 1, -1).expand(3, bsz, seq_len)
    cos, sin = lm.model.rotary_emb(h_base, pos_ids)

    min_v = torch.finfo(torch.float32).min
    causal = torch.triu(torch.full((seq_len, seq_len), min_v), diagonal=1)
    mask_4d = causal.view(1, 1, seq_len, seq_len).expand(bsz, 1, seq_len, seq_len).clone()
    mask_4d[0, :, :, 20:] = min_v

    _, eager_weights = attn_ref(h_base, (cos, sin), attention_mask=mask_4d)
    assert eager_weights is not None
    ref_tail = torch.stack([eager_weights[0, :, 16:20, :], eager_weights[1, :, 20:24, :]], dim=0)

    collector = TailAttentionCollector.attach(lm)
    collector.begin(tail_positions=tail_positions, attention_mask_2d=attn_mask_2d)
    _, _ = full_layers[0][1](h_base, (cos, sin), attention_mask=mask_4d)
    a_tail_col = collector.finish()[0]
    collector.detach()

    torch.testing.assert_close(a_tail_col, ref_tail, atol=1e-6, rtol=1e-5)
    assert float(a_tail_col[0, :, :, 20:].abs().max().item()) == 0.0
    for b in range(bsz):
        for r_i in range(4):
            q_abs = int(tail_positions[b, r_i].item())
            if q_abs + 1 < seq_len:
                assert float(a_tail_col[b, :, r_i, q_abs + 1 :].abs().max().item()) == 0.0


def test_renormalize_tail_attention_masks_non_candidates() -> None:
    torch.manual_seed(0)
    a1 = torch.softmax(torch.randn(2, 4, 4, 20), dim=-1)
    a2 = torch.softmax(torch.randn(2, 4, 4, 20), dim=-1)
    cand_mask = torch.zeros(2, 20, dtype=torch.bool)
    cand_mask[:, 3:12] = True
    r, _ = renormalize_tail_attention([a1, a2], cand_mask)
    assert r.shape == (2, 8, 20)
    assert float(r[:, :, :3].abs().max().item()) == 0.0
    assert float(r[:, :, 12:].abs().max().item()) == 0.0
    torch.testing.assert_close(r.sum(dim=-1), torch.ones(2, 8), atol=1e-5, rtol=1e-5)


def test_v2_cand_bi_3zone_mask_structure_and_padding() -> None:
    bsz, seq_len = 2, 14
    attention_mask = torch.zeros((bsz, seq_len), dtype=torch.long)
    attention_mask[0, :14] = 1
    attention_mask[1, :11] = 1

    token_to_cand = torch.full((bsz, seq_len), -1, dtype=torch.long)
    token_to_cand[0, 3:5] = 0
    token_to_cand[0, 6:9] = 1
    token_to_cand[1, 2:4] = 0
    token_to_cand[1, 5:7] = 1

    query_starts = torch.tensor([9, 7], dtype=torch.long)
    mask = build_cand_bi_4d_mask(token_to_cand, query_starts, attention_mask, as_bool=True)
    assert mask.shape == (bsz, 1, seq_len, seq_len)
    assert mask.dtype == torch.bool

    m0 = mask[0, 0]
    for q in range(3):
        for k in range(seq_len):
            assert bool(m0[q, k]) == (k <= q)
    for q in range(3, 9):
        for k in range(seq_len):
            assert bool(m0[q, k]) == (k < 9)
    for q in range(9, 14):
        for k in range(seq_len):
            assert bool(m0[q, k]) == (k <= q)

    m1 = mask[1, 0]
    assert not bool(m1[:11, 11:].any())
    assert bool(m1[4, 6]) and bool(m1[4, 2]) and not bool(m1[4, 7])
    for p in range(11, 14):
        assert bool(m1[p, p]) and int(m1[p].sum().item()) == 1


def test_vectorized_heads_and_numpy_glr_exact_parity() -> None:
    torch.manual_seed(7)
    bsz, n_heads, seq_len = 2, 4, 30
    s_t = torch.randn(bsz, seq_len)
    cand_spans = [[(0, 5), (6, 15), (16, 16), (17, 25)], [(0, 3), (4, 12)]]
    pooled = pool_candidates_top_m(s_t, cand_spans, top_m=4, tau=1.0)
    assert pooled.shape == (2, 4)
    assert float(pooled[0, 2].item()) == -1e4
    assert float(pooled[1, 2].item()) == -1e4
    assert float(pooled[1, 3].item()) == -1e4
    torch.testing.assert_close(
        pooled[0, 1], torch.logsumexp(torch.topk(s_t[0, 6:15], k=4).values, dim=-1), atol=1e-6, rtol=1e-6
    )
    torch.testing.assert_close(
        pooled[1, 0], torch.logsumexp(s_t[1, 0:3], dim=-1), atol=1e-6, rtol=1e-6
    )

    r = torch.softmax(torch.randn(bsz, n_heads, seq_len), dim=-1)
    cand_mask = torch.zeros(bsz, seq_len, dtype=torch.bool)
    t2c = torch.full((bsz, seq_len), -1, dtype=torch.long)
    valid_mask = torch.zeros(bsz, 4, dtype=torch.bool)
    for b, sp_b in enumerate(cand_spans):
        for k_i, (s, e) in enumerate(sp_b):
            valid_mask[b, k_i] = True
            if e > s:
                cand_mask[b, s:e] = True
                t2c[b, s:e] = k_i

    ent_a, t2_a, s6_a = compute_head_distribution_stats(
        r, cand_mask, cand_spans, pooled, valid_mask, token_to_cand=t2c
    )
    ent_b, t2_b, s6_b = compute_head_distribution_stats(
        r, cand_mask, cand_spans, pooled, valid_mask, token_to_cand=None
    )
    torch.testing.assert_close(ent_a, ent_b, atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(t2_a, t2_b, atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(s6_a, s6_b, atol=1e-6, rtol=1e-6)

    rng = np.random.default_rng(42)
    a0 = rng.uniform(0.001, 0.005, size=40).astype(np.float32)
    a1 = rng.uniform(0.001, 0.005, size=40).astype(np.float32)
    a1[12:16] = 0.20
    p_best, a_best, b_best, val = decode_glr_viterbi_span_multi([a0, a1], max_span_len=6)
    assert (p_best, a_best, b_best) == (1, 12, 15)
    assert val > 0.0
