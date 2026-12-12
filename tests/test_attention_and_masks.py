"""Tests for O(L) tail attention parity, renormalization, v2 bidirectional mask, and vectorized heads."""

from __future__ import annotations

import copy

import numpy as np
import torch

from scry_router.attention import (
    TailAttentionCollector,
    build_cand_bi_4d_mask,
    build_cand_bi_attention_mapping,
    discover_qwen35_full_attn_layers,
    renormalize_tail_attention,
)
from scry_router.decoders import (
    decode_glr_viterbi_span_multi,
    extract_adasparse_kept,
    extract_cand_frontier_bridge,
)
from scry_router.heads import ScryHeads, compute_head_distribution_stats, pool_candidates_top_m
from scry_router.set_head import SubsetTables, decode_from_log_probs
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


def test_cand_bi_flex_falls_back_cleanly_on_short_sequences() -> None:
    # Sequences shorter than FlexAttention BLOCK_SIZE=128 must use the dense 4D mask
    # (prevents Inductor decode-kernel crashes on short CUDA pools).
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    t2c = torch.full((1, 48), -1, dtype=torch.long, device=dev)
    t2c[:, 6:36] = 0
    qs = torch.tensor([36], dtype=torch.long, device=dev)
    am = torch.ones((1, 48), dtype=torch.long, device=dev)
    mapping = build_cand_bi_attention_mapping(
        token_to_cand=t2c,
        query_starts=qs,
        attention_mask_2d=am,
        dtype=torch.bfloat16,
        attn_implementation="sdpa",
        use_flex=True,
    )
    assert isinstance(mapping["full_attention"], torch.Tensor)
    assert mapping["full_attention"].shape == (1, 1, 48, 48)


def test_unicode_casefold_length_change_preserves_decoder_offsets() -> None:
    # Turkish capital 'İ' (U+0130, len 1) expands to 'i\u0307' (len 2) under .lower().
    # Multiple 'İ' characters previously shifted character offsets past the true token spans.
    txt = "\u0130 \u0130 \u0130 \u0130 Zorblax Aurelia"
    words = txt.split()
    spans = []
    pos = 0
    for w in words:
        s = txt.index(w, pos)
        spans.append((s, s + len(w)))
        pos = s + len(w)

    attn = np.array([0.01, 0.01, 0.01, 0.01, 0.90, 0.06], dtype=np.float32)
    kept, _, _ = extract_adasparse_kept("Which city?", [txt], [spans], [attn], w_right=0)
    assert kept and kept[0][0] == "zorblax"

    # Also verify length mismatch len(c_spans) > len(w_vec) does not raise IndexError
    kept_short, _, _ = extract_adasparse_kept("Which city?", [txt], [spans], [attn[:5]], w_right=0)
    assert kept_short and kept_short[0][0] == "zorblax"

    # And frontier hard-masking respects exact offsets after expanding Unicode chars
    logits = np.array([0.1, 0.1, 0.1, 0.1, 8.0, 5.0], dtype=np.float32)
    kept_f, span_f = extract_cand_frontier_bridge(
        txt, spans, logits, queried_terms={"zorblax"}, question="Which city?"
    )
    assert all(w != "zorblax" for w, _ in kept_f)
    assert any(w == "aurelia" for w, _ in kept_f)
    assert "aurelia" in span_f.lower()


def test_empty_heads_and_set_head_decode_guardrails() -> None:
    heads = ScryHeads(hidden_size=16, num_full_layers=2, num_heads_per_layer=2)
    r = torch.zeros((2, 4, 10), dtype=torch.float32)
    h_suff = torch.randn((2, 16), dtype=torch.float32)
    cand_mask = torch.zeros((2, 10), dtype=torch.bool)
    cand_valid = torch.zeros((2, 0), dtype=torch.bool)
    out = heads(r, h_suff, cand_mask, cand_spans=[[], []], cand_valid_mask=cand_valid)
    assert out.cand_scores.shape == (2, 0)
    assert out.member_probs.shape == (2, 0)
    assert torch.isfinite(out.suff_probs).all()

    tables = SubsetTables(m=8, max_size=4)
    dec = decode_from_log_probs(
        log_probs=torch.full((tables.n_subsets,), -1e4),
        subset_valid=torch.zeros((tables.n_subsets,), dtype=torch.bool),
        pi=torch.zeros((8,), dtype=torch.long),
        slot_valid=torch.zeros((8,), dtype=torch.bool),
        tables=tables,
    )
    assert dec["top8_indices"] == []
    assert dec["set_selected_f1"] == []
    assert dec["set_selected_f2"] == []
    assert dec["set_selected_map"] == []
    assert dec["set_selected_by_k"] == {}
