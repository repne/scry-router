"""Tests for ScryRouter across Scry v2.1 and layer-truncated / head-chopped variants."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from scry_router import RouteResult, ScryConfig, ScryRouter
from tests.conftest import (
    make_sample_candidates,
    make_tiny_scry_model,
    write_test_bf16_checkpoint,
)


@pytest.mark.parametrize("use_set_head", [True, False])
def test_router_fast_mode_and_removed_v1_modes_rejected(use_set_head: bool) -> None:
    model = make_tiny_scry_model(use_set_head=use_set_head, seed=21)
    router = ScryRouter.from_model(model, mode="fast")
    assert router.version == "v2.1"

    cands = make_sample_candidates(10)
    q = "Where was the director of Inception born?"

    out_fast = router.route(q, cands, operating_point="always_escalate")
    assert isinstance(out_fast, RouteResult)
    assert out_fast.selected_indices == out_fast["selected_indices"]
    assert out_fast.selected_texts == out_fast["selected_texts"]
    assert out_fast.version == "v2.1"
    assert out_fast.stop_search is False
    assert len(out_fast.scores) == 10
    assert len(out_fast.probs) == 10

    if use_set_head:
        assert out_fast.selection_policy == "head1b_f1"
        assert router.has_set_head
        assert len(out_fast["top8_indices"]) == 8
    else:
        assert out_fast.selection_policy == "head1a_dynamic"
        assert not router.has_set_head

    # Removed v1 modes are rejected cleanly
    with pytest.raises(ValueError, match="mode"):
        router.route(q, cands, mode="order_invariant")
    with pytest.raises(ValueError, match="order_mode"):
        ScryConfig.from_dict({"order_mode": "query_prefix_repeat"})


def test_v2_selection_policies_and_operating_points() -> None:
    model = make_tiny_scry_model(use_set_head=True, seed=31)
    router = ScryRouter.from_model(model)
    cands = make_sample_candidates(10)
    q = "Where was the director of Inception born?"

    for pol in ("auto", "head1a_dynamic", "head1b_f1", "head1b_f2", "head1b_map", "top_k"):
        res = router.route(q, cands, selection_policy=pol, top_k=3)
        assert len(res.selected_indices) >= 1
        assert len(res.selected_texts) == len(res.selected_indices)

    res_fixed = router.route(q, cands, selection_policy="head1b_fixed_k", top_k=3)
    assert len(res_fixed.selected_indices) == 3

    res_always = router.route(q, cands, operating_point="always_escalate")
    assert res_always.stop_search is False
    res_bayes = router.route(q, cands, operating_point="bayes_prior_pi025")
    assert res_bayes.p_sufficient_operating < res_bayes.p_sufficient

    chopped_router = ScryRouter.from_model(make_tiny_scry_model(use_set_head=False, seed=31))
    with pytest.raises(ValueError, match="LinkSetHead"):
        chopped_router.route(q, cands, selection_policy="head1b_f1")


@pytest.mark.parametrize("use_set_head", [True, False])
def test_route_batch_matches_single_pool_route_fp32(use_set_head: bool) -> None:
    model = make_tiny_scry_model(use_set_head=use_set_head, seed=41)
    router = ScryRouter.from_model(model)

    qs = [
        "Where was the director of Inception born?",
        "Which river runs through Westminster?",
        "Short query?",
    ]
    pools = [
        make_sample_candidates(10),
        make_sample_candidates(6),
        make_sample_candidates(8),
    ]
    singles = [router.route(q, p) for q, p in zip(qs, pools)]
    batched = router.route_batch(qs, pools, batch_size=2)
    assert len(batched) == len(singles)

    for s, b in zip(singles, batched):
        assert s.selected_indices == b.selected_indices
        torch.testing.assert_close(
            torch.tensor(s.scores), torch.tensor(b.scores), atol=1e-4, rtol=1e-4
        )
        assert abs(s.suff_logit - b.suff_logit) < 1e-4


@pytest.mark.parametrize("use_set_head", [True, False])
def test_bf16_checkpoint_reload_and_layer_truncation(use_set_head: bool, tmp_path: Path) -> None:
    model = make_tiny_scry_model(use_set_head=use_set_head, num_hidden_layers=12, seed=55)
    router = ScryRouter.from_model(model)
    cands = make_sample_candidates(9)
    q = "Where was the director of Inception born?"
    out_before = router.route(q, cands)

    ckpt_dir = write_test_bf16_checkpoint(model, tmp_path / f"ckpt_sh_{int(use_set_head)}")
    reloaded = ScryRouter.from_pretrained(
        ckpt_dir,
        quantization="auto",
        dtype=torch.float32,
        tokenizer=model.tokenizer,
        local_files_only=True,
    )
    assert reloaded.version == "v2.1"
    assert reloaded.num_layers == 12
    out_after = reloaded.route(q, cands)
    torch.testing.assert_close(
        torch.tensor(out_before.scores), torch.tensor(out_after.scores), atol=1e-5, rtol=1e-5
    )

    # Head-chopped / layer-truncated load: 8 layers (2 FullAttn instead of 3)
    trunc = ScryRouter.from_pretrained(
        ckpt_dir,
        quantization="auto",
        dtype=torch.float32,
        tokenizer=model.tokenizer,
        local_files_only=True,
        num_layers=8,
    )
    assert trunc.num_layers == 8
    assert trunc.memory_footprint_mb()["total_bytes"] < reloaded.memory_footprint_mb()["total_bytes"]
    out_trunc = trunc.route(q, cands)
    assert len(out_trunc.scores) == 9 and len(out_trunc.selected_indices) >= 1

    # Also test chopping Head 1B on full v2 (Head-1A-only truncated mode)
    if use_set_head:
        trunc_h1a = ScryRouter.from_pretrained(
            ckpt_dir,
            quantization="auto",
            dtype=torch.float32,
            tokenizer=model.tokenizer,
            local_files_only=True,
            num_layers=8,
            use_set_head=False,
        )
        assert not trunc_h1a.has_set_head
        out_h1a = trunc_h1a.route(q, cands)
        assert out_h1a.selection_policy == "head1a_dynamic"
        assert len(out_h1a.selected_indices) >= 1


def test_router_thread_safe_and_non_mutating_flex() -> None:
    from concurrent.futures import ThreadPoolExecutor

    model = make_tiny_scry_model(use_set_head=True, seed=63)
    router = ScryRouter.from_model(model)
    assert router.config.cand_bi_use_flex is False

    q_a = "Where was the director of Inception born?"
    q_b = "Which river runs through Westminster?"
    cands_a = make_sample_candidates(8)
    cands_b = list(reversed(make_sample_candidates(6)))

    exp_a = router.route(q_a, cands_a, cand_bi_use_flex=True)
    exp_b = router.route(q_b, cands_b, cand_bi_use_flex=False)
    assert router.config.cand_bi_use_flex is False

    def _run(i: int) -> tuple[int, list[float], list[int]]:
        if i % 2 == 0:
            res = router.route(q_a, cands_a, cand_bi_use_flex=True)
        else:
            res = router.route(q_b, cands_b, cand_bi_use_flex=False)
        return i, res.scores, res.selected_indices

    with ThreadPoolExecutor(max_workers=4) as pool:
        for i, scores, sel in pool.map(_run, range(12)):
            ref = exp_a if i % 2 == 0 else exp_b
            assert sel == ref.selected_indices
            torch.testing.assert_close(
                torch.tensor(scores), torch.tensor(ref.scores), atol=1e-5, rtol=1e-5
            )
    assert router.config.cand_bi_use_flex is False


def test_cpu_default_dtype_and_truncation_guardrails(tmp_path: Path) -> None:
    model_v2 = make_tiny_scry_model(use_set_head=True, num_hidden_layers=12, seed=79)
    ckpt_dir = write_test_bf16_checkpoint(model_v2, tmp_path / "ckpt_v2_guard")

    # Default dtype=None on CPU selects float32 automatically
    cpu_router = ScryRouter.from_pretrained(
        ckpt_dir,
        device="cpu",
        tokenizer=model_v2.tokenizer,
        local_files_only=True,
    )
    assert cpu_router.model.backbone_dtype == torch.float32

    # Truncating below first FullAttn layer (layer 3) raises ValueError
    with pytest.raises(ValueError, match="FullAttn"):
        ScryRouter.from_pretrained(
            ckpt_dir,
            device="cpu",
            tokenizer=model_v2.tokenizer,
            local_files_only=True,
            num_layers=3,
        )

    # Truncating to 1 FullAttn layer (num_layers=4) with LinkSetHead enabled raises ValueError
    with pytest.raises(ValueError, match="at least 2 FullAttn layers"):
        ScryRouter.from_pretrained(
            ckpt_dir,
            device="cpu",
            tokenizer=model_v2.tokenizer,
            local_files_only=True,
            num_layers=4,
        )

    # Chopping Head 1B allows num_layers=4 (1 FullAttn layer) cleanly
    h1a_4l = ScryRouter.from_pretrained(
        ckpt_dir,
        device="cpu",
        tokenizer=model_v2.tokenizer,
        local_files_only=True,
        num_layers=4,
        use_set_head=False,
    )
    assert h1a_4l.num_layers == 4
    assert not h1a_4l.has_set_head
    res = h1a_4l.route("Where was Nolan born?", make_sample_candidates(6))
    assert len(res.scores) == 6


@pytest.mark.parametrize("use_set_head", [True, False])
def test_empty_candidate_pools_single_and_batched(use_set_head: bool) -> None:
    model = make_tiny_scry_model(use_set_head=use_set_head, seed=83)
    router = ScryRouter.from_model(model)
    cands = make_sample_candidates(6)

    single_empty = router.route("Any question?", [])
    assert single_empty.selected_indices == []
    assert single_empty.selected_texts == []
    assert single_empty.scores == []
    assert single_empty.p_sufficient == 0.0
    assert single_empty.stop_search is False

    # All-empty batch must not crash in ScryHeads / LinkSetHead
    all_empty = router.route_batch(["q1", "q2"], [[], []])
    assert len(all_empty) == 2
    for res in all_empty:
        assert res.selected_indices == []
        assert res.p_sufficient == 0.0
        assert res.stop_search is False

    # Mixed empty + non-empty batch must preserve exact parity and never produce bogus set indices
    ref_non_empty = router.route("Where was Nolan born?", cands)
    mixed = router.route_batch(
        ["q_empty_1", "Where was Nolan born?", "q_empty_2"],
        [[], cands, []],
        batch_size=3,
    )
    assert len(mixed) == 3
    for empty_res in (mixed[0], mixed[2]):
        assert empty_res.selected_indices == []
        assert empty_res.p_sufficient == 0.0
        assert empty_res.stop_search is False
        assert "set_selected_f1" not in empty_res.extras
    assert mixed[1].selected_indices == ref_non_empty.selected_indices
    torch.testing.assert_close(
        torch.tensor(mixed[1].scores), torch.tensor(ref_non_empty.scores), atol=1e-4, rtol=1e-4
    )


@pytest.mark.parametrize("use_set_head", [True, False])
def test_return_token_scores_without_decode_spans_and_whitespace_cands(use_set_head: bool) -> None:
    model = make_tiny_scry_model(use_set_head=use_set_head, seed=85)
    router = ScryRouter.from_model(model)
    cands = make_sample_candidates(5)

    res = router.route(
        "Where was Nolan born?", cands, decode_spans=False, return_token_scores=True
    )
    assert res.bridge_terms == []
    assert res.spans == []
    assert "per_cand_token_scores" in res.extras
    assert len(res.extras["per_cand_token_scores"]) == 5

    res_b = router.route_batch(
        ["Where was Nolan born?"], [cands], decode_spans=False, return_token_scores=True
    )[0]
    assert res_b.bridge_terms == []
    assert res_b.spans == []
    assert len(res_b.extras["per_cand_token_scores"]) == 5

    # All-whitespace / empty-string candidates stay finite with no NaNs
    ws_res = router.route("Any question?", ["", "   "])
    assert len(ws_res.scores) == 2
    assert all(torch.isfinite(torch.tensor(ws_res.scores)).tolist())
    assert len(ws_res.selected_indices) >= 1


def test_missing_set_head_raises_and_validation_guardrails(tmp_path: Path) -> None:
    from scry_router import compute_bayes_prior_prob

    model_no_set = make_tiny_scry_model(use_set_head=False, num_hidden_layers=12, seed=87)
    ckpt_no_set = write_test_bf16_checkpoint(model_no_set, tmp_path / "ckpt_no_set")
    with pytest.raises(FileNotFoundError, match="scry_set_head.pt"):
        ScryRouter.from_pretrained(
            ckpt_no_set,
            device="cpu",
            tokenizer=model_no_set.tokenizer,
            local_files_only=True,
            use_set_head=True,
        )

    for bad_pi in (0.0, 1.0, -0.1, 1.5):
        with pytest.raises(ValueError, match="pi_live"):
            compute_bayes_prior_prob(0.5, pi_live=bad_pi)
        with pytest.raises(ValueError, match="pi_cal"):
            compute_bayes_prior_prob(0.5, pi_cal=bad_pi)

    # Extreme prior ratio must stay finite without OverflowError
    p_ext = compute_bayes_prior_prob(1e-6, pi_live=1e-9, pi_cal=1.0 - 1e-9)
    assert 0.0 <= p_ext <= 1.0

    router = ScryRouter.from_model(model_no_set)
    with pytest.raises(ValueError, match="top_k"):
        router.route("q", make_sample_candidates(4), selection_policy="top_k", top_k=0)


def test_single_and_mixed_hop_calibration_profiles_and_card_bias_override() -> None:
    from scry_router import ScryEnsemble
    from scry_router.config import MIXED_1HOP_SINGLETON_BIAS_FLOOR, SINGLE_HOP_SINGLETON_BIAS_FLOOR

    model = make_tiny_scry_model(use_set_head=True, seed=101)
    # Mimic shipped v2 checkpoint calibration (set_card_bias[0] = -6.0 from multi-hop tune)
    saved_bias = [-6.0, 0.0, 0.76, 6.0]
    with torch.no_grad():
        model.set_head.set_card_bias.copy_(torch.tensor(saved_bias, dtype=torch.float32))
        # Set tau_sel high so only 0/1 candidates exceed it, exercising min_dynamic_k=1 vs 2
        model.heads.tau_sel.fill_(0.9999)

    cands = make_sample_candidates(6)
    q = "Where was Christopher Nolan born?"

    router = ScryRouter.from_model(model)
    assert router.set_card_bias == pytest.approx(saved_bias)

    # Default keeps min_dynamic_k=2 for head1a_dynamic and original [-6, 0, 0.76, 6]
    out_def_1a = router.route(q, cands, selection_policy="head1a_dynamic")
    assert len(out_def_1a.selected_indices) == 2

    # mixed_1hop lifts min_dynamic_k to 1 and lifts set_card_bias[0] without mutating model weights
    out_mix_1a = router.route(
        q, cands, selection_policy="head1a_dynamic", calibration_profile="mixed_1hop"
    )
    assert len(out_mix_1a.selected_indices) == 1
    assert model.set_card_bias == pytest.approx(saved_bias)

    # Router-level profile sets effective set_card_bias cleanly without mutating model.set_card_bias
    router_mixed = ScryRouter.from_model(model, calibration_profile="mixed_1hop")
    assert router_mixed.set_card_bias == pytest.approx(
        [MIXED_1HOP_SINGLETON_BIAS_FLOOR, 0.0, 0.76, 6.0]
    )
    assert model.set_card_bias == pytest.approx(saved_bias)

    router_1h = ScryRouter.from_model(model, calibration_profile="single_hop")
    assert router_1h.set_card_bias == pytest.approx(
        [SINGLE_HOP_SINGLETON_BIAS_FLOOR, 0.0, 0.76, 6.0]
    )
    assert model.set_card_bias == pytest.approx(saved_bias)

    # Verify singleton probability strictly increases: default (-6.0) < mixed_1hop (-0.93) < single_hop (0.0)
    def _singleton_mass(res) -> float:
        return sum(s["prob"] for s in res.extras["set_top_subsets"] if len(s["cands"]) == 1)

    out_def = router.route(q, cands, selection_policy="head1b_map")
    out_mix = router_mixed.route(q, cands, selection_policy="head1b_map")
    out_1h_prof = router_1h.route(q, cands, selection_policy="head1b_map")
    assert _singleton_mass(out_def) < _singleton_mass(out_mix) < _singleton_mass(out_1h_prof)

    # Explicit set_card_bias favoring |S|=1 forces singleton MAP selection in route, route_batch, and ensemble
    strong_1h = [20.0, 0.0, 0.0, 0.0]
    out_1h = router.route(q, cands, selection_policy="head1b_map", set_card_bias=strong_1h)
    assert len(out_1h.selected_indices) == 1
    assert all(len(s["cands"]) == 1 for s in out_1h.extras["set_top_subsets"])
    assert model.set_card_bias == pytest.approx(saved_bias)

    out_1h_batch = router.route_batch(
        [q], [cands], selection_policy="head1b_map", set_card_bias=strong_1h
    )[0]
    assert out_1h_batch.selected_indices == out_1h.selected_indices

    ens = ScryEnsemble(router_1h, k_ens=2, seed=42)
    out_ens = ens.predict_pool(q, cands, set_card_bias=strong_1h)
    assert len(out_ens["set_selected_map"]) == 1
    assert len(out_ens["selected_dynamic"]) == 1

    # set_calibration_profile updates router defaults safely
    router.set_calibration_profile("single_hop")
    assert router.calibration_profile == "single_hop"
    assert router.set_card_bias[0] == pytest.approx(0.0)
    router.set_calibration_profile("default")
    assert router.set_card_bias == pytest.approx(saved_bias)

    # Validation guardrails
    with pytest.raises(ValueError, match="calibration_profile"):
        ScryRouter.from_model(model, calibration_profile="invalid")
    with pytest.raises(ValueError, match="length 4"):
        router.route(q, cands, set_card_bias=[0.0, 0.0])
    with pytest.raises(ValueError, match="finite"):
        router.route(q, cands, set_card_bias=[float("nan"), 0.0, 0.0, 0.0])

