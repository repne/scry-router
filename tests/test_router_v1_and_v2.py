"""Tests for ScryRouter across Scry v1, Scry v2, and layer-truncated / head-chopped variants."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from scry_router import RouteResult, ScryRouter
from tests.conftest import (
    make_sample_candidates,
    make_tiny_scry_model,
    write_test_bf16_checkpoint,
)


@pytest.mark.parametrize("version", ["v1", "v2"])
def test_router_fast_and_order_invariant_modes(version: str) -> None:
    model = make_tiny_scry_model(version=version, seed=21)
    router = ScryRouter.from_model(model, mode="fast")
    assert router.version == version

    cands = make_sample_candidates(10)
    q = "Where was the director of Inception born?"

    out_fast = router.route(q, cands, operating_point="always_escalate")
    assert isinstance(out_fast, RouteResult)
    assert out_fast.selected_indices == out_fast["selected_indices"]
    assert out_fast.selected_texts == out_fast["selected_texts"]
    assert out_fast.version == version
    assert out_fast.stop_search is False
    assert len(out_fast.scores) == 10
    assert len(out_fast.probs) == 10

    if version == "v1":
        assert out_fast.selection_policy == "head1a_dynamic"
        assert not router.has_set_head
    else:
        assert out_fast.selection_policy == "head1b_f1"
        assert router.has_set_head
        assert len(out_fast["top8_indices"]) == 8

    out_fwd = router.route(q, cands, mode="order_invariant")
    out_rev = router.route(q, list(reversed(cands)), mode="order_invariant")
    rev_aligned = list(reversed(out_rev.scores))
    for sf, sr in zip(out_fwd.scores, rev_aligned):
        assert abs(sf - sr) < 1e-4
    assert abs(out_fwd.suff_logit - out_rev.suff_logit) < 1e-4


def test_v2_selection_policies_and_operating_points() -> None:
    model = make_tiny_scry_model(version="v2", seed=31)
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

    v1_router = ScryRouter.from_model(make_tiny_scry_model(version="v1", seed=31))
    with pytest.raises(ValueError, match="Scry v2"):
        v1_router.route(q, cands, selection_policy="head1b_f1")


@pytest.mark.parametrize("version", ["v1", "v2"])
def test_route_batch_matches_single_pool_route_fp32(version: str) -> None:
    model = make_tiny_scry_model(version=version, seed=41)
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


@pytest.mark.parametrize("version", ["v1", "v2"])
def test_bf16_checkpoint_reload_and_layer_truncation(version: str, tmp_path: Path) -> None:
    model = make_tiny_scry_model(version=version, num_hidden_layers=12, seed=55)
    router = ScryRouter.from_model(model)
    cands = make_sample_candidates(9)
    q = "Where was the director of Inception born?"
    out_before = router.route(q, cands)

    ckpt_dir = write_test_bf16_checkpoint(model, tmp_path / f"ckpt_{version}")
    reloaded = ScryRouter.from_pretrained(
        ckpt_dir,
        quantization="auto",
        dtype=torch.float32,
        tokenizer=model.tokenizer,
        local_files_only=True,
    )
    assert reloaded.version == version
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

    # Also test chopping Head 1B on v2 (Head-1A-only truncated mode)
    if version == "v2":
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

    model = make_tiny_scry_model(version="v2", seed=63)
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
    model_v2 = make_tiny_scry_model(version="v2", num_hidden_layers=12, seed=79)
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

