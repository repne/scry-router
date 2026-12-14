"""Tests for Scry v2.1 5-fold OOF Clopper-Pearson Head-2 calibration, 3-tier profiles, & adaptive retrieval."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import pytest
import torch

from scry_router import (
    BUILTIN_V21_CALIBRATION_PROFILES,
    BM25Index,
    MultiHopRetriever,
    RouteResult,
    ScryEnsemble,
    ScryRouter,
    cli,
    clopper_pearson_lower_bound,
    fit_oof_head2_platt_clopper_pearson,
    regularized_incomplete_beta,
    resolve_calibration_profile,
)
from scry_router.config import (
    CALIBRATION_PROFILES_SCHEMA_VERSION,
    MIXED_1HOP_SINGLETON_BIAS_FLOOR,
    SINGLE_HOP_SINGLETON_BIAS_FLOOR,
)
from tests.conftest import (
    make_sample_candidates,
    make_tiny_scry_model,
    write_test_bf16_checkpoint,
    write_test_packed_checkpoint,
)


def test_clopper_pearson_exact_beta_quantiles_and_guardrails() -> None:
    assert clopper_pearson_lower_bound(0, 100, alpha=0.10) == 0.0
    assert clopper_pearson_lower_bound(0, 0, alpha=0.10) == 0.0

    # Exact closed-form for k == n: Beta^{-1}(alpha; n, 1) = alpha ** (1 / n)
    for n in (1, 5, 25, 100, 1204):
        for alpha in (0.05, 0.10):
            got = clopper_pearson_lower_bound(n, n, alpha=alpha)
            expected = alpha ** (1.0 / n)
            assert got == pytest.approx(expected, abs=1e-12)
            assert got < 1.0

    # Exact closed-form for k=1: I_p(1, n) = 1 - (1 - p)^n = alpha => p = 1 - (1 - alpha)^(1/n)
    for n in (5, 25, 241, 1204):
        for alpha in (0.05, 0.10):
            got = clopper_pearson_lower_bound(1, n, alpha=alpha)
            expected = 1.0 - (1.0 - alpha) ** (1.0 / n)
            assert got == pytest.approx(expected, abs=1e-11)

    # Exact closed-form for k=n-1: I_p(n-1, 2) = n * p^(n-1) - (n-1) * p^n = alpha
    for n in (5, 25, 241, 1204):
        got = clopper_pearson_lower_bound(n - 1, n, alpha=0.10)
        cdf = n * (got ** (n - 1)) - (n - 1) * (got ** n)
        assert cdf == pytest.approx(0.10, abs=1e-11)

    # General interior point: regularized_incomplete_beta(lcb, k, n - k + 1) == alpha
    lcb = clopper_pearson_lower_bound(1098, 1204, alpha=0.10)
    assert lcb > 0.90
    assert regularized_incomplete_beta(lcb, 1098.0, 1204.0 - 1098.0 + 1.0) == pytest.approx(
        0.10, abs=1e-11
    )
    # Monotonic in k
    assert clopper_pearson_lower_bound(1097, 1204, alpha=0.10) < lcb

    with pytest.raises(ValueError, match="alpha"):
        clopper_pearson_lower_bound(5, 10, alpha=0.0)
    with pytest.raises(ValueError, match="alpha"):
        clopper_pearson_lower_bound(5, 10, alpha=1.0)
    with pytest.raises(ValueError, match="cannot exceed"):
        clopper_pearson_lower_bound(11, 10, alpha=0.10)
    with pytest.raises(ValueError, match="n must be >= 0"):
        clopper_pearson_lower_bound(0, -1, alpha=0.10)


def test_oof_head2_platt_clopper_pearson_satisfies_constraint_and_fallback() -> None:
    rng = np.random.default_rng(12345)
    n_per_class = 400
    logits_pos = rng.normal(loc=2.2, scale=1.1, size=n_per_class)
    logits_neg = rng.normal(loc=-2.0, scale=1.1, size=n_per_class)
    logits = np.concatenate([logits_pos, logits_neg])
    labels = np.concatenate([np.ones(n_per_class, dtype=np.int64), np.zeros(n_per_class, dtype=np.int64)])

    res = fit_oof_head2_platt_clopper_pearson(
        logits,
        labels,
        n_folds=5,
        seed=20261211,
        min_suff0_recall=0.90,
        alpha=0.10,
        l2_reg=1e-5,
    )
    assert res["constraint_satisfied"] is True
    assert res["head2_grad_inf"] < 1e-4
    assert res["max_fold_grad_inf"] < 1e-4
    assert res["oof_suff0_clopper_pearson_lcb"] >= 0.90
    assert res["oof_suff0_escalation_recall"] >= res["oof_suff0_clopper_pearson_lcb"]
    assert 0.0 < res["tau_stop"] < 1.0
    assert res["suff_temperature"] > 0.0

    # Deterministic repeatability — and safe inside torch.inference_mode() and torch.no_grad()
    with torch.inference_mode():
        res_inf = fit_oof_head2_platt_clopper_pearson(
            logits, labels, n_folds=5, seed=20261211, min_suff0_recall=0.90, alpha=0.10
        )
    with torch.no_grad():
        res_ng = fit_oof_head2_platt_clopper_pearson(
            logits, labels, n_folds=5, seed=20261211, min_suff0_recall=0.90, alpha=0.10
        )
    assert res_inf == res
    assert res_ng == res

    # Non-finite logits must raise ValueError cleanly
    bad_logits = logits.copy()
    bad_logits[0] = float("nan")
    with pytest.raises(ValueError, match="finite"):
        fit_oof_head2_platt_clopper_pearson(bad_logits, labels)

    # Small n_neg=5 with min_suff0_recall=0.90 is infeasible even at k=5/5 (true LCB=0.10^(1/5)=0.631)
    fb = fit_oof_head2_platt_clopper_pearson(
        np.array([2.0, 1.5, 1.0, 0.5, 0.2, -0.2, -0.5, -1.0, -1.5, -2.0]),
        np.array([1, 1, 1, 1, 1, 0, 0, 0, 0, 0]),
        n_folds=2,
        min_suff0_recall=0.90,
        alpha=0.10,
    )
    assert fb["constraint_satisfied"] is False
    assert fb["oof_suff0_escalation_recall"] == 1.0
    assert fb["oof_suff0_clopper_pearson_lcb"] == pytest.approx(0.10 ** (1.0 / 5.0), abs=1e-11)


def test_three_tier_profile_resolution_and_override_composition() -> None:
    base_v2_bias = [-6.0, 0.0, 0.759963, 6.0]

    # Tier 0: "default" always returns None overrides even when checkpoint_profiles & built-in match
    cp_mock = {
        "schema_version": CALIBRATION_PROFILES_SCHEMA_VERSION,
        "mixed_1hop": {
            "source": "custom_disk_fit",
            "t_set": 3.1,
            "set_card_bias": [4.5, 0.0, 0.5, 4.0],
            "tau_f1_1_4": 0.33,
            "min_dynamic_k": 1,
            "max_dynamic_k": 4,
            "suff_temperature": 5.0,
            "suff_bias": 0.25,
            "tau_stop": 0.77,
        },
        "single_hop": {
            "source": "custom_disk_1h",
            "t_set": 3.1,
            "set_card_bias": [15.0, 0.0, 0.4, 4.2],
            "suff_temperature": 5.0,
            "suff_bias": 0.25,
            "tau_stop": 0.77,
            "min_dynamic_k": 1,
            "max_dynamic_k": 1,
        },
    }
    def_cal = resolve_calibration_profile(
        base_v2_bias,
        calibration_profile="default",
        checkpoint_profiles=cp_mock,
        has_set_head=True,
        num_layers=32,
        hidden_size=2560,
    )
    assert def_cal.source == "checkpoint_default"
    assert def_cal.set_card_bias is None
    assert def_cal.set_temperature is None
    assert def_cal.tau_sel is None
    assert def_cal.suff_temperature is None
    assert def_cal.suff_bias is None
    assert def_cal.tau_stop is None
    assert def_cal.min_dynamic_k == 2 and def_cal.max_dynamic_k == 4

    # Tier 1: on-disk calibration_profiles.json beats Tier 2 built-in preset
    t1 = resolve_calibration_profile(
        base_v2_bias,
        calibration_profile="mixed_1hop",
        checkpoint_profiles=cp_mock,
        has_set_head=True,
        num_layers=32,
        hidden_size=2560,
    )
    assert t1.source == "checkpoint_profiles:custom_disk_fit"
    assert t1.set_temperature == pytest.approx(3.1)
    assert t1.set_card_bias == pytest.approx((4.5, 0.0, 0.5, 4.0))
    assert t1.tau_sel == pytest.approx(0.33)
    assert t1.suff_temperature == pytest.approx(5.0)
    assert t1.suff_bias == pytest.approx(0.25)
    assert t1.tau_stop == pytest.approx(0.77)

    # Explicit set_card_bias overrides ONLY set_card_bias while preserving rest of Tier 1 profile
    t1_ov = resolve_calibration_profile(
        base_v2_bias,
        calibration_profile="mixed_1hop",
        set_card_bias=[1.0, 0.0, 0.5, 2.0],
        checkpoint_profiles=cp_mock,
        has_set_head=True,
        num_layers=32,
        hidden_size=2560,
    )
    assert t1_ov.set_card_bias == pytest.approx((1.0, 0.0, 0.5, 2.0))
    assert t1_ov.set_temperature == pytest.approx(3.1)
    assert t1_ov.tau_stop == pytest.approx(0.77)

    # Tier 2: built-in validated Seed-42 preset for published Scry2-4B & Scry2-0.8B
    t2_4b = resolve_calibration_profile(
        base_v2_bias,
        calibration_profile="mixed_1hop",
        checkpoint_profiles=None,
        has_set_head=True,
        num_layers=32,
        hidden_size=2560,
    )
    exp_4b = BUILTIN_V21_CALIBRATION_PROFILES["scry_v2_4b"]["mixed_1hop"]
    assert t2_4b.source == exp_4b["source"]
    assert t2_4b.set_temperature == pytest.approx(exp_4b["set_temperature"])
    assert t2_4b.set_card_bias == pytest.approx(exp_4b["set_card_bias"])
    assert t2_4b.tau_sel == pytest.approx(exp_4b["tau_sel"])
    assert t2_4b.suff_temperature == pytest.approx(exp_4b["suff_temperature"])
    assert t2_4b.suff_bias == pytest.approx(exp_4b["suff_bias"])
    assert t2_4b.tau_stop == pytest.approx(exp_4b["tau_stop"])

    t2_08b_1h = resolve_calibration_profile(
        [-6.0, 0.0, -0.256567, 3.425555],
        calibration_profile="single_hop",
        checkpoint_profiles=None,
        has_set_head=True,
        num_layers=24,
        hidden_size=1024,
    )
    exp_08b_1h = BUILTIN_V21_CALIBRATION_PROFILES["scry_v2_08b"]["single_hop"]
    assert t2_08b_1h.source == exp_08b_1h["source"]
    assert t2_08b_1h.max_dynamic_k == 1
    assert t2_08b_1h.tau_stop == pytest.approx(exp_08b_1h["tau_stop"])

    # Tier 3: truncated 24L 4B or already-recalibrated base_card_bias[0] != -6.0 falls back cleanly
    t3_trunc = resolve_calibration_profile(
        base_v2_bias,
        calibration_profile="mixed_1hop",
        checkpoint_profiles=None,
        has_set_head=True,
        num_layers=24,
        hidden_size=2560,
    )
    assert t3_trunc.source == "legacy_floor_fallback"
    assert t3_trunc.set_card_bias == pytest.approx(
        (MIXED_1HOP_SINGLETON_BIAS_FLOOR, 0.0, 0.759963, 6.0)
    )
    assert t3_trunc.set_temperature is None and t3_trunc.tau_stop is None

    t3_1h = resolve_calibration_profile(
        base_v2_bias,
        calibration_profile="single_hop",
        checkpoint_profiles=None,
        has_set_head=True,
        num_layers=12,
        hidden_size=32,
    )
    assert t3_1h.source == "legacy_floor_fallback"
    assert t3_1h.set_card_bias == pytest.approx((SINGLE_HOP_SINGLETON_BIAS_FLOOR, 0.0, 0.759963, 6.0))
    assert t3_1h.min_dynamic_k == 1 and t3_1h.max_dynamic_k == 1

    # Tier 2 also applies Head 1A + Head 2 preset for head-chopped v2 (use_set_head=False, cand_bi_fullattn)
    t2_chop = resolve_calibration_profile(
        [0.0, 0.0, 0.0, 0.0],
        calibration_profile="mixed_1hop",
        checkpoint_profiles=None,
        has_set_head=False,
        num_layers=32,
        hidden_size=2560,
        order_mode="cand_bi_fullattn",
    )
    assert t2_chop.source == exp_4b["source"]
    assert t2_chop.set_temperature is None and t2_chop.set_card_bias is None
    assert t2_chop.tau_sel == pytest.approx(exp_4b["tau_sel"])
    assert t2_chop.tau_stop == pytest.approx(exp_4b["tau_stop"])

    # Tier 1 null-key fallback & scalar / dynamic_k validation guardrails
    cp_null_fallback = {
        "mixed_1hop": {
            "set_temperature": None,
            "t_set": 2.75,
            "tau_sel": None,
            "tau_f1_1_4": 0.42,
        }
    }
    t1_nf = resolve_calibration_profile(
        base_v2_bias,
        calibration_profile="mixed_1hop",
        checkpoint_profiles=cp_null_fallback,
    )
    assert t1_nf.set_temperature == pytest.approx(2.75)
    assert t1_nf.tau_sel == pytest.approx(0.42)

    with pytest.raises(ValueError, match="set_temperature"):
        resolve_calibration_profile(
            base_v2_bias,
            calibration_profile="mixed_1hop",
            checkpoint_profiles={"mixed_1hop": {"set_temperature": float("nan")}},
        )
    with pytest.raises(ValueError, match="suff_temperature"):
        resolve_calibration_profile(
            base_v2_bias,
            calibration_profile="mixed_1hop",
            checkpoint_profiles={"mixed_1hop": {"suff_temperature": 0.0}},
        )
    with pytest.raises(ValueError, match="dynamic_k"):
        resolve_calibration_profile(
            base_v2_bias,
            calibration_profile="mixed_1hop",
            checkpoint_profiles={"mixed_1hop": {"min_dynamic_k": 3, "max_dynamic_k": 2}},
        )


@pytest.mark.parametrize("packed", [False, True])
def test_checkpoint_calibration_profiles_autoload_multihead_and_cli_info(
    packed: bool, tmp_path: Path, capsys
) -> None:
    model = make_tiny_scry_model(use_set_head=True, num_hidden_layers=12, seed=107)
    with torch.no_grad():
        model.set_head.set_card_bias.copy_(torch.tensor([-6.0, 0.0, 0.5, 4.0]))
        model.set_head.set_temperature.fill_(1.5)
        model.heads.suff_temperature.fill_(1.0)
        model.heads.suff_bias.fill_(0.0)
        model.heads.tau_stop.fill_(0.5)
        model.heads.tau_sel.fill_(0.001)  # very low so all candidates pass under default

    ckpt_dir = (
        write_test_packed_checkpoint(model, tmp_path / "ckpt_packed", group_size=16)
        if packed
        else write_test_bf16_checkpoint(model, tmp_path / "ckpt_bf16")
    )

    # Write a checkpoint-local calibration_profiles.json exercising all 3 heads
    cp_payload = {
        "schema_version": CALIBRATION_PROFILES_SCHEMA_VERSION,
        "default": {"source": "frozen_v2_musique_dev_tune"},
        "mixed_1hop": {
            "source": "unit_test_mixed",
            "set_temperature": 3.5,
            "set_card_bias": [18.0, 0.0, 0.0, 0.0],
            "tau_f1_1_4": 0.9999,  # forces dynamic-k down to min_dynamic_k=1
            "min_dynamic_k": 1,
            "max_dynamic_k": 4,
            "suff_temperature": 2.0,
            "suff_bias": 8.0,  # pushes p_sufficient near ~0.98+ -> stop_search=True
            "tau_stop": 0.80,
        },
        "single_hop": {
            "source": "unit_test_single",
            "set_temperature": 0.5,
            "set_card_bias": [20.0, 0.0, 0.0, 0.0],
            "tau_f1_1_4": 0.0,  # even with tau_sel=0, max_dynamic_k=1 caps head1a_dynamic to 1!
            "min_dynamic_k": 1,
            "max_dynamic_k": 1,
            "suff_temperature": 2.0,
            "suff_bias": -12.0,  # pushes p_sufficient near ~0.002 -> stop_search=False
            "tau_stop": 0.80,
        },
    }
    (ckpt_dir / "calibration_profiles.json").write_text(
        json.dumps(cp_payload, indent=2), encoding="utf-8"
    )

    # CLI info surfaces calibration_profiles.json
    rc = cli.main(["info", str(ckpt_dir)])
    assert rc == 0
    info = json.loads(capsys.readouterr().out)
    assert info["has_calibration_profiles"] is True
    assert info["calibration_profiles"] == ["default", "mixed_1hop", "single_hop"]
    assert info["calibration_profiles_schema"] == CALIBRATION_PROFILES_SCHEMA_VERSION

    # Load router and verify properties & non-mutating multi-head execution
    router = ScryRouter.from_pretrained(
        ckpt_dir,
        device="cpu",
        tokenizer=model.tokenizer,
        local_files_only=True,
    )
    assert router.model.calibration_profiles is not None
    assert router.set_temperature == pytest.approx(1.5)
    assert router.tau_stop == pytest.approx(0.5)
    assert router.tau_sel == pytest.approx(0.001)

    cands = make_sample_candidates(6)
    q = "Where was Christopher Nolan born?"

    # 1. "default" stays bit-identical to native checkpoint buffers
    out_def = router.route(q, cands, selection_policy="head1a_dynamic")
    assert len(out_def.selected_indices) == 4  # tau_sel=0.001, max_dynamic_k=4

    # 2. "mixed_1hop" applies Head 2 (suff_bias=+8 -> stop_search=True), Head 1A (tau_sel=0.9999 -> k=1),
    #    and Head 1B (t_set=3.5, card_bias=[18,0,0,0]) without mutating buffers
    out_mix = router.route(
        q, cands, selection_policy="head1a_dynamic", calibration_profile="mixed_1hop"
    )
    assert len(out_mix.selected_indices) == 1
    assert out_mix.p_sufficient > 0.90
    assert out_mix.stop_search is True
    assert out_mix.extras["set_selected_map"] and len(out_mix.extras["set_selected_map"]) == 1

    # 3. "single_hop" enforces max_dynamic_k=1 even when tau_sel=0.0, and applies suff_bias=-12 -> stop_search=False
    out_1h = router.route(
        q, cands, selection_policy="head1a_dynamic", calibration_profile="single_hop"
    )
    assert len(out_1h.selected_indices) == 1
    assert out_1h.p_sufficient < 0.05
    assert out_1h.stop_search is False

    # Verify LinkSetHead temperature_override changes subset probability sharpness (t=0.5 sharper than t=3.5)
    top_p_mix = out_mix.extras["set_top_subsets"][0]["prob"]
    top_p_1h = out_1h.extras["set_top_subsets"][0]["prob"]
    assert top_p_1h > top_p_mix

    # Verify route_batch parity for Head 2 & Head 1A/1B overrides
    out_mix_b = router.route_batch(
        [q], [cands], selection_policy="head1a_dynamic", calibration_profile="mixed_1hop"
    )[0]
    assert out_mix_b.selected_indices == out_mix.selected_indices
    assert out_mix_b.p_sufficient == pytest.approx(out_mix.p_sufficient, abs=1e-5)
    assert out_mix_b.stop_search is True

    # Verify router properties track set_calibration_profile while model buffers remain untouched
    router.set_calibration_profile("mixed_1hop")
    assert router.set_temperature == pytest.approx(3.5)
    assert router.tau_stop == pytest.approx(0.80)
    assert router.tau_sel == pytest.approx(0.9999)
    assert router.model.set_temperature == pytest.approx(1.5)
    assert router.model.tau_stop == pytest.approx(0.5)
    assert router.model.tau_sel == pytest.approx(0.001)

    # Verify ScryEnsemble inherits calibration profile (properties AND Head 2 + Head 1A/1B)
    ens = ScryEnsemble(router, k_ens=2, seed=42)
    assert ens.set_temperature == pytest.approx(router.set_temperature)
    assert ens.tau_stop == pytest.approx(router.tau_stop)
    assert ens.tau_sel == pytest.approx(router.tau_sel)
    assert ens.set_card_bias == pytest.approx(router.set_card_bias)
    ens_out = ens.predict_pool(q, cands)
    assert ens_out["p_sufficient"] > 0.90
    assert ens_out["stop_search"] is True
    assert len(ens_out["selected_dynamic"]) == 1

    # Verify thread-safe concurrent per-request profile switching
    router.set_calibration_profile("default")
    profiles = ["default", "mixed_1hop", "single_hop"]

    def _worker(idx: int) -> tuple[str, float, bool, int]:
        prof = profiles[idx % 3]
        res = router.route(q, cands, selection_policy="head1a_dynamic", calibration_profile=prof)
        return prof, res.p_sufficient, res.stop_search, len(res.selected_indices)

    with ThreadPoolExecutor(max_workers=3) as pool:
        for prof, p_s, stp, k_len in pool.map(_worker, range(9)):
            if prof == "default":
                assert p_s == pytest.approx(out_def.p_sufficient, abs=1e-5)
                assert k_len == len(out_def.selected_indices)
            elif prof == "mixed_1hop":
                assert p_s == pytest.approx(out_mix.p_sufficient, abs=1e-5)
                assert stp is True and k_len == 1
            else:
                assert p_s == pytest.approx(out_1h.p_sufficient, abs=1e-5)
                assert stp is False and k_len == 1


def _make_stub_route_result(
    *,
    selected_indices: List[int],
    cand_texts: Sequence[str],
    p_sufficient: float,
    suff_logit: float,
    stop_search: bool,
    bridge_terms: Optional[List[tuple[str, float]]] = None,
) -> RouteResult:
    n = len(cand_texts)
    scores = [float(n - i) for i in range(n)]
    return RouteResult(
        selected_indices=list(selected_indices),
        selected_texts=[str(cand_texts[i]) for i in selected_indices],
        scores=scores,
        probs=[0.5] * n,
        p_sufficient=float(p_sufficient),
        p_sufficient_operating=float(p_sufficient),
        suff_logit=float(suff_logit),
        stop_search=bool(stop_search),
        operating_point="id_tau_stop",
        selection_policy="head1b_f1",
        version="v2",
        mode="fast",
        quantization="none",
        bridge_terms=list(bridge_terms or [("bridge", 1.0)]),
        spans=[{"cand_idx": 0, "text": "bridge", "score": 2.0}] if n > 0 else [],
        extras={},
    )


class _ScriptedRouter:
    """Deterministic stub router recording batch sizes per round for retrieval unit tests."""

    version = "v2"

    def __init__(self, script_by_question: Dict[str, List[Dict[str, Any]]]) -> None:
        self.script = script_by_question
        self.call_counts: Dict[str, int] = {}
        self.route_batch_calls: List[List[str]] = []

    def route(self, question: str, candidates: Sequence[str], **kwargs: Any) -> RouteResult:
        del kwargs
        step = self.call_counts.get(question, 0)
        self.call_counts[question] = step + 1
        cfg = self.script[question][step]
        return _make_stub_route_result(
            selected_indices=cfg["selected_indices"],
            cand_texts=candidates,
            p_sufficient=cfg["p_sufficient"],
            suff_logit=cfg["suff_logit"],
            stop_search=cfg["stop_search"],
            bridge_terms=cfg.get("bridge_terms"),
        )

    def route_batch(
        self,
        questions: Sequence[str],
        candidates_list: Sequence[Sequence[str]],
        **kwargs: Any,
    ) -> List[RouteResult]:
        self.route_batch_calls.append(list(questions))
        return [self.route(q, cands, **kwargs) for q, cands in zip(questions, candidates_list)]


def test_multihop_retain_best_round_behaviors() -> None:
    corpus = [
        "Doc0: alpha bridge target one.",
        "Doc1: beta bridge target two.",
        "Doc2: gamma noise distractor.",
        "Doc3: delta bridge novel expansion.",
        "Doc4: epsilon bridge novel expansion.",
        "Doc5: zeta bridge novel expansion.",
    ]
    bm25 = BM25Index(corpus)

    # Case 1: Round 2 degrades suff_logit -> retain_best_round=True rescues Round 1; False takes Round 2
    script_degrade = {
        "q_degrade": [
            {"selected_indices": [0, 1], "p_sufficient": 0.65, "suff_logit": 1.2, "stop_search": False},
            {"selected_indices": [0, 2], "p_sufficient": 0.40, "suff_logit": -0.5, "stop_search": False},
        ]
    }
    mh_keep = MultiHopRetriever(
        router=_ScriptedRouter(script_degrade),  # type: ignore[arg-type]
        retriever=bm25,
        pool_size=3,
        k_keep=1,
        max_rounds=2,
        operating_point="always_escalate",
        expansion_strategy="global",
        retain_best_round=True,
    )
    res_keep = mh_keep.search("q_degrade", initial_doc_ids=[0, 1, 2])
    assert res_keep.rounds_executed == 2
    assert len(res_keep.trace) == 2
    assert res_keep.best_round_idx == 1
    assert res_keep.selected_doc_ids == [0, 1]
    assert res_keep.final_route.p_sufficient == pytest.approx(0.65)

    mh_last = MultiHopRetriever(
        router=_ScriptedRouter(script_degrade),  # type: ignore[arg-type]
        retriever=bm25,
        pool_size=3,
        k_keep=1,
        max_rounds=2,
        operating_point="always_escalate",
        expansion_strategy="global",
        retain_best_round=False,
    )
    res_last = mh_last.search("q_degrade", initial_doc_ids=[0, 1, 2])
    assert res_last.rounds_executed == 2
    assert res_last.best_round_idx == 2
    assert res_last.final_route.p_sufficient == pytest.approx(0.40)

    # Case 2: Equal sufficiency tie prefers latest enriched round (Round 2)
    script_tie = {
        "q_tie": [
            {"selected_indices": [0], "p_sufficient": 0.55, "suff_logit": 0.2, "stop_search": False},
            {"selected_indices": [0, 1], "p_sufficient": 0.55, "suff_logit": 0.2, "stop_search": False},
        ]
    }
    mh_tie = MultiHopRetriever(
        router=_ScriptedRouter(script_tie),  # type: ignore[arg-type]
        retriever=bm25,
        pool_size=3,
        k_keep=1,
        max_rounds=2,
        expansion_strategy="global",
        retain_best_round=True,
    )
    res_tie = mh_tie.search("q_tie", initial_doc_ids=[0, 1, 2])
    assert res_tie.best_round_idx == 2

    # Case 3: Halting round (stop_search=True) commits immediately even if an earlier round had higher score
    script_halt = {
        "q_halt": [
            {"selected_indices": [0], "p_sufficient": 0.80, "suff_logit": 2.0, "stop_search": False},
            {"selected_indices": [0, 1], "p_sufficient": 0.75, "suff_logit": 1.5, "stop_search": True},
            {"selected_indices": [0, 2], "p_sufficient": 0.99, "suff_logit": 5.0, "stop_search": True},
        ]
    }
    mh_halt = MultiHopRetriever(
        router=_ScriptedRouter(script_halt),  # type: ignore[arg-type]
        retriever=bm25,
        pool_size=3,
        k_keep=1,
        max_rounds=3,
        operating_point="id_tau_stop",
        expansion_strategy="global",
        retain_best_round=True,
    )
    res_halt = mh_halt.search("q_halt", initial_doc_ids=[0, 1, 2])
    assert res_halt.rounds_executed == 2
    assert res_halt.stopped_early is True
    assert res_halt.best_round_idx == 2


def test_multihop_search_batch_active_slot_compaction_and_single_parity() -> None:
    corpus = [
        "Doc0: Inception is a 2010 film directed by Christopher Nolan.",
        "Doc1: Christopher Nolan was born in Westminster, London.",
        "Doc2: Westminster sits on the River Thames in London.",
        "Doc3: The River Thames flows into the North Sea.",
        "Doc4: bridge expansion document alpha.",
        "Doc5: bridge expansion document beta.",
        "Doc6: bridge expansion document gamma.",
        "Doc7: bridge expansion document delta.",
    ]
    bm25 = BM25Index(corpus)

    # Stub test proving physical active-slot compaction across 3 rounds:
    # - q0 halts in Round 1 (stop_search=True) -> compacted out before Round 2
    # - q1 halts in Round 2 (stop_search=True) -> compacted out before Round 3
    # - q2 runs all 3 rounds and Round 3 drops sufficiency -> retains Round 2
    script = {
        "q0_1hop": [
            {"selected_indices": [0], "p_sufficient": 0.95, "suff_logit": 3.0, "stop_search": True},
        ],
        "q1_2hop": [
            {"selected_indices": [0], "p_sufficient": 0.30, "suff_logit": -1.0, "stop_search": False},
            {"selected_indices": [0, 1], "p_sufficient": 0.90, "suff_logit": 2.5, "stop_search": True},
        ],
        "q2_3hop": [
            {
                "selected_indices": [0],
                "p_sufficient": 0.25,
                "suff_logit": -1.2,
                "stop_search": False,
                "bridge_terms": [("alpha", 1.0)],
            },
            {
                "selected_indices": [0, 1],
                "p_sufficient": 0.70,
                "suff_logit": 1.1,
                "stop_search": False,
                "bridge_terms": [("gamma", 1.0)],
            },
            {
                "selected_indices": [0, 2],
                "p_sufficient": 0.45,
                "suff_logit": -0.2,
                "stop_search": False,
            },
        ],
    }
    stub_batch = _ScriptedRouter(script)
    mh_batch = MultiHopRetriever(
        router=stub_batch,  # type: ignore[arg-type]
        retriever=bm25,
        pool_size=3,
        k_keep=1,
        max_rounds=3,
        operating_point="id_tau_stop",
        expansion_strategy="global",
        retain_best_round=True,
    )
    qs = ["q0_1hop", "q1_2hop", "q2_3hop"]
    init_pools = [[0, 1, 2], [0, 1, 2], [0, 1, 2]]
    batch_res = mh_batch.search_batch(qs, batch_size=8, initial_doc_ids_list=init_pools)

    # Physical compaction check: Round 1=[q0,q1,q2], Round 2=[q1,q2], Round 3=[q2]
    assert stub_batch.route_batch_calls == [
        ["q0_1hop", "q1_2hop", "q2_3hop"],
        ["q1_2hop", "q2_3hop"],
        ["q2_3hop"],
    ]
    assert [r.rounds_executed for r in batch_res] == [1, 2, 3]
    assert [r.stopped_early for r in batch_res] == [True, True, False]
    assert [r.best_round_idx for r in batch_res] == [1, 2, 2]

    # Exact parity against single-query search(...)
    stub_single = _ScriptedRouter(script)
    mh_single = MultiHopRetriever(
        router=stub_single,  # type: ignore[arg-type]
        retriever=bm25,
        pool_size=3,
        k_keep=1,
        max_rounds=3,
        operating_point="id_tau_stop",
        expansion_strategy="global",
        retain_best_round=True,
    )
    single_res = [
        mh_single.search(q, initial_doc_ids=p) for q, p in zip(qs, init_pools)
    ]
    for br, sr in zip(batch_res, single_res):
        assert br.selected_doc_ids == sr.selected_doc_ids
        assert br.selected_texts == sr.selected_texts
        assert br.rounds_executed == sr.rounds_executed
        assert br.stopped_early == sr.stopped_early
        assert br.best_round_idx == sr.best_round_idx

    # Real tiny Scry v2 model parity between search(...) and search_batch(...)
    real_router = ScryRouter.from_model(make_tiny_scry_model(use_set_head=True, seed=111))
    mh_real = MultiHopRetriever(
        router=real_router,
        retriever=bm25,
        pool_size=5,
        k_keep=2,
        max_rounds=2,
        operating_point="always_escalate",
        retain_best_round=True,
    )
    real_qs = [
        "Where was the director of Inception born?",
        "Which sea does the River Thames flow into?",
    ]
    b_real = mh_real.search_batch(real_qs, batch_size=2)
    s_real = [mh_real.search(q) for q in real_qs]
    assert len(b_real) == 2
    for br, sr in zip(b_real, s_real):
        assert br.selected_doc_ids == sr.selected_doc_ids
        assert br.rounds_executed == sr.rounds_executed
        assert br.best_round_idx == sr.best_round_idx


def test_u14_composite_utility_exact_parity_and_singleton_dehedging() -> None:
    from scry_router.set_head import SubsetTables, decode_from_log_probs

    tables = SubsetTables(m=8, max_size=4)
    n_sub = tables.n_subsets
    expected_u14 = 0.25 * torch.eye(n_sub, dtype=torch.float32) + 0.75 * tables.f1_matrix
    torch.testing.assert_close(tables.u14_matrix, expected_u14, atol=1e-7, rtol=1e-7)

    # Constructed posterior: P({0}) = 0.52, P({1}) = 0.24, P({0, 1}) = 0.24.
    # - Under bayes_f1: E[F1({0})] = 0.6800 vs E[F1({0,1})] = 0.7467 => hedges to {0, 1} (|S|=2).
    # - Under u_1_4:    E[U({0})]  = 0.6400 vs E[U({0,1})]  = 0.6200 => emits {0} (|S|=1).
    sub_to_idx = {s: i for i, s in enumerate(tables.subsets)}
    probs = torch.full((n_sub,), 1e-12, dtype=torch.float32)
    probs[sub_to_idx[(0,)]] = 0.52
    probs[sub_to_idx[(1,)]] = 0.24
    probs[sub_to_idx[(0, 1)]] = 0.24
    probs = probs / probs.sum()
    log_probs = torch.log(probs)

    pi = torch.tensor([10, 20, 30, 40, 50, 60, 70, 80], dtype=torch.long)
    slot_valid = torch.ones((8,), dtype=torch.bool)
    subset_valid = torch.ones((n_sub,), dtype=torch.bool)

    dec_f1 = decode_from_log_probs(
        log_probs, subset_valid, pi, slot_valid, tables, utility="bayes_f1"
    )
    dec_u14 = decode_from_log_probs(
        log_probs, subset_valid, pi, slot_valid, tables, utility="u_1_4"
    )

    assert dec_f1["set_decode_utility"] == "bayes_f1"
    assert dec_u14["set_decode_utility"] == "u_1_4"
    assert dec_f1["set_selected_f1"] == [10, 20]
    assert dec_u14["set_selected_f1"] == [10]

    # Head 1B f2, map, and fixed_k remain exact and unchanged across utilities
    assert dec_u14["set_selected_f2"] == dec_f1["set_selected_f2"]
    assert dec_u14["set_selected_map"] == dec_f1["set_selected_map"]
    assert dec_u14["set_selected_by_k"] == dec_f1["set_selected_by_k"]

    with pytest.raises(ValueError, match="set_decode_utility"):
        decode_from_log_probs(log_probs, subset_valid, pi, slot_valid, tables, utility="invalid")


def test_v21_calibration_profiles_u14_wiring_and_default_profile_semantics(
    tmp_path: Path, monkeypatch, capsys
) -> None:
    model = make_tiny_scry_model(use_set_head=True, num_hidden_layers=8, seed=121)
    ckpt_dir = write_test_bf16_checkpoint(model, tmp_path / "ckpt_v21")

    # Inline v2.1 calibration_profiles.json matching schema_version="scry_v21_calibration_profiles_v1"
    cp_v21 = {
        "schema_version": CALIBRATION_PROFILES_SCHEMA_VERSION,
        "default": {
            "source": "frozen_v2_musique_dev_tune",
            "set_decode_utility": "bayes_f1",
            "t_set": 2.566541,
            "set_temperature": 2.566541,
            "set_card_bias": [-6.0, 0.0, 0.759963, 6.0],
            "tau_sel": 0.002,
            "tau_stop": 0.454082,
            "min_dynamic_k": 2,
            "max_dynamic_k": 4,
        },
        "mixed_1hop": {
            "source": "v21_cal_fit_val_80_20",
            "set_decode_utility": "u_1_4",
            "t_set": 4.754761649581643,
            "set_temperature": 4.754761649581643,
            "set_card_bias": [-2.117642566752022, 0.0, 3.198024791583621, 16.95483398393277],
            "tau_f1_1_4": 0.085,
            "suff_temperature": 2.1747772766251865,
            "suff_bias": -0.3410516695084976,
            "tau_stop": 0.7557871060903693,
            "min_dynamic_k": 1,
            "max_dynamic_k": 4,
        },
        "single_hop": {
            "source": "v21_cal_fit_val_single_hop_prior",
            "set_decode_utility": "u_1_4",
            "t_set": 4.754761649581643,
            "set_temperature": 4.754761649581643,
            "set_card_bias": [20.50004050264976, 0.0, 1.9559095702492755, 15.287104211855326],
            "suff_temperature": 2.1747772766251865,
            "suff_bias": -0.3410516695084976,
            "tau_stop": 0.7557871060903693,
            "min_dynamic_k": 1,
            "max_dynamic_k": 1,
        },
    }
    (ckpt_dir / "calibration_profiles.json").write_text(
        json.dumps(cp_v21, indent=2), encoding="utf-8"
    )

    # CLI info surfaces per-profile set_decode_utility
    rc = cli.main(["info", str(ckpt_dir)])
    assert rc == 0
    info = json.loads(capsys.readouterr().out)
    assert info["calibration_profile_utilities"] == {
        "default": "bayes_f1",
        "mixed_1hop": "u_1_4",
        "single_hop": "u_1_4",
    }

    # Mock snapshot_download so ScryRouter.from_pretrained("v2.1-4b") loads ckpt_dir on CPU
    import scry_router.registry as reg_mod

    monkeypatch.setattr(reg_mod, "snapshot_download", lambda **kwargs: str(ckpt_dir))

    # 1. Preset "v2.1-4b" with calibration_profile=None auto-activates "mixed_1hop" + "u_1_4"
    r_v21 = ScryRouter.from_pretrained(
        "v2.1-4b",
        device="cpu",
        tokenizer=model.tokenizer,
        local_files_only=True,
    )
    assert r_v21.calibration_profile == "mixed_1hop"
    assert r_v21.set_decode_utility == "u_1_4"

    cands = make_sample_candidates(6)
    q = "Where was Christopher Nolan born?"
    out_v21 = r_v21.route(q, cands)
    assert out_v21.extras["set_decode_utility"] == "u_1_4"
    assert out_v21["set_decode_utility"] == "u_1_4"

    out_v21_batch = r_v21.route_batch([q], [cands])[0]
    assert out_v21_batch.extras["set_decode_utility"] == "u_1_4"
    assert out_v21_batch.selected_indices == out_v21.selected_indices

    ens_v21 = ScryEnsemble(r_v21, k_ens=2, seed=42)
    assert ens_v21.set_decode_utility == "u_1_4"
    ens_out = ens_v21.predict_pool(q, cands)
    assert ens_out["set_decode_utility"] == "u_1_4"

    # 2. Explicit calibration_profile="default" or "single_hop" always wins over preset default
    r_v21_def = ScryRouter.from_pretrained(
        "v2.1-4b",
        calibration_profile="default",
        device="cpu",
        tokenizer=model.tokenizer,
        local_files_only=True,
    )
    assert r_v21_def.calibration_profile == "default"
    assert r_v21_def.set_decode_utility == "bayes_f1"
    out_def = r_v21_def.route(q, cands)
    assert out_def["set_decode_utility"] == "bayes_f1"

    # Bit-identical parity between "default" on checkpoint with calibration_profiles.json vs without
    ckpt_plain = write_test_bf16_checkpoint(model, tmp_path / "ckpt_v2_plain")
    r_plain = ScryRouter.from_pretrained(
        ckpt_plain,
        device="cpu",
        tokenizer=model.tokenizer,
        local_files_only=True,
    )
    out_plain = r_plain.route(q, cands)
    assert out_def.selected_indices == out_plain.selected_indices
    assert out_def.scores == out_plain.scores
    assert out_def.p_sufficient == out_plain.p_sufficient

    # 3. Legacy v2 preset ("v2-4b") still defaults to calibration_profile="default" / "bayes_f1"
    r_v2 = ScryRouter.from_pretrained(
        "v2-4b",
        device="cpu",
        tokenizer=model.tokenizer,
        local_files_only=True,
    )
    assert r_v2.calibration_profile == "default"
    assert r_v2.set_decode_utility == "bayes_f1"

    # 4. Invalid set_decode_utility in calibration_profiles.json raises ValueError
    with pytest.raises(ValueError, match="set_decode_utility"):
        resolve_calibration_profile(
            [-6.0, 0.0, 0.0, 0.0],
            calibration_profile="mixed_1hop",
            checkpoint_profiles={"mixed_1hop": {"set_decode_utility": "bad_util"}},
        )
