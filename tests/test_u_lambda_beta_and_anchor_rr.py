"""Tests for generalized U_{lambda, beta} Bayes set decoding & Anchor-RR multi-round pool merging."""

from __future__ import annotations

import io
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import pytest
import torch

from scry_router import (
    BM25Index,
    MultiHopRetriever,
    RouteResult,
    ScryEnsemble,
    ScryRouter,
    cli,
    compute_u_lambda_beta,
    dedup_frontier_queries,
    merge_round_pool_anchor_rr,
    normalize_frontier_query,
)
from scry_router.set_head import (
    SubsetTables,
    _u_lambda_beta_matrix,
    decode_from_log_probs,
)
from tests.conftest import make_sample_candidates, make_tiny_scry_model, write_test_bf16_checkpoint


def test_u_lambda_beta_exact_u14_parity() -> None:
    tables = SubsetTables(m=8, max_size=4)
    n_sub = tables.n_subsets

    # 1. Matrix bit-exact parity: max |Delta| == 0.0
    mat_cached = tables.get_utility_matrix(0.25, 1.00)
    mat_built = _u_lambda_beta_matrix(tables.memb, 0.25, 1.00)
    assert float((mat_cached - tables.u14_matrix).abs().max().item()) == 0.0
    assert float((mat_built - tables.u14_matrix).abs().max().item()) == 0.0
    assert mat_cached is tables.u14_matrix

    # Cache hit on custom (lambda, beta) returns identical tensor object & stays bounded <= 64
    mat_150_a = tables.get_utility_matrix(0.25, 1.50)
    mat_150_b = tables.get_utility_matrix(0.25, 1.50)
    assert mat_150_a is mat_150_b
    for k_i in range(80):
        _ = tables.get_utility_matrix(0.1 + 0.005 * k_i, 1.1 + 0.01 * k_i)
    assert len(tables._utility_cache) <= 64

    # 2. Empty-set & scalar formula parity
    assert compute_u_lambda_beta([], [], 0.25, 1.50) == 1.0
    assert compute_u_lambda_beta([], [0], 0.25, 1.50) == 0.0
    assert compute_u_lambda_beta([0], [], 0.25, 1.50) == 0.0
    # Spot-check matrix entries against scalar compute_u_lambda_beta
    for i in (0, 3, 12, 55, 120, 161):
        for j in (0, 7, 22, 90, 161):
            expected = compute_u_lambda_beta(tables.subsets[i], tables.subsets[j], 0.25, 1.50)
            assert float(mat_150_a[i, j].item()) == pytest.approx(expected, abs=1e-6)

    # 3. Argmax subset parity across 64 random & edge-case 162-subset posteriors
    gen = torch.Generator().manual_seed(2026)
    pi = torch.tensor([10, 20, 30, 40, 50, 60, 70, 80], dtype=torch.long)

    edge_cases: List[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = []
    # Case A: uniform over all 162 subsets
    edge_cases.append(
        (torch.zeros(n_sub), torch.ones(n_sub, dtype=torch.bool), torch.ones(8, dtype=torch.bool))
    )
    # Case B: peaked singleton
    lp_sing = torch.full((n_sub,), -10.0)
    lp_sing[0] = 0.0
    edge_cases.append(
        (lp_sing, torch.ones(n_sub, dtype=torch.bool), torch.ones(8, dtype=torch.bool))
    )
    # Case C: only 3 valid slots (subsets using slots >= 3 masked invalid)
    slot_v3 = torch.tensor([True, True, True, False, False, False, False, False])
    sub_v3 = torch.tensor([all(r < 3 for r in s) for s in tables.subsets], dtype=torch.bool)
    edge_cases.append((torch.randn(n_sub, generator=gen), sub_v3, slot_v3))
    # Case D: single valid slot
    slot_v1 = torch.tensor([True] + [False] * 7)
    sub_v1 = torch.tensor([all(r < 1 for r in s) for s in tables.subsets], dtype=torch.bool)
    edge_cases.append((torch.randn(n_sub, generator=gen), sub_v1, slot_v1))

    # Remaining 60 random posteriors across varying temperatures & valid slot counts
    for idx in range(60):
        n_valid = 8 if idx % 4 != 0 else (2 + (idx % 6))
        sv = torch.tensor([r < n_valid for r in range(8)], dtype=torch.bool)
        subv = torch.tensor([all(r < n_valid for r in s) for s in tables.subsets], dtype=torch.bool)
        scale = [0.2, 1.0, 3.0, 8.0][idx % 4]
        lp = torch.randn(n_sub, generator=gen) * scale
        edge_cases.append((lp, subv, sv))

    assert len(edge_cases) == 64
    for lp, subv, sv in edge_cases:
        dec_u14 = decode_from_log_probs(lp, subv, pi, sv, tables, utility="u_1_4")
        dec_u14_alias = decode_from_log_probs(lp, subv, pi, sv, tables, utility="u14")
        dec_ulb = decode_from_log_probs(
            lp, subv, pi, sv, tables, utility="u_lambda_beta", utility_lambda=0.25, utility_beta=1.00
        )
        assert dec_ulb["set_selected_f1"] == dec_u14["set_selected_f1"]
        assert dec_u14_alias["set_selected_f1"] == dec_u14["set_selected_f1"]
        assert dec_ulb["set_selected_f2"] == dec_u14["set_selected_f2"]
        assert dec_ulb["set_selected_map"] == dec_u14["set_selected_map"]
        assert dec_ulb["set_selected_by_k"] == dec_u14["set_selected_by_k"]
        assert dec_ulb["set_decode_utility"] == "u_1_4"

    # Parameter validation guardrails
    with pytest.raises(ValueError, match="utility_lambda"):
        tables.get_utility_matrix(-0.1, 1.5)
    with pytest.raises(ValueError, match="utility_lambda"):
        tables.get_utility_matrix(1.1, 1.5)
    with pytest.raises(ValueError, match="utility_beta"):
        tables.get_utility_matrix(0.25, 0.0)


def test_u_lambda_beta_recall_monotonicity_and_singleton_safety(
    tmp_path: Path, monkeypatch, capsys
) -> None:
    tables = SubsetTables(m=8, max_size=4)
    n_sub = tables.n_subsets
    sub_to_idx = {s: i for i, s in enumerate(tables.subsets)}
    pi = torch.tensor([0, 1, 2, 3, 4, 5, 6, 7], dtype=torch.long)
    sv = torch.ones(8, dtype=torch.bool)
    subv = torch.ones(n_sub, dtype=torch.bool)

    # 1. Bimodal |Y+| in {2, 4} posterior: P({0, 1}) = 0.56, P({0, 1, 2, 3}) = 0.44.
    #    Under beta=1.0 (u14):  E[U({0,1})] = 0.56*1 + 0.44*(0.75 * 2/3) = 0.780
    #                           E[U({0,1,2,3})] = 0.44*1 + 0.56*(0.75 * 2/3) = 0.720 -> picks {0, 1}
    #    Under beta=1.5:        F_1.5({0,1}, {0,1,2,3}) = (3.25*2)/(2.25*4+2) = 6.5/11 = 0.5909
    #                           F_1.5({0,1,2,3}, {0,1}) = (3.25*2)/(2.25*2+4) = 6.5/8.5 = 0.7647
    #                           E[U({0,1})] = 0.56 + 0.44*(0.75*0.5909) = 0.755
    #                           E[U({0,1,2,3})] = 0.44 + 0.56*(0.75*0.7647) = 0.761 -> picks {0, 1, 2, 3}!
    probs_bi = torch.full((n_sub,), 1e-12, dtype=torch.float32)
    probs_bi[sub_to_idx[(0, 1)]] = 0.56
    probs_bi[sub_to_idx[(0, 1, 2, 3)]] = 0.44
    probs_bi /= probs_bi.sum()
    lp_bi = torch.log(probs_bi)

    dec_b10 = decode_from_log_probs(
        lp_bi, subv, pi, sv, tables, utility="u_lambda_beta", utility_lambda=0.25, utility_beta=1.00
    )
    dec_b15 = decode_from_log_probs(
        lp_bi, subv, pi, sv, tables, utility="u_lambda_beta", utility_lambda=0.25, utility_beta=1.50
    )
    assert dec_b10["set_selected_f1"] == [0, 1]
    assert dec_b15["set_selected_f1"] == [0, 1, 2, 3]
    assert len(dec_b15["set_selected_f1"]) > len(dec_b10["set_selected_f1"])

    # Sweep bimodal {2, 4} weights: beta=1.50 always has >= expected recall on the 4-hop target
    for p4 in (0.10, 0.25, 0.40, 0.44, 0.50, 0.65, 0.85):
        p = torch.full((n_sub,), 1e-12, dtype=torch.float32)
        p[sub_to_idx[(0, 1)]] = 1.0 - p4
        p[sub_to_idx[(0, 1, 2, 3)]] = p4
        p /= p.sum()
        d10 = decode_from_log_probs(
            torch.log(p), subv, pi, sv, tables, utility_lambda=0.25, utility_beta=1.00
        )
        d15 = decode_from_log_probs(
            torch.log(p), subv, pi, sv, tables, utility_lambda=0.25, utility_beta=1.50
        )
        gold4 = {0, 1, 2, 3}
        rec10 = len(set(d10["set_selected_f1"]) & gold4) / 4.0
        rec15 = len(set(d15["set_selected_f1"]) & gold4) / 4.0
        assert rec15 >= rec10

    # 2. Singleton safety: when P(|S|=1) dominates, beta=1.50 still emits exact singleton [0]
    probs_1h = torch.full((n_sub,), 1e-12, dtype=torch.float32)
    probs_1h[sub_to_idx[(0,)]] = 0.65
    probs_1h[sub_to_idx[(0, 1)]] = 0.20
    probs_1h[sub_to_idx[(1,)]] = 0.15
    probs_1h /= probs_1h.sum()
    dec_1h = decode_from_log_probs(
        torch.log(probs_1h), subv, pi, sv, tables, utility_lambda=0.25, utility_beta=1.50
    )
    assert dec_1h["set_selected_f1"] == [0]
    assert dec_1h["utility_lambda"] == pytest.approx(0.25)
    assert dec_1h["utility_beta"] == pytest.approx(1.50)

    # 3. End-to-end ScryRouter / route_batch / ScryEnsemble / CLI wiring (non-mutating)
    model = make_tiny_scry_model(use_set_head=True, num_hidden_layers=8, seed=131)
    router = ScryRouter.from_model(model)
    cands = make_sample_candidates(6)
    q = "Where was Christopher Nolan born?"

    out_u = router.route(q, cands, utility_lambda=0.25, utility_beta=1.50)
    assert out_u["set_decode_utility"] == "u_lambda_beta"
    assert out_u["utility_lambda"] == pytest.approx(0.25)
    assert out_u["utility_beta"] == pytest.approx(1.50)
    # Default call afterward is completely unaffected (no state mutation)
    out_def = router.route(q, cands)
    assert out_def["set_decode_utility"] == "bayes_f1"
    assert out_def["utility_lambda"] == pytest.approx(0.0)
    assert out_def["utility_beta"] == pytest.approx(1.0)

    out_ub = router.route_batch([q], [cands], utility_lambda=0.25, utility_beta=1.50)[0]
    assert out_ub.selected_indices == out_u.selected_indices
    assert out_ub["utility_beta"] == pytest.approx(1.50)

    ens = ScryEnsemble(router, k_ens=2, seed=42)
    ens_u = ens.predict_pool(q, cands, utility_lambda=0.25, utility_beta=1.50)
    assert ens_u["set_decode_utility"] == "u_lambda_beta"
    assert ens_u["utility_beta"] == pytest.approx(1.50)

    # CLI flags --decode-mode / --utility-lambda / --utility-beta
    ckpt_dir = write_test_bf16_checkpoint(model, tmp_path / "ckpt_ulb_cli")
    import transformers

    monkeypatch.setattr(
        transformers.AutoTokenizer,
        "from_pretrained",
        staticmethod(lambda *a, **kw: model.tokenizer),
    )
    monkeypatch.setattr(
        cli.sys,
        "stdin",
        io.StringIO(json.dumps({"question": q, "candidates": cands})),
    )
    rc = cli.main(
        [
            "route",
            str(ckpt_dir),
            "--device",
            "cpu",
            "--local-files-only",
            "--decode-mode",
            "u_lambda_beta",
            "--utility-lambda",
            "0.25",
            "--utility-beta",
            "1.5",
        ]
    )
    assert rc == 0
    cli_out = json.loads(capsys.readouterr().out)
    assert cli_out["set_decode_utility"] == "u_lambda_beta"
    assert cli_out["utility_lambda"] == pytest.approx(0.25)
    assert cli_out["utility_beta"] == pytest.approx(1.5)


def test_merge_round_pool_anchor_rr() -> None:
    # 1. 100% anchor retention, 0 duplicates, and round-robin fairness across skewed branches
    pinned = [10, 20, 10]  # duplicate anchor in input is deduplicated
    prior_pinned = [20, 30, 40]
    stream_dominant = [10, 100, 101, 102, 103, 104, 105, 106, 107, 108]  # starts with dup anchor 10
    stream_small = [200, 201]  # smaller second reasoning branch
    stream_overlap = [100, 300, 200, 301, 302]  # overlaps stream_dominant & stream_small

    merged = merge_round_pool_anchor_rr(
        pinned_anchor_ids=pinned,
        frontier_streams=[stream_dominant, stream_small, stream_overlap],
        pool_size=12,
        max_pinned_anchors=6,
        prior_pinned_ids=prior_pinned,
        cumulative_anchors=True,
    )
    assert len(merged) == 12
    assert len(set(merged)) == 12  # 0 duplicate IDs
    # All cumulative anchors retained at front in exact deterministic order
    assert merged[:4] == [10, 20, 30, 40]
    # Round-robin fill:
    #   Turn 1: 100 (dominant skipped dup 10), 200 (small), 300 (overlap skipped dup 100)
    #   Turn 2: 101 (dominant), 201 (small), 301 (overlap skipped dup 200)
    #   Turn 3: 102 (dominant), [small exhausted], 302 (overlap)
    assert merged[4:] == [100, 200, 300, 101, 201, 301, 102, 302]

    # Determinism across repeated calls
    merged_repeat = merge_round_pool_anchor_rr(
        pinned_anchor_ids=pinned,
        frontier_streams=[stream_dominant, stream_small, stream_overlap],
        pool_size=12,
        max_pinned_anchors=6,
        prior_pinned_ids=prior_pinned,
        cumulative_anchors=True,
    )
    assert merged_repeat == merged

    # Anchor cap respected (max_pinned_anchors=3)
    merged_cap = merge_round_pool_anchor_rr(
        pinned_anchor_ids=[1, 2, 3, 4, 5],
        frontier_streams=[[10, 11], [20, 21]],
        pool_size=6,
        max_pinned_anchors=3,
    )
    assert merged_cap == [1, 2, 3, 10, 20, 11]

    # 2. Cross-round query deduplication helper (`norm_alnum_v1` normalization)
    assert normalize_frontier_query("Christopher   Nolan!") == "christopher nolan"
    assert normalize_frontier_query("  christopher-nolan  ") == "christopher nolan"
    issued: set[str] = set()
    r1_q = dedup_frontier_queries([(0, "Christopher Nolan"), (1, "Westminster, London")], issued)
    assert r1_q == [(0, "Christopher Nolan"), (1, "Westminster, London")]
    r2_q = dedup_frontier_queries(
        [(0, "christopher   nolan!"), (1, "Westminster London"), (2, "River Thames")], issued
    )
    assert r2_q == [(2, "River Thames")]

    # 3. End-to-end MultiHopRetriever: anchor pinning, cross-round query dedup, round-specific beta,
    #    and preset="paper_v21_repro" backward compatibility
    corpus = [
        "Doc0: alpha hop1 entity.",
        "Doc1: beta hop1 entity.",
        "Doc2: distractor one.",
        "Doc3: distractor two.",
        "Doc4: river thames london branch one.",
        "Doc5: north sea england branch two.",
        "Doc6: extra branch candidate.",
    ]
    bm25 = BM25Index(corpus)

    class _RecordingRouter:
        version = "v2.1"

        def __init__(self) -> None:
            self.calls: List[Dict[str, Any]] = []

        def route(self, question: str, candidates: Sequence[str], **kwargs: Any) -> RouteResult:
            step = len(self.calls)
            self.calls.append({"question": question, "n_cands": len(candidates), **kwargs})
            n = len(candidates)
            # Round 1 selects [0, 1] with bridge "river thames"; Round 2 repeats same normalized query
            # "River   Thames!" (must be skipped by cross-round dedup!)
            bt = [("river", 0.5), ("thames", 0.5)] if step == 0 else [("River!", 0.5), ("Thames", 0.5)]
            sp_txt = "river thames" if step == 0 else "River   Thames!"
            return RouteResult(
                selected_indices=[0, 1] if n >= 2 else [0],
                selected_texts=[str(candidates[i]) for i in ([0, 1] if n >= 2 else [0])],
                scores=[float(n - i) for i in range(n)],
                probs=[0.8, 0.7] + [0.1] * max(0, n - 2),
                p_sufficient=0.3 if step == 0 else 0.85,
                p_sufficient_operating=0.3 if step == 0 else 0.85,
                suff_logit=-0.8 if step == 0 else 1.8,
                stop_search=False,
                operating_point="always_escalate",
                selection_policy="head1b_f1",
                version="v2.1",
                mode="fast",
                quantization="none",
                bridge_terms=bt,
                spans=[{"cand_idx": 0, "text": sp_txt, "score": 2.0}],
                extras={},
            )

        def route_batch(
            self, questions: Sequence[str], candidates_list: Sequence[Sequence[str]], **kwargs: Any
        ) -> List[RouteResult]:
            return [self.route(q, c, **kwargs) for q, c in zip(questions, candidates_list)]

    rec_router = _RecordingRouter()
    mh_rr = MultiHopRetriever(
        router=rec_router,  # type: ignore[arg-type]
        retriever=bm25,
        pool_size=4,
        k_keep=2,
        max_rounds=3,
        operating_point="always_escalate",
        expansion_strategy="global",
        preset="v21_recall_rr",
        utility_beta_mid=1.75,
        utility_beta_final=1.50,
    )
    res_rr = mh_rr.search("q", initial_doc_ids=[0, 1, 2, 3])
    # Round 1 anchors [0, 1] pinned at front of Round 2 pool
    assert res_rr.rounds_executed == 2  # Round 2 query was deduped -> stopped cleanly after Round 2
    assert res_rr.trace[1].pool_doc_ids[:2] == [0, 1]
    assert res_rr.trace[1].expansion_queries == []  # duplicate "River   Thames!" skipped!
    # Round-specific beta_mid passed on Round 1 (not last)
    assert rec_router.calls[0]["utility_lambda"] == pytest.approx(0.25)
    assert rec_router.calls[0]["utility_beta"] == pytest.approx(1.75)

    # Verify utility_beta_final is passed on the final round (max_rounds=2)
    rec_router2 = _RecordingRouter()
    mh_rr2 = MultiHopRetriever(
        router=rec_router2,  # type: ignore[arg-type]
        retriever=bm25,
        pool_size=4,
        k_keep=2,
        max_rounds=2,
        operating_point="always_escalate",
        expansion_strategy="global",
        preset="v21_recall_rr",
        utility_beta_mid=1.75,
        utility_beta_final=1.50,
    )
    _ = mh_rr2.search("q", initial_doc_ids=[0, 1, 2, 3])
    assert rec_router2.calls[0]["utility_beta"] == pytest.approx(1.75)
    assert rec_router2.calls[1]["utility_beta"] == pytest.approx(1.50)

    # Verify preset="paper_v21_repro" restores BOTH U_{0.25, 1.00} ("u14") AND legacy pool merger
    rec_repro = _RecordingRouter()
    mh_repro = MultiHopRetriever(
        router=rec_repro,  # type: ignore[arg-type]
        retriever=bm25,
        pool_size=4,
        k_keep=2,
        max_rounds=2,
        operating_point="always_escalate",
        expansion_strategy="global",
        preset="paper_v21_repro",
    )
    assert mh_repro.pool_merge_strategy == "legacy"
    _ = mh_repro.search("q", initial_doc_ids=[0, 1, 2, 3])
    assert rec_repro.calls[0]["decode_mode"] == "u14"
    assert rec_repro.calls[0]["utility_lambda"] == pytest.approx(0.25)
    assert rec_repro.calls[0]["utility_beta"] == pytest.approx(1.00)
    assert rec_repro.calls[1]["decode_mode"] == "u14"
    assert rec_repro.calls[1]["utility_lambda"] == pytest.approx(0.25)
    assert rec_repro.calls[1]["utility_beta"] == pytest.approx(1.00)

    # 4. Per-request decode_mode / calibration_profile override must NOT leak router/retriever beta=1.50
    model = make_tiny_scry_model(use_set_head=True, num_hidden_layers=8, seed=137)
    r_ulb = ScryRouter.from_model(model, utility_lambda=0.25, utility_beta=1.50)
    cands = make_sample_candidates(5)
    out_ov_u14 = r_ulb.route("q", cands, decode_mode="u14")
    assert out_ov_u14["set_decode_utility"] == "u_1_4"
    assert out_ov_u14["utility_lambda"] == pytest.approx(0.25)
    assert out_ov_u14["utility_beta"] == pytest.approx(1.0)

    out_ov_f1 = r_ulb.route("q", cands, decode_mode="bayes_f1")
    assert out_ov_f1["set_decode_utility"] == "bayes_f1"
    assert out_ov_f1["utility_lambda"] == pytest.approx(0.0)
    assert out_ov_f1["utility_beta"] == pytest.approx(1.0)

    out_ov_def = r_ulb.route("q", cands, calibration_profile="default")
    assert out_ov_def["set_decode_utility"] == "bayes_f1"
    assert out_ov_def["utility_beta"] == pytest.approx(1.0)

    out_ov_batch = r_ulb.route_batch(["q"], [cands], decode_mode="u14")[0]
    assert out_ov_batch["set_decode_utility"] == "u_1_4"
    assert out_ov_batch["utility_beta"] == pytest.approx(1.0)

    ens_ulb = ScryEnsemble(r_ulb, k_ens=2, seed=42)
    ens_ov_u14 = ens_ulb.predict_pool("q", cands, decode_mode="u14")
    assert ens_ov_u14["set_decode_utility"] == "u_1_4"
    assert ens_ov_u14["utility_beta"] == pytest.approx(1.0)
    ens_ov_batch = ens_ulb.predict_pool_batch(["q"], [cands], decode_mode="bayes_f1")[0]
    assert ens_ov_batch["set_decode_utility"] == "bayes_f1"
    assert ens_ov_batch["utility_beta"] == pytest.approx(1.0)

    # MultiHopRetriever per-call & constructor decode_mode overrides do not leak preset's beta=1.50
    rec_ov = _RecordingRouter()
    mh_ov = MultiHopRetriever(
        router=rec_ov,  # type: ignore[arg-type]
        retriever=bm25,
        pool_size=4,
        k_keep=2,
        max_rounds=2,
        preset="v21_recall_rr",
    )
    _ = mh_ov.search("q", initial_doc_ids=[0, 1, 2, 3], decode_mode="u14")
    assert rec_ov.calls[0]["decode_mode"] == "u14"
    assert "utility_beta" not in rec_ov.calls[0]
    assert "utility_lambda" not in rec_ov.calls[0]

    rec_init_u14 = _RecordingRouter()
    mh_init_u14 = MultiHopRetriever(
        router=rec_init_u14,  # type: ignore[arg-type]
        retriever=bm25,
        pool_size=4,
        k_keep=2,
        max_rounds=2,
        preset="v21_recall_rr",
        decode_mode="u14",
    )
    assert mh_init_u14.pool_merge_strategy == "anchor_rr"
    assert mh_init_u14.utility_lambda is None and mh_init_u14.utility_beta is None
    _ = mh_init_u14.search("q", initial_doc_ids=[0, 1, 2, 3])
    assert rec_init_u14.calls[0]["decode_mode"] == "u14"
    assert "utility_beta" not in rec_init_u14.calls[0]
    assert "utility_lambda" not in rec_init_u14.calls[0]

    # End-to-end verification on a real tiny model with utility_beta=1.50 router
    mh_init_f1 = MultiHopRetriever(
        router=r_ulb,
        retriever=bm25,
        pool_size=4,
        k_keep=2,
        max_rounds=1,
        preset="v21_recall_rr",
        decode_mode="bayes_f1",
    )
    res_init_f1 = mh_init_f1.search("q", initial_doc_ids=[0, 1, 2, 3])
    assert res_init_f1.final_route["set_decode_utility"] == "bayes_f1"
    assert res_init_f1.final_route["utility_lambda"] == pytest.approx(0.0)
    assert res_init_f1.final_route["utility_beta"] == pytest.approx(1.0)

    # 5. Zero wasted retriever queries when n_novel_slots == 0 (pinned anchors already fill pool_size)
    class _CountingRetriever:
        def __init__(self, docs: Sequence[str]) -> None:
            self.docs = list(docs)
            self.search_calls = 0

        def search_text(
            self, query: str, k: int, exclude_ids: Optional[Sequence[int]] = None
        ) -> List[int]:
            self.search_calls += 1
            return [i for i in range(len(self.docs)) if i not in set(exclude_ids or ())][:k]

        def get_document(self, doc_id: int) -> str:
            return self.docs[int(doc_id)]

    cnt_ret = _CountingRetriever(corpus)
    mh_full_pin = MultiHopRetriever(
        router=_RecordingRouter(),  # type: ignore[arg-type]
        retriever=cnt_ret,
        pool_size=2,  # _RecordingRouter selects 2 anchors -> n_novel_slots == 0!
        k_keep=2,
        max_rounds=2,
        expansion_strategy="global",
        preset="v21_recall_rr",
    )
    res_full_pin = mh_full_pin.search("q", initial_doc_ids=[0, 1])
    assert cnt_ret.search_calls == 0
    assert res_full_pin.trace[0].expansion_queries == []
    assert res_full_pin.rounds_executed == 1

    # 6. Eager validation in MultiHopRetriever.__init__
    with pytest.raises(ValueError, match="set_decode_utility"):
        MultiHopRetriever(router=r_ulb, retriever=bm25, decode_mode="bad_mode")
    with pytest.raises(ValueError, match="utility_beta"):
        MultiHopRetriever(router=r_ulb, retriever=bm25, utility_beta=-1.0)
    with pytest.raises(ValueError, match="utility_lambda"):
        MultiHopRetriever(router=r_ulb, retriever=bm25, utility_lambda=2.0)
