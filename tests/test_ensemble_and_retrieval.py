"""Tests for ScryEnsemble, BM25Index, and MultiHopRetriever (global & frontier expansion)."""

from __future__ import annotations

import pytest
import torch

from scry_router import BM25Index, MultiHopRetriever, ScryEnsemble, ScryRouter
from scry_router.decoders import extract_cand_frontier_bridge
from tests.conftest import make_sample_candidates, make_tiny_scry_model


@pytest.mark.parametrize("use_set_head", [True, False])
def test_ensemble_single_and_batched_parity(use_set_head: bool) -> None:
    model = make_tiny_scry_model(use_set_head=use_set_head, seed=61)
    router = ScryRouter.from_model(model)
    ens = ScryEnsemble(router, k_ens=3, seed=42)

    cands = make_sample_candidates(8)
    q = "Where was the director of Inception born?"
    single = ens.predict_pool(q, cands)
    assert single["k_ens"] == 3
    assert len(single["scores"]) == 8
    if use_set_head:
        assert len(single["subset_logits_162"]) == 162

    batched = ens.predict_pool_batch([q, q], [cands, cands], batch_size=6)
    assert len(batched) == 2
    torch.testing.assert_close(
        torch.tensor(single["scores"]), torch.tensor(batched[0]["scores"]), atol=1e-4, rtol=1e-4
    )


def test_frontier_bridge_extractor_hard_masks_queried_terms() -> None:
    text = "Doc0: AlphaLab founder moved to Zorblax before retiring in Aurelia."
    words = text.split()
    spans = []
    pos = 0
    for w in words:
        s = text.index(w, pos)
        spans.append((s, s + len(w)))
        pos = s + len(w)

    logits = [0.1] * len(words)
    # Put highest score on Zorblax, second highest on Aurelia
    z_idx = next(i for i, w in enumerate(words) if "Zorblax" in w)
    a_idx = next(i for i, w in enumerate(words) if "Aurelia" in w)
    logits[z_idx] = 8.0
    logits[a_idx] = 5.0

    kept1, span1 = extract_cand_frontier_bridge(
        text, spans, logits, queried_terms=set(), question="Where did AlphaLab founder move?"
    )
    assert any(w == "zorblax" for w, _ in kept1)
    assert "Zorblax" in span1

    # After querying 'zorblax', hard 0.0x mask removes it and surfaces 'aurelia'
    kept2, span2 = extract_cand_frontier_bridge(
        text, spans, logits, queried_terms={"zorblax"}, question="Where did AlphaLab founder move?"
    )
    assert all(w != "zorblax" for w, _ in kept2)
    assert any(w == "aurelia" for w, _ in kept2)
    assert "zorblax" not in span2.lower()


@pytest.mark.parametrize("strategy,rounds", [("global", 2), ("frontier", 3)])
def test_multihop_retriever_end_to_end(strategy: str, rounds: int) -> None:
    corpus = [
        "Doc0: Inception is a 2010 science fiction film directed by Christopher Nolan.",
        "Doc1: Christopher Nolan was born in Westminster, London.",
        "Doc2: Westminster is located on the north bank of the River Thames.",
        "Doc3: The River Thames flows into the North Sea in southeastern England.",
    ] + [f"Doc{i}: Unrelated note about geology and minerals number {i}." for i in range(4, 24)]

    bm25 = BM25Index(corpus)
    assert bm25.search_text("Inception director", k=3)[0] == 0

    router = ScryRouter.from_model(make_tiny_scry_model(use_set_head=True, seed=71))
    mh = MultiHopRetriever(
        router=router,
        retriever=bm25,
        pool_size=10,
        k_keep=4,
        max_rounds=rounds,
        operating_point="always_escalate",
        expansion_strategy=strategy,
    )
    res = mh.search("Which sea does the river in the birthplace of the director of Inception flow into?")
    assert res.rounds_executed >= 1
    assert res.rounds_executed <= rounds
    assert len(res.selected_doc_ids) >= 1
    assert len(res.selected_texts) == len(res.selected_doc_ids)
    assert res.stopped_early is False
    assert len(res.trace) == res.rounds_executed


def test_bm25_index_thread_safe_concurrent_search() -> None:
    from concurrent.futures import ThreadPoolExecutor

    corpus = [
        f"Document {i} about unique_topic_{i} and shared_keyword." for i in range(64)
    ]
    bm25 = BM25Index(corpus)
    expected = {i: bm25.search_text(f"unique_topic_{i}", k=3) for i in range(64)}

    def _query(idx: int) -> tuple[int, list[int]]:
        return idx, bm25.search_text(f"unique_topic_{idx}", k=3)

    with ThreadPoolExecutor(max_workers=8) as pool:
        for idx, got in pool.map(_query, list(range(64)) * 3):
            assert got == expected[idx]
            assert got[0] == idx


def test_ensemble_empty_pools_and_extreme_suff_logit_no_overflow() -> None:
    model = make_tiny_scry_model(use_set_head=True, seed=67)
    router = ScryRouter.from_model(model)
    ens = ScryEnsemble(router, k_ens=3, seed=42)
    cands = make_sample_candidates(6)

    single_empty = ens.predict_pool("Any question?", [])
    assert single_empty["k_ens"] == 0
    assert single_empty["p_sufficient"] == 0.0
    assert single_empty["stop_search"] is False

    all_empty = ens.predict_pool_batch(["q1", "q2"], [[], []])
    assert len(all_empty) == 2
    assert all(r["k_ens"] == 0 and r["p_sufficient"] == 0.0 and r["stop_search"] is False for r in all_empty)

    mixed = ens.predict_pool_batch(["q_empty", "Where was Nolan born?"], [[], cands], batch_size=4)
    assert mixed[0]["k_ens"] == 0
    assert mixed[0]["p_sufficient"] == 0.0
    assert mixed[0]["stop_search"] is False
    assert mixed[1]["k_ens"] == 3
    assert len(mixed[1]["scores"]) == 6

    # Extreme negative suff_logit must not raise OverflowError in sigmoid
    model.heads.suff_temperature.fill_(0.01)
    model.heads.suff_bias.fill_(-5000.0)
    extreme = ens.predict_pool("Where was Nolan born?", cands)
    assert 0.0 <= extreme["p_sufficient"] <= 1.0


def test_bm25_and_multihop_edge_cases() -> None:
    # Empty / whitespace-only corpus must not divide by zero
    empty_bm25 = BM25Index(["", "   "])
    assert empty_bm25.avgdl >= 1.0
    assert empty_bm25.search_text("anything", k=2) == [0, 1]

    # Mixed-case weighted terms must match lowercase postings
    bm25 = BM25Index(
        [
            "Inception was directed by Christopher Nolan.",
            "Botany studies plants and photosynthesis.",
        ]
    )
    assert bm25.search_weighted([("Inception", 3.0), ("Nolan", 2.0)], k=1) == [0]

    router = ScryRouter.from_model(make_tiny_scry_model(use_set_head=True, seed=73))
    with pytest.raises(ValueError, match="pool_size"):
        MultiHopRetriever(router=router, retriever=bm25, pool_size=0)
    with pytest.raises(ValueError, match="k_keep"):
        MultiHopRetriever(router=router, retriever=bm25, k_keep=0)

    # Duplicate initial_doc_ids are deduplicated cleanly
    mh = MultiHopRetriever(router=router, retriever=bm25, pool_size=4, k_keep=2, max_rounds=1)
    res = mh.search("Inception director", initial_doc_ids=[0, 0, 1, 0])
    assert res.trace[0].pool_doc_ids == [0, 1]

    # Empty initial retrieval pool returns cleanly without crashing
    res_empty = mh.search("Inception director", initial_doc_ids=[])
    assert res_empty.selected_doc_ids == []
    assert res_empty.selected_texts == []
    assert res_empty.rounds_executed == 1

