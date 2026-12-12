"""Production multi-round zero-decode retrieval (`BM25Index`, `RetrieverProtocol`, `MultiHopRetriever`)."""

from __future__ import annotations

import math
from array import array
from collections import Counter
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Protocol, Sequence, Tuple, runtime_checkable

import numpy as np

from scry_router.decoders import (
    STOPWORDS,
    bm25_tokenize,
    extract_cand_frontier_bridge,
    terms_from_kept,
)
from scry_router.router import RouteResult, ScryRouter


@runtime_checkable
class RetrieverProtocol(Protocol):
    """Minimal retriever interface compatible with `MultiHopRetriever`."""

    def search_text(
        self, query: str, k: int, exclude_ids: Optional[Sequence[int]] = None
    ) -> List[int]:
        ...

    def get_document(self, doc_id: int) -> str:
        ...


class BM25Index:
    """Compact in-memory Okapi BM25 index (supports hundreds of thousands of passages with ms latency)."""

    def __init__(self, documents: Sequence[str], k1: float = 1.5, b: float = 0.75) -> None:
        self.k1 = float(k1)
        self.b = float(b)
        self.documents: List[str] = [str(d) for d in documents]
        self.n_docs = len(self.documents)
        doc_lens = np.zeros(self.n_docs, dtype=np.float32)

        inv_ids: Dict[str, array] = {}
        inv_tfs: Dict[str, array] = {}
        for i, d in enumerate(self.documents):
            toks = bm25_tokenize(d)
            doc_lens[i] = len(toks)
            for term, tf in Counter(toks).items():
                arr_i = inv_ids.get(term)
                if arr_i is None:
                    arr_i = array("I")
                    arr_t = array("H")
                    inv_ids[term] = arr_i
                    inv_tfs[term] = arr_t
                else:
                    arr_t = inv_tfs[term]
                arr_i.append(i)
                arr_t.append(min(tf, 65535))

        self.avgdl = max(float(doc_lens.mean()), 1.0) if self.n_docs else 1.0
        self.postings: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
        for term in list(inv_ids.keys()):
            arr_i = inv_ids.pop(term)
            arr_t = inv_tfs.pop(term)
            d_ids = np.frombuffer(arr_i, dtype=np.uint32).astype(np.int32, copy=False)
            tfs = np.frombuffer(arr_t, dtype=np.uint16).astype(np.float32)
            df = int(d_ids.size)
            idf = math.log(1.0 + (self.n_docs - df + 0.5) / (df + 0.5))
            dls = doc_lens[d_ids]
            denom = tfs + self.k1 * (1.0 - self.b + self.b * dls / self.avgdl)
            contrib = (idf * (tfs * (self.k1 + 1.0)) / denom).astype(np.float32)
            self.postings[term] = (d_ids, contrib)
        del inv_ids, inv_tfs, doc_lens

    def get_document(self, doc_id: int) -> str:
        return self.documents[int(doc_id)]

    def word_idf(self, word: str) -> float:
        p = self.postings.get(word)
        df = int(p[0].size) if p is not None else 0
        return math.log(1.0 + (self.n_docs - df + 0.5) / (df + 0.5))

    def search_weighted(
        self,
        term_weights: Sequence[Tuple[str, float]],
        k: int = 20,
        exclude_ids: Optional[Sequence[int]] = None,
    ) -> List[int]:
        if self.n_docs == 0 or k <= 0:
            return []
        scores = np.zeros(self.n_docs, dtype=np.float32)
        for term, wt in term_weights:
            if wt <= 0.0:
                continue
            p = self.postings.get(str(term).lower())
            if p is not None:
                scores[p[0]] += float(wt) * p[1]
        if exclude_ids:
            for ex in exclude_ids:
                idx = int(ex)
                if 0 <= idx < self.n_docs:
                    scores[idx] = -1e9
        k_eff = min(int(k), self.n_docs)
        top_idx = np.argpartition(scores, -k_eff)[-k_eff:]
        return sorted(
            (int(x) for x in top_idx if scores[int(x)] > -1e8),
            key=lambda d: (-float(scores[d]), d),
        )

    def search_text(
        self,
        query: str,
        k: int = 20,
        exclude_ids: Optional[Sequence[int]] = None,
    ) -> List[int]:
        counts = Counter(bm25_tokenize(query))
        return self.search_weighted(
            [(t, float(c)) for t, c in counts.items()],
            k=k,
            exclude_ids=exclude_ids,
        )


@dataclass
class SearchRoundTrace:
    """Telemetry for a single round of `MultiHopRetriever`."""

    round_idx: int
    pool_doc_ids: List[int]
    selected_doc_ids: List[int]
    p_sufficient: float
    stop_search: bool
    bridge_terms: List[Tuple[str, float]]
    expansion_queries: List[str]
    added_doc_ids: List[int]


@dataclass
class SearchResult:
    """End-to-end result of a multi-hop zero-decode retrieval session."""

    selected_doc_ids: List[int]
    selected_texts: List[str]
    rounds_executed: int
    stopped_early: bool
    final_route: RouteResult
    trace: List[SearchRoundTrace] = field(default_factory=list)


def _interleave_unique(
    stream_a: Sequence[int],
    stream_b: Sequence[int],
    n_slots: int,
    exclude: set[int],
) -> List[int]:
    n_slots = max(0, int(n_slots))
    if n_slots == 0:
        return []
    k_a = max(1, n_slots // 2)
    k_b = max(1, n_slots - k_a)
    seen = set(exclude)
    out: List[int] = []
    ia, ib, ta, tb = 0, 0, 0, 0
    while len(out) < n_slots and (ia < len(stream_a) or ib < len(stream_b)):
        progressed = False
        if ta < k_a and ia < len(stream_a):
            d = int(stream_a[ia])
            ia += 1
            if d not in seen:
                seen.add(d)
                out.append(d)
                ta += 1
            progressed = True
        if len(out) >= n_slots:
            break
        if tb < k_b and ib < len(stream_b):
            d = int(stream_b[ib])
            ib += 1
            if d not in seen:
                seen.add(d)
                out.append(d)
                tb += 1
            progressed = True
        if not progressed:
            for stream, idx_ref in ((stream_a, ia), (stream_b, ib)):
                for d in stream[idx_ref:]:
                    d = int(d)
                    if d not in seen:
                        seen.add(d)
                        out.append(d)
                        if len(out) >= n_slots:
                            break
                if len(out) >= n_slots:
                    break
            break
    return out[:n_slots]


class MultiHopRetriever:
    """Zero-decode multi-round retriever supporting both Scry v1 (2-round) and Scry v2 (T-round frontier).

    Works with `BM25Index` or any custom retriever implementing `RetrieverProtocol`
    (`search_text(query, k, exclude_ids)` + `get_document(doc_id)`).
    """

    def __init__(
        self,
        router: ScryRouter,
        retriever: RetrieverProtocol,
        *,
        pool_size: int = 20,
        k_keep: int = 4,
        max_rounds: int = 2,
        operating_point: str = "always_escalate",
        selection_policy: Optional[str] = None,
        expansion_strategy: str = "auto",
        max_frontier_anchors: int = 2,
        beta_sparse: float = 6.0,
    ) -> None:
        if expansion_strategy not in ("auto", "frontier", "global"):
            raise ValueError(
                f"expansion_strategy must be 'auto', 'frontier', or 'global', got {expansion_strategy!r}"
            )
        if int(pool_size) < 1:
            raise ValueError(f"pool_size must be >= 1, got {pool_size!r}")
        if int(k_keep) < 1:
            raise ValueError(f"k_keep must be >= 1, got {k_keep!r}")
        self.router = router
        self.retriever = retriever
        self.pool_size = int(pool_size)
        self.k_keep = int(k_keep)
        self.max_rounds = max(1, int(max_rounds))
        self.operating_point = str(operating_point)
        self.selection_policy = selection_policy
        self.expansion_strategy = str(expansion_strategy)
        self.max_frontier_anchors = max(1, int(max_frontier_anchors))
        self.beta_sparse = float(beta_sparse)

    def _search_anchor(
        self,
        question: str,
        kept_terms: Sequence[Tuple[str, float]],
        focused_span: str,
        n_slots: int,
        exclude: set[int],
    ) -> Tuple[List[int], str]:
        if n_slots <= 0:
            return [], ""
        span_clean = str(focused_span or "").strip()
        valid_terms = [
            (str(t).strip(), float(w))
            for t, w in (kept_terms or [])
            if str(t).strip() and float(w) > 0.0
        ]
        if not span_clean and not valid_terms:
            return [], ""

        k_qs = max(1, n_slots // 2)
        k_s = max(1, n_slots - k_qs)
        ex_list = list(exclude)

        qs_hits: List[int] = []
        s_hits: List[int] = []
        query_desc = span_clean or " ".join(w for w, _ in valid_terms[:6])

        if hasattr(self.retriever, "search_weighted") and valid_terms:
            tot_w = sum(w for _, w in valid_terms)
            norm_k = [(t, w / max(tot_w, 1e-12)) for t, w in valid_terms]
            tw_qs = terms_from_kept(question, norm_k, beta=self.beta_sparse)
            qs_hits = self.retriever.search_weighted(tw_qs, k=k_qs + 4, exclude_ids=ex_list)
            if span_clean:
                s_hits = self.retriever.search_text(span_clean, k=k_s + 4, exclude_ids=ex_list)
            else:
                s_hits = self.retriever.search_weighted(norm_k, k=k_s + 4, exclude_ids=ex_list)
        else:
            qs_q = f"{question} {query_desc}".strip()
            qs_hits = self.retriever.search_text(qs_q, k=k_qs + 4, exclude_ids=ex_list)
            if query_desc:
                s_hits = self.retriever.search_text(query_desc, k=k_s + 4, exclude_ids=ex_list)

        merged = _interleave_unique(qs_hits, s_hits, n_slots=n_slots, exclude=exclude)
        return merged, query_desc

    def search(
        self,
        question: str,
        *,
        max_rounds: Optional[int] = None,
        operating_point: Optional[str] = None,
        selection_policy: Optional[str] = None,
        initial_doc_ids: Optional[Sequence[int]] = None,
    ) -> SearchResult:
        """Execute a zero-decode multi-round search and return the routed final evidence set."""
        eff_rounds = self.max_rounds if max_rounds is None else max(1, int(max_rounds))
        eff_op = self.operating_point if operating_point is None else str(operating_point)
        eff_pol = self.selection_policy if selection_policy is None else selection_policy
        bm25_ref = self.retriever if isinstance(self.retriever, BM25Index) else None

        strategy = self.expansion_strategy
        if strategy == "auto":
            strategy = "frontier" if (self.router.version == "v2" or eff_rounds >= 3) else "global"

        pool_ids: List[int] = (
            list(dict.fromkeys(int(d) for d in initial_doc_ids))[: self.pool_size]
            if initial_doc_ids is not None
            else self.retriever.search_text(question, k=self.pool_size)
        )

        queried_terms: set[str] = set()
        expanded_doc_ids: set[int] = set()
        trace: List[SearchRoundTrace] = []
        stopped_early = False
        final_route: Optional[RouteResult] = None

        for round_idx in range(1, eff_rounds + 1):
            pool_texts = [self.retriever.get_document(d) for d in pool_ids]
            is_last_round = round_idx == eff_rounds
            route_out = self.router.route(
                question=question,
                candidates=pool_texts,
                bm25=bm25_ref,
                operating_point=eff_op,
                selection_policy=eff_pol,
                decode_spans=(not is_last_round),
                bridge_anchor_mode="top4" if strategy == "frontier" else None,
                return_token_scores=(not is_last_round and strategy == "frontier"),
            )
            final_route = route_out
            sel_doc_ids = [pool_ids[i] for i in route_out.selected_indices if 0 <= i < len(pool_ids)]

            if is_last_round or route_out.stop_search:
                if not is_last_round and route_out.stop_search:
                    stopped_early = True
                trace.append(
                    SearchRoundTrace(
                        round_idx=round_idx,
                        pool_doc_ids=list(pool_ids),
                        selected_doc_ids=sel_doc_ids,
                        p_sufficient=route_out.p_sufficient,
                        stop_search=route_out.stop_search,
                        bridge_terms=list(route_out.bridge_terms),
                        expansion_queries=[],
                        added_doc_ids=[],
                    )
                )
                break

            # Build next-round pool: keep top `k_keep` ranked passages + novel bridge-expanded hits.
            ranked_local = sorted(
                range(len(pool_ids)), key=lambda i: (-float(route_out.scores[i]), i)
            )
            kept_local = ranked_local[: min(self.k_keep, len(pool_ids))]
            kept_doc_ids = [pool_ids[i] for i in kept_local]
            n_novel_slots = max(0, self.pool_size - len(kept_doc_ids))
            exclude_set = set(pool_ids)

            added_ids: List[int] = []
            expansion_queries: List[str] = []

            if strategy == "frontier":
                per_cand = route_out.extras.get("per_cand_token_scores")
                unexpanded_anchors = [
                    li for li in kept_local if pool_ids[li] not in expanded_doc_ids
                ][: self.max_frontier_anchors]
                if not unexpanded_anchors:
                    unexpanded_anchors = kept_local[: self.max_frontier_anchors]

                slots_per_anchor = (
                    max(1, n_novel_slots // max(1, len(unexpanded_anchors)))
                    if unexpanded_anchors
                    else 0
                )
                for a_pos, local_i in enumerate(unexpanded_anchors):
                    doc_id = pool_ids[local_i]
                    expanded_doc_ids.add(doc_id)
                    rem_slots = n_novel_slots - len(added_ids)
                    if rem_slots <= 0:
                        break
                    alloc = rem_slots if a_pos == len(unexpanded_anchors) - 1 else min(slots_per_anchor, rem_slots)
                    info = per_cand.get(local_i) if isinstance(per_cand, dict) else None
                    if info is not None and info.get("char_spans") and info.get("span_logits"):
                        kept_t, focused_span = extract_cand_frontier_bridge(
                            cand_text=str(info.get("text") or pool_texts[local_i]),
                            char_spans=info["char_spans"],
                            span_logits=info["span_logits"],
                            queried_terms=queried_terms,
                            question=question,
                            bm25=bm25_ref,
                        )
                    else:
                        kept_t = [
                            (t, w)
                            for t, w in route_out.bridge_terms
                            if str(t).strip().lower() not in queried_terms
                        ]
                        focused_span = " ".join(t for t, _ in kept_t[:4])

                    for t, w in kept_t:
                        if float(w) > 0.0:
                            queried_terms.add(str(t).strip().lower())
                    for tok in bm25_tokenize(focused_span):
                        queried_terms.add(tok)

                    hits, q_desc = self._search_anchor(
                        question=question,
                        kept_terms=kept_t,
                        focused_span=focused_span,
                        n_slots=alloc,
                        exclude=exclude_set,
                    )
                    if q_desc:
                        expansion_queries.append(q_desc)
                    for h in hits:
                        if h not in exclude_set:
                            exclude_set.add(h)
                            added_ids.append(h)
            else:
                # Global v1-style AdaSparse + GLR span expansion.
                kept_t = [
                    (t, w)
                    for t, w in route_out.bridge_terms
                    if str(t).strip().lower() not in queried_terms
                ]
                raw_span = str(route_out.spans[0]["text"]) if route_out.spans else ""
                span_novel_toks = [
                    tok
                    for tok in bm25_tokenize(raw_span)
                    if tok not in STOPWORDS and tok not in queried_terms
                ]
                top_span = raw_span if span_novel_toks else ""
                for t, w in kept_t:
                    if float(w) > 0.0:
                        queried_terms.add(str(t).strip().lower())
                for tok in bm25_tokenize(top_span):
                    queried_terms.add(tok)
                hits, q_desc = self._search_anchor(
                    question=question,
                    kept_terms=kept_t,
                    focused_span=top_span,
                    n_slots=n_novel_slots,
                    exclude=exclude_set,
                )
                if q_desc:
                    expansion_queries.append(q_desc)
                added_ids.extend(hits)

            trace.append(
                SearchRoundTrace(
                    round_idx=round_idx,
                    pool_doc_ids=list(pool_ids),
                    selected_doc_ids=sel_doc_ids,
                    p_sufficient=route_out.p_sufficient,
                    stop_search=route_out.stop_search,
                    bridge_terms=list(route_out.bridge_terms),
                    expansion_queries=expansion_queries,
                    added_doc_ids=list(added_ids),
                )
            )

            if not added_ids:
                break
            pool_ids = kept_doc_ids + added_ids[:n_novel_slots]

        assert final_route is not None
        final_sel_ids = [
            pool_ids[i] for i in final_route.selected_indices if 0 <= i < len(pool_ids)
        ]
        final_sel_texts = [self.retriever.get_document(d) for d in final_sel_ids]
        return SearchResult(
            selected_doc_ids=final_sel_ids,
            selected_texts=final_sel_texts,
            rounds_executed=len(trace),
            stopped_early=stopped_early,
            final_route=final_route,
            trace=trace,
        )
