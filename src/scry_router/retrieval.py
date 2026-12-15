"""Production multi-round zero-decode retrieval (`BM25Index`, `RetrieverProtocol`, `MultiHopRetriever`)."""

from __future__ import annotations

import math
import re
from array import array
from collections import Counter
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Protocol, Sequence, Tuple, runtime_checkable

import numpy as np

from scry_router.config import (
    DEFAULT_MAX_PINNED_ANCHORS,
    DEFAULT_UTILITY_BETA,
    DEFAULT_UTILITY_LAMBDA,
    VALID_POOL_MERGE_STRATEGIES,
    VALID_RETRIEVAL_PRESETS,
)
from scry_router.decoders import (
    STOPWORDS,
    bm25_tokenize,
    extract_cand_frontier_bridge,
    terms_from_kept,
)
from scry_router.router import RouteResult, ScryRouter
from scry_router.set_head import resolve_utility_params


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
    best_round_idx: int = 1


def _round_retention_key(route_out: RouteResult, round_idx: int) -> Tuple[float, float, int]:
    """Ranking key for monotonic best-sufficiency round retention (ties prefer latest round)."""
    return (
        round(float(route_out.p_sufficient_operating), 9),
        round(float(route_out.suff_logit), 6),
        int(round_idx),
    )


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


def normalize_frontier_query(query: str) -> str:
    """Canonical `norm_alnum_v1` lowercase whitespace-collapsed key for cross-round query dedup."""
    return re.sub(r"[^a-z0-9]+", " ", str(query or "").lower()).strip()


def dedup_frontier_queries(
    queries: Sequence[Tuple[int, str]],
    issued_queries: set[str],
) -> List[Tuple[int, str]]:
    """Filter `(anchor_id, query_text)` pairs, skipping duplicates already in `issued_queries`.

    Mutates `issued_queries` in-place with normalized keys of accepted queries.
    """
    out: List[Tuple[int, str]] = []
    for anchor_id, q_text in queries:
        norm = normalize_frontier_query(q_text)
        if not norm or norm in issued_queries:
            continue
        issued_queries.add(norm)
        out.append((int(anchor_id), str(q_text).strip()))
    return out


def merge_round_pool_anchor_rr(
    pinned_anchor_ids: Sequence[int],
    frontier_streams: Sequence[Sequence[int]],
    *,
    pool_size: int = 20,
    max_pinned_anchors: int = DEFAULT_MAX_PINNED_ANCHORS,
    prior_pinned_ids: Optional[Sequence[int]] = None,
    cumulative_anchors: bool = False,
    fallback_ids: Optional[Sequence[int]] = None,
) -> List[int]:
    """Anchor-Pinned Round-Robin (`Anchor-RR`) multi-round pool merger.

    Steps:
      1. **Anchor Pinning:** Pins `pinned_anchor_ids` (`S_{t-1}^*`, plus `prior_pinned_ids`
         when `cumulative_anchors=True`) deduplicated at the front of the pool, capped at
         `min(max_pinned_anchors, pool_size)`, so verified earlier hops are never evicted.
      2. **Deterministic Round-Robin Fill:** Fills remaining `pool_size - |pinned|` slots by
         interleaving rank-1, rank-2, ... novel hits across each anchor's frontier stream,
         deduplicating by canonical document ID so one dominant branch cannot crowd out another.
      3. **Optional Fallback Fill:** If frontier streams are shorter than remaining slots,
         backfills deterministically from `fallback_ids` without duplicates.
    """
    k_pool = max(0, int(pool_size))
    if k_pool == 0:
        return []
    pin_cap = min(max(0, int(max_pinned_anchors)), k_pool)

    out: List[int] = []
    seen: set[int] = set()

    # Step 1: Pin S_{t-1}^* (and optional cumulative prior anchors) up to pin_cap.
    pin_sources: List[Sequence[int]] = [pinned_anchor_ids]
    if cumulative_anchors and prior_pinned_ids:
        pin_sources.append(prior_pinned_ids)
    for src in pin_sources:
        for raw_d in src:
            if len(out) >= pin_cap:
                break
            d = int(raw_d)
            if d not in seen:
                seen.add(d)
                out.append(d)
        if len(out) >= pin_cap:
            break

    # Step 2: Deterministic per-branch cursor round-robin across frontier streams.
    streams = [[int(d) for d in st] for st in frontier_streams if len(st) > 0]
    cursors = [0] * len(streams)
    while len(out) < k_pool and streams:
        progressed = False
        for s_idx, stream in enumerate(streams):
            if len(out) >= k_pool:
                break
            cur = cursors[s_idx]
            while cur < len(stream):
                d = stream[cur]
                cur += 1
                if d not in seen:
                    seen.add(d)
                    out.append(d)
                    progressed = True
                    break
            cursors[s_idx] = cur
        if not progressed:
            break

    # Step 3: Optional deterministic fallback backfill.
    if fallback_ids and len(out) < k_pool:
        for raw_d in fallback_ids:
            if len(out) >= k_pool:
                break
            d = int(raw_d)
            if d not in seen:
                seen.add(d)
                out.append(d)

    return out[:k_pool]


class MultiHopRetriever:
    """Zero-decode multi-round retriever for Scry v2.1 (`U_{lambda, beta}` + `Anchor-RR` + batch compaction).

    Presets:
      - `"v21_recall_rr"` *(default)*: Recall-weighted `U_{0.25, 1.50}` set decoding +
        `merge_round_pool_anchor_rr` (`max_pinned_anchors=6`, cumulative anchors, cross-round
        frontier query dedup).
      - `"paper_v21_repro"`: Exact published Scry V2 / V2.1 unseal reproduction (`u14` /
        `U_{0.25, 1.00}` + legacy pool merging).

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
        retain_best_round: bool = True,
        preset: str = "v21_recall_rr",
        pool_merge_strategy: Optional[str] = None,
        max_pinned_anchors: int = DEFAULT_MAX_PINNED_ANCHORS,
        cumulative_anchors: Optional[bool] = None,
        decode_mode: Optional[str] = None,
        utility_lambda: Optional[float] = None,
        utility_beta: Optional[float] = None,
        utility_beta_mid: Optional[float] = None,
        utility_beta_final: Optional[float] = None,
    ) -> None:
        if expansion_strategy not in ("auto", "frontier", "global"):
            raise ValueError(
                f"expansion_strategy must be 'auto', 'frontier', or 'global', got {expansion_strategy!r}"
            )
        if preset not in VALID_RETRIEVAL_PRESETS:
            raise ValueError(
                f"preset must be one of {VALID_RETRIEVAL_PRESETS}, got {preset!r}"
            )
        if int(pool_size) < 1:
            raise ValueError(f"pool_size must be >= 1, got {pool_size!r}")
        if int(k_keep) < 1:
            raise ValueError(f"k_keep must be >= 1, got {k_keep!r}")
        if int(max_pinned_anchors) < 1:
            raise ValueError(f"max_pinned_anchors must be >= 1, got {max_pinned_anchors!r}")

        eff_merge = (
            ("anchor_rr" if preset == "v21_recall_rr" else "legacy")
            if pool_merge_strategy is None
            else str(pool_merge_strategy)
        )
        if eff_merge not in VALID_POOL_MERGE_STRATEGIES:
            raise ValueError(
                f"pool_merge_strategy must be one of {VALID_POOL_MERGE_STRATEGIES}, got {eff_merge!r}"
            )

        if preset == "v21_recall_rr":
            default_lam: Optional[float] = DEFAULT_UTILITY_LAMBDA
            default_beta: Optional[float] = DEFAULT_UTILITY_BETA
            default_decode: Optional[str] = "u_lambda_beta"
            default_cum = True
        else:
            # Exact published V2.1 unseal reproduction: explicit U_{0.25, 1.00} ("u14")
            # and legacy multi-round pool merging.
            default_lam = 0.25
            default_beta = 1.00
            default_decode = "u14"
            default_cum = False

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
        self.retain_best_round = bool(retain_best_round)
        self.preset = str(preset)
        self.pool_merge_strategy = eff_merge
        self.max_pinned_anchors = int(max_pinned_anchors)
        self.cumulative_anchors = (
            default_cum if cumulative_anchors is None else bool(cumulative_anchors)
        )
        self.decode_mode: Optional[str] = default_decode if decode_mode is None else str(decode_mode)
        self.utility_lambda: Optional[float] = (
            float(utility_lambda)
            if utility_lambda is not None
            else (default_lam if decode_mode is None else None)
        )
        self.utility_beta: Optional[float] = (
            float(utility_beta)
            if utility_beta is not None
            else (default_beta if decode_mode is None else None)
        )
        self.utility_beta_mid: Optional[float] = (
            float(utility_beta_mid) if utility_beta_mid is not None else None
        )
        self.utility_beta_final: Optional[float] = (
            float(utility_beta_final) if utility_beta_final is not None else None
        )
        # Eagerly validate utility parameters at construction time.
        for b_chk in (self.utility_beta, self.utility_beta_mid, self.utility_beta_final):
            if self.decode_mode is not None or self.utility_lambda is not None or b_chk is not None:
                resolve_utility_params(
                    utility="u_lambda_beta" if self.decode_mode is None else self.decode_mode,
                    utility_lambda=self.utility_lambda,
                    utility_beta=b_chk,
                )

    def _round_decode_kwargs(
        self,
        is_last_round: bool,
        *,
        decode_mode: Optional[str] = None,
        utility_lambda: Optional[float] = None,
        utility_beta: Optional[float] = None,
        utility_beta_mid: Optional[float] = None,
        utility_beta_final: Optional[float] = None,
    ) -> Dict[str, Any]:
        inherit_util = decode_mode is None
        eff_dm = self.decode_mode if inherit_util else decode_mode
        eff_lam = (
            self.utility_lambda
            if (utility_lambda is None and inherit_util)
            else utility_lambda
        )
        base_beta = (
            self.utility_beta
            if (utility_beta is None and inherit_util)
            else utility_beta
        )
        if is_last_round:
            eff_beta = (
                utility_beta_final
                if utility_beta_final is not None
                else (
                    self.utility_beta_final
                    if (inherit_util and self.utility_beta_final is not None and utility_beta is None)
                    else base_beta
                )
            )
        else:
            eff_beta = (
                utility_beta_mid
                if utility_beta_mid is not None
                else (
                    self.utility_beta_mid
                    if (inherit_util and self.utility_beta_mid is not None and utility_beta is None)
                    else base_beta
                )
            )
        out: Dict[str, Any] = {}
        if eff_dm is not None:
            out["decode_mode"] = eff_dm
        if eff_lam is not None:
            out["utility_lambda"] = eff_lam
        if eff_beta is not None:
            out["utility_beta"] = eff_beta
        return out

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

    def _resolve_strategy(self, eff_rounds: int) -> str:
        del eff_rounds
        strategy = self.expansion_strategy
        if strategy == "auto":
            return "frontier"
        return strategy

    def _expand_pool_for_round(
        self,
        *,
        question: str,
        pool_ids: List[int],
        pool_texts: List[str],
        route_out: RouteResult,
        strategy: str,
        queried_terms: set[str],
        expanded_doc_ids: set[int],
        bm25_ref: Optional[BM25Index],
        issued_queries: Optional[set[str]] = None,
        prior_pinned_ids: Optional[List[int]] = None,
    ) -> Tuple[List[int], List[int], List[str]]:
        """Build next-round pool using either `anchor_rr` (Anchor-Pinned Round-Robin) or `legacy`."""
        ranked_local = sorted(
            range(len(pool_ids)), key=lambda i: (-float(route_out.scores[i]), i)
        )
        kept_local = ranked_local[: min(self.k_keep, len(pool_ids))]
        kept_doc_ids = [pool_ids[i] for i in kept_local]
        orig_pool_set = set(pool_ids)

        if self.pool_merge_strategy == "anchor_rr":
            # Step 1: Head 1B selected anchors S_{t-1}^* (fall back to top-k_keep if empty).
            sel_local = [i for i in route_out.selected_indices if 0 <= i < len(pool_ids)]
            pinned_anchor_ids = (
                [pool_ids[i] for i in sel_local] if sel_local else list(kept_doc_ids)
            )
            pin_preview = merge_round_pool_anchor_rr(
                pinned_anchor_ids=pinned_anchor_ids,
                frontier_streams=[],
                pool_size=self.pool_size,
                max_pinned_anchors=self.max_pinned_anchors,
                prior_pinned_ids=prior_pinned_ids,
                cumulative_anchors=self.cumulative_anchors,
            )
            if prior_pinned_ids is not None:
                prior_pinned_ids[:] = pin_preview
            n_novel_slots = max(0, self.pool_size - len(pin_preview))
            exclude_base = set(pin_preview) | orig_pool_set
            issued = issued_queries if issued_queries is not None else set()

            expansion_queries: List[str] = []
            frontier_streams: List[List[int]] = []

            if n_novel_slots > 0 and strategy == "frontier":
                per_cand = route_out.extras.get("per_cand_token_scores")
                # Prioritize unexpanded selected anchors S_{t-1}^*, then top-ranked backups.
                ordered_candidates = list(dict.fromkeys(sel_local + kept_local))
                unexpanded_anchors = [
                    li for li in ordered_candidates if pool_ids[li] not in expanded_doc_ids
                ][: self.max_frontier_anchors]
                if not unexpanded_anchors:
                    unexpanded_anchors = ordered_candidates[: self.max_frontier_anchors]

                for local_i in unexpanded_anchors:
                    doc_id = pool_ids[local_i]
                    expanded_doc_ids.add(doc_id)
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
                            if normalize_frontier_query(t)
                            and normalize_frontier_query(t) not in queried_terms
                        ]
                        focused_span = " ".join(t for t, _ in kept_t[:4])

                    raw_q_desc = str(focused_span or "").strip() or " ".join(
                        w for w, _ in kept_t[:6]
                    )
                    q_norm = normalize_frontier_query(raw_q_desc)
                    if not q_norm or q_norm in issued:
                        continue
                    issued.add(q_norm)

                    for t, w in kept_t:
                        if float(w) > 0.0:
                            t_norm = normalize_frontier_query(t)
                            if t_norm:
                                queried_terms.add(t_norm)
                    for tok in bm25_tokenize(focused_span):
                        queried_terms.add(tok)

                    hits, q_desc = self._search_anchor(
                        question=question,
                        kept_terms=kept_t,
                        focused_span=focused_span,
                        n_slots=max(n_novel_slots, 1),
                        exclude=exclude_base,
                    )
                    if q_desc:
                        expansion_queries.append(q_desc)
                    if hits:
                        frontier_streams.append(hits)
            elif n_novel_slots > 0:
                kept_t = [
                    (t, w)
                    for t, w in route_out.bridge_terms
                    if normalize_frontier_query(t)
                    and normalize_frontier_query(t) not in queried_terms
                ]
                raw_span = str(route_out.spans[0]["text"]) if route_out.spans else ""
                span_novel_toks = [
                    tok
                    for tok in bm25_tokenize(raw_span)
                    if tok not in STOPWORDS and tok not in queried_terms
                ]
                top_span = raw_span if span_novel_toks else ""
                raw_q_desc = top_span or " ".join(w for w, _ in kept_t[:6])
                q_norm = normalize_frontier_query(raw_q_desc)
                if q_norm and q_norm not in issued:
                    issued.add(q_norm)
                    for t, w in kept_t:
                        if float(w) > 0.0:
                            t_norm = normalize_frontier_query(t)
                            if t_norm:
                                queried_terms.add(t_norm)
                    for tok in bm25_tokenize(top_span):
                        queried_terms.add(tok)
                    hits, q_desc = self._search_anchor(
                        question=question,
                        kept_terms=kept_t,
                        focused_span=top_span,
                        n_slots=max(n_novel_slots, 1),
                        exclude=exclude_base,
                    )
                    if q_desc:
                        expansion_queries.append(q_desc)
                    if hits:
                        frontier_streams.append(hits)

            next_pool_ids = merge_round_pool_anchor_rr(
                pinned_anchor_ids=pin_preview,
                frontier_streams=frontier_streams,
                pool_size=self.pool_size,
                max_pinned_anchors=self.max_pinned_anchors,
                cumulative_anchors=False,
                fallback_ids=pool_ids,
            )
            added_ids = [d for d in next_pool_ids if d not in orig_pool_set]
            return next_pool_ids, added_ids, expansion_queries

        # Legacy pool merger (`preset="paper_v21_repro"` / `pool_merge_strategy="legacy"`).
        n_novel_slots = max(0, self.pool_size - len(kept_doc_ids))
        exclude_set = set(pool_ids)

        added_ids = []
        expansion_queries = []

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
                alloc = (
                    rem_slots
                    if a_pos == len(unexpanded_anchors) - 1
                    else min(slots_per_anchor, rem_slots)
                )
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
            # Unsplit global AdaSparse + GLR span expansion (useful for single-chain lexical BM25).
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

        next_pool_ids = kept_doc_ids + added_ids[:n_novel_slots]
        return next_pool_ids, added_ids, expansion_queries

    def search(
        self,
        question: str,
        *,
        max_rounds: Optional[int] = None,
        operating_point: Optional[str] = None,
        selection_policy: Optional[str] = None,
        initial_doc_ids: Optional[Sequence[int]] = None,
        retain_best_round: Optional[bool] = None,
        decode_mode: Optional[str] = None,
        utility_lambda: Optional[float] = None,
        utility_beta: Optional[float] = None,
        utility_beta_mid: Optional[float] = None,
        utility_beta_final: Optional[float] = None,
    ) -> SearchResult:
        """Execute a zero-decode multi-round search and return the routed final evidence set."""
        eff_rounds = self.max_rounds if max_rounds is None else max(1, int(max_rounds))
        eff_op = self.operating_point if operating_point is None else str(operating_point)
        eff_pol = self.selection_policy if selection_policy is None else selection_policy
        eff_retain_best = (
            self.retain_best_round if retain_best_round is None else bool(retain_best_round)
        )
        bm25_ref = self.retriever if isinstance(self.retriever, BM25Index) else None
        strategy = self._resolve_strategy(eff_rounds)

        pool_ids: List[int] = (
            list(dict.fromkeys(int(d) for d in initial_doc_ids))[: self.pool_size]
            if initial_doc_ids is not None
            else self.retriever.search_text(question, k=self.pool_size)
        )

        queried_terms: set[str] = set()
        expanded_doc_ids: set[int] = set()
        issued_queries: set[str] = set()
        prior_pinned_ids: List[int] = []
        trace: List[SearchRoundTrace] = []
        stopped_early = False
        best_route: Optional[RouteResult] = None
        best_pool_ids: List[int] = list(pool_ids)
        best_round_idx: int = 1
        best_key: Optional[Tuple[float, float, int]] = None

        for round_idx in range(1, eff_rounds + 1):
            pool_texts = [self.retriever.get_document(d) for d in pool_ids]
            is_last_round = round_idx == eff_rounds
            dec_kwargs = self._round_decode_kwargs(
                is_last_round=is_last_round,
                decode_mode=decode_mode,
                utility_lambda=utility_lambda,
                utility_beta=utility_beta,
                utility_beta_mid=utility_beta_mid,
                utility_beta_final=utility_beta_final,
            )
            route_out = self.router.route(
                question=question,
                candidates=pool_texts,
                bm25=bm25_ref,
                operating_point=eff_op,
                selection_policy=eff_pol,
                decode_spans=(not is_last_round),
                bridge_anchor_mode="top4" if strategy == "frontier" else None,
                return_token_scores=(not is_last_round and strategy == "frontier"),
                **dec_kwargs,
            )
            sel_doc_ids = [pool_ids[i] for i in route_out.selected_indices if 0 <= i < len(pool_ids)]

            if route_out.stop_search:
                best_route = route_out
                best_pool_ids = list(pool_ids)
                best_round_idx = round_idx
                best_key = _round_retention_key(route_out, round_idx)
                if not is_last_round:
                    stopped_early = True
            elif eff_retain_best:
                key = _round_retention_key(route_out, round_idx)
                if best_route is None or best_key is None or key >= best_key:
                    best_route = route_out
                    best_pool_ids = list(pool_ids)
                    best_round_idx = round_idx
                    best_key = key
            else:
                best_route = route_out
                best_pool_ids = list(pool_ids)
                best_round_idx = round_idx

            if is_last_round or route_out.stop_search:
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

            next_pool_ids, added_ids, expansion_queries = self._expand_pool_for_round(
                question=question,
                pool_ids=pool_ids,
                pool_texts=pool_texts,
                route_out=route_out,
                strategy=strategy,
                queried_terms=queried_terms,
                expanded_doc_ids=expanded_doc_ids,
                bm25_ref=bm25_ref,
                issued_queries=issued_queries,
                prior_pinned_ids=prior_pinned_ids,
            )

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
            pool_ids = next_pool_ids

        assert best_route is not None
        final_sel_ids = [
            best_pool_ids[i] for i in best_route.selected_indices if 0 <= i < len(best_pool_ids)
        ]
        final_sel_texts = [self.retriever.get_document(d) for d in final_sel_ids]
        return SearchResult(
            selected_doc_ids=final_sel_ids,
            selected_texts=final_sel_texts,
            rounds_executed=len(trace),
            stopped_early=stopped_early,
            final_route=best_route,
            trace=trace,
            best_round_idx=best_round_idx,
        )

    def search_batch(
        self,
        questions: Sequence[str],
        *,
        batch_size: int = 16,
        max_rounds: Optional[int] = None,
        operating_point: Optional[str] = None,
        selection_policy: Optional[str] = None,
        initial_doc_ids_list: Optional[Sequence[Sequence[int]]] = None,
        retain_best_round: Optional[bool] = None,
        decode_mode: Optional[str] = None,
        utility_lambda: Optional[float] = None,
        utility_beta: Optional[float] = None,
        utility_beta_mid: Optional[float] = None,
        utility_beta_final: Optional[float] = None,
    ) -> List[SearchResult]:
        """Batched multi-round search with physical active-slot compaction across rounds.

        Queries that halt (`stop_search == True`) or yield zero novel expansion hits are
        physically removed from `active_slots` before the next round so Round `2..T`
        retriever queries and `router.route_batch(...)` prefills run strictly on remaining
        unhalted queries.
        """
        n = len(questions)
        if n == 0:
            return []
        if initial_doc_ids_list is not None and len(initial_doc_ids_list) != n:
            raise ValueError(
                f"questions ({n}) and initial_doc_ids_list ({len(initial_doc_ids_list)}) length mismatch"
            )

        eff_rounds = self.max_rounds if max_rounds is None else max(1, int(max_rounds))
        eff_op = self.operating_point if operating_point is None else str(operating_point)
        eff_pol = self.selection_policy if selection_policy is None else selection_policy
        eff_retain_best = (
            self.retain_best_round if retain_best_round is None else bool(retain_best_round)
        )
        bm25_ref = self.retriever if isinstance(self.retriever, BM25Index) else None
        strategy = self._resolve_strategy(eff_rounds)
        bs = max(1, int(batch_size))

        pool_ids_list: List[List[int]] = []
        for i, q in enumerate(questions):
            if initial_doc_ids_list is not None:
                pool_ids_list.append(
                    list(dict.fromkeys(int(d) for d in initial_doc_ids_list[i]))[: self.pool_size]
                )
            else:
                pool_ids_list.append(self.retriever.search_text(str(q), k=self.pool_size))

        queried_terms_list: List[set[str]] = [set() for _ in range(n)]
        expanded_doc_ids_list: List[set[int]] = [set() for _ in range(n)]
        issued_queries_list: List[set[str]] = [set() for _ in range(n)]
        prior_pinned_list: List[List[int]] = [[] for _ in range(n)]
        traces: List[List[SearchRoundTrace]] = [[] for _ in range(n)]
        stopped_early_flags: List[bool] = [False] * n
        best_routes: List[Optional[RouteResult]] = [None] * n
        best_pools: List[List[int]] = [list(p) for p in pool_ids_list]
        best_round_indices: List[int] = [1] * n
        best_keys: List[Optional[Tuple[float, float, int]]] = [None] * n

        active_slots: List[int] = list(range(n))

        for round_idx in range(1, eff_rounds + 1):
            if not active_slots:
                break
            is_last_round = round_idx == eff_rounds
            active_qs = [str(questions[i]) for i in active_slots]
            active_pools_texts = [
                [self.retriever.get_document(d) for d in pool_ids_list[i]] for i in active_slots
            ]
            dec_kwargs = self._round_decode_kwargs(
                is_last_round=is_last_round,
                decode_mode=decode_mode,
                utility_lambda=utility_lambda,
                utility_beta=utility_beta,
                utility_beta_mid=utility_beta_mid,
                utility_beta_final=utility_beta_final,
            )

            route_outs = self.router.route_batch(
                questions=active_qs,
                candidates_list=active_pools_texts,
                bm25=bm25_ref,
                operating_point=eff_op,
                selection_policy=eff_pol,
                batch_size=bs,
                decode_spans=(not is_last_round),
                bridge_anchor_mode="top4" if strategy == "frontier" else None,
                return_token_scores=(not is_last_round and strategy == "frontier"),
                **dec_kwargs,
            )

            next_active_slots: List[int] = []
            for slot_pos, item_idx in enumerate(active_slots):
                route_out = route_outs[slot_pos]
                pool_ids = pool_ids_list[item_idx]
                pool_texts = active_pools_texts[slot_pos]
                sel_doc_ids = [
                    pool_ids[i] for i in route_out.selected_indices if 0 <= i < len(pool_ids)
                ]

                if route_out.stop_search:
                    best_routes[item_idx] = route_out
                    best_pools[item_idx] = list(pool_ids)
                    best_round_indices[item_idx] = round_idx
                    best_keys[item_idx] = _round_retention_key(route_out, round_idx)
                    if not is_last_round:
                        stopped_early_flags[item_idx] = True
                elif eff_retain_best:
                    key = _round_retention_key(route_out, round_idx)
                    prev_key = best_keys[item_idx]
                    if best_routes[item_idx] is None or prev_key is None or key >= prev_key:
                        best_routes[item_idx] = route_out
                        best_pools[item_idx] = list(pool_ids)
                        best_round_indices[item_idx] = round_idx
                        best_keys[item_idx] = key
                else:
                    best_routes[item_idx] = route_out
                    best_pools[item_idx] = list(pool_ids)
                    best_round_indices[item_idx] = round_idx

                if is_last_round or route_out.stop_search:
                    traces[item_idx].append(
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
                    continue

                next_pool_ids, added_ids, expansion_queries = self._expand_pool_for_round(
                    question=str(questions[item_idx]),
                    pool_ids=pool_ids,
                    pool_texts=pool_texts,
                    route_out=route_out,
                    strategy=strategy,
                    queried_terms=queried_terms_list[item_idx],
                    expanded_doc_ids=expanded_doc_ids_list[item_idx],
                    bm25_ref=bm25_ref,
                    issued_queries=issued_queries_list[item_idx],
                    prior_pinned_ids=prior_pinned_list[item_idx],
                )
                traces[item_idx].append(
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
                if added_ids:
                    pool_ids_list[item_idx] = next_pool_ids
                    next_active_slots.append(item_idx)

            active_slots = next_active_slots

        results: List[SearchResult] = []
        for i in range(n):
            b_route = best_routes[i]
            assert b_route is not None
            b_pool = best_pools[i]
            final_sel_ids = [
                b_pool[idx] for idx in b_route.selected_indices if 0 <= idx < len(b_pool)
            ]
            final_sel_texts = [self.retriever.get_document(d) for d in final_sel_ids]
            results.append(
                SearchResult(
                    selected_doc_ids=final_sel_ids,
                    selected_texts=final_sel_texts,
                    rounds_executed=len(traces[i]),
                    stopped_early=stopped_early_flags[i],
                    final_route=b_route,
                    trace=traces[i],
                    best_round_idx=best_round_indices[i],
                )
            )
        return results
