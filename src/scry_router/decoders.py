"""Zero-decode AdaSparse K=8 bridge-term extractor and 2-state GLR-Viterbi span decoder."""

from __future__ import annotations

import math
import re
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "been", "being", "by", "did", "do", "does",
    "for", "from", "had", "has", "have", "he", "her", "hers", "him", "his", "how", "i", "if",
    "in", "into", "is", "it", "its", "of", "on", "or", "she", "that", "the", "their", "them",
    "there", "these", "they", "this", "to", "was", "we", "were", "what", "when", "where",
    "which", "who", "whom", "whose", "why", "will", "with", "would", "you", "your",
}

ADA_CFG: Dict[str, Any] = {
    "beta_sparse": 6.0,
    "alpha_mass": 0.75,
    "tau_rel": 0.15,
    "k_max": 8,
    "w_right": 2,
    "exclude_q": True,
}

GLR_BM25: Dict[str, Any] = {
    "tau0": 1.5,
    "beta_open": 0.5,
    "beta_len": 0.05,
    "max_len": 6,
    "w_right_pre": 0,
}


def bm25_tokenize(text: str) -> List[str]:
    return re.findall(r"[a-z0-9]+", str(text).lower())


def bm25_word_idf(
    bm25: Optional[Any],
    word: str,
    fallback_df_map: Optional[Dict[str, int]] = None,
    n_docs: int = 1,
) -> float:
    """Compute Okapi BM25 IDF compatible with `BM25Index`, `postings`-based indices, or fallback dict."""
    if bm25 is not None and hasattr(bm25, "word_idf"):
        return float(bm25.word_idf(word))
    if bm25 is not None and hasattr(bm25, "postings") and hasattr(bm25, "n_docs"):
        p = bm25.postings.get(word)
        df = int(p[0].size) if p is not None else 0
        nd = int(bm25.n_docs)
    elif fallback_df_map is not None:
        df = int(fallback_df_map.get(word, 0))
        nd = max(2, int(n_docs))
    else:
        return 0.5 if word in STOPWORDS else 5.0
    return math.log(1.0 + (nd - df + 0.5) / (df + 0.5))


def widen_1d_right(a: np.ndarray, w: int) -> np.ndarray:
    """Right-directed max-filter of width `w` (captures multi-token entity tails)."""
    if w <= 0 or a.size == 0:
        return a.copy()
    out = a.copy()
    for d in range(1, w + 1):
        if d < a.size:
            out[d:] = np.maximum(out[d:], a[:-d])
    return out


def extract_word_snapped_span(
    passage: str,
    char_spans: Sequence[Tuple[int, int]],
    a: int,
    b: int,
) -> str:
    """Decode token indices `[a..b]` to passage text, snapping outward to full words."""
    if not char_spans:
        return ""
    a = max(0, min(a, len(char_spans) - 1))
    b = max(a, min(b, len(char_spans) - 1))
    cs = int(char_spans[a][0])
    ce = int(char_spans[b][1])
    n_c = len(passage)
    cs = max(0, min(cs, n_c))
    ce = max(cs, min(ce, n_c))
    while cs > 0 and passage[cs - 1].isalnum():
        cs -= 1
    while ce < n_c and passage[ce].isalnum():
        ce += 1
    return passage[cs:ce].strip(" \t\n\r.,;:!?\"'()[]{}")


def extract_adasparse_kept(
    question: str,
    p_texts: Sequence[str],
    cs_list: Sequence[Sequence[Tuple[int, int]]],
    attn_list: Sequence[np.ndarray],
    bm25: Optional[Any] = None,
    k_max: int = 8,
    alpha_mass: float = 0.75,
    tau_rel: float = 0.15,
    w_right: int = 2,
    exclude_q: bool = True,
    exclude_terms: Optional[Sequence[str] | set[str]] = None,
) -> Tuple[List[Tuple[str, float]], Dict[str, float], float]:
    """Extract top-K sparse bridge terms weighted by right-widened attention * corpus IDF."""
    q_set = set(bm25_tokenize(question))
    excl_set = (
        {w for t in exclude_terms for w in bm25_tokenize(str(t))}
        if exclude_terms
        else set()
    )
    w_vecs = [widen_1d_right(a.astype(np.float32), w_right) for a in attn_list]
    tot = float(sum(float(w.sum()) for w in w_vecs))
    if tot > 1e-12:
        w_vecs = [w / tot for w in w_vecs]

    cand_u: Dict[str, float] = {}
    for p_txt, c_spans, w_vec in zip(p_texts, cs_list, w_vecs):
        if not c_spans or w_vec.size == 0:
            continue
        n_spans = min(len(c_spans), int(w_vec.size))
        span_ptr = 0
        for m in re.finditer(r"[a-zA-Z0-9]+", p_txt):
            ws, we = m.start(), m.end()
            word = m.group(0).lower()
            if word in STOPWORDS or (exclude_q and word in q_set) or (word in excl_set):
                continue
            while span_ptr < n_spans and c_spans[span_ptr][1] <= ws:
                span_ptr += 1
            best_a = 0.0
            for ti in range(span_ptr, n_spans):
                ts, te = c_spans[ti]
                if ts >= we:
                    break
                if te > ws:
                    val = float(w_vec[ti])
                    if val > best_a:
                        best_a = val
            if best_a > 0.0:
                cand_u[word] = cand_u.get(word, 0.0) + best_a

    if not cand_u:
        return [], {}, 1.0

    scored = sorted(
        ((w, u * bm25_word_idf(bm25, w)) for w, u in cand_u.items()),
        key=lambda x: x[1],
        reverse=True,
    )
    tot_imp = sum(v for _, v in scored)
    if tot_imp <= 1e-12:
        return [], cand_u, 1.0

    top1 = scored[0][1]
    kept_raw: List[Tuple[str, float]] = []
    cum = 0.0
    for w, imp in scored:
        if len(kept_raw) >= k_max:
            break
        if len(kept_raw) > 0 and (imp < tau_rel * top1 or cum >= alpha_mass * tot_imp):
            break
        kept_raw.append((w, imp))
        cum += imp

    k_tot = sum(v for _, v in kept_raw)
    kept = [(w, v / k_tot) for w, v in kept_raw] if k_tot > 1e-12 else []
    if len(kept) >= 2:
        ent = -sum(p * math.log(max(p, 1e-12)) for _, p in kept)
        h_norm = ent / math.log(len(kept))
    else:
        h_norm = 0.0
    return kept, cand_u, h_norm


def terms_from_kept(
    question: str,
    kept: Sequence[Tuple[str, float]],
    beta: float = 6.0,
) -> List[Tuple[str, float]]:
    """Combine base question tokens (`wt=1.0`) with `beta * p_w` sparse bridge terms."""
    tw: Dict[str, float] = {}
    for t in bm25_tokenize(question):
        tw[t] = tw.get(t, 0.0) + 1.0
    for w, p in kept:
        tw[w] = tw.get(w, 0.0) + float(beta) * float(p)
    return list(tw.items())


def decode_glr_viterbi_span_multi(
    attn_list: Sequence[np.ndarray],
    tau0: float = 1.5,
    beta_open: float = 0.5,
    beta_len: float = 0.05,
    max_span_len: int = 10,
    w_right_pre: int = 0,
) -> Tuple[int, int, int, float]:
    """Exact `O(sum L_m)` Huber-baseline Lorden GLR / Forney 2-state Viterbi span decoder."""
    if len(attn_list) == 0:
        return 0, 0, 0, -1e9

    vecs: List[np.ndarray] = []
    for a in attn_list:
        af = a.astype(np.float64, copy=True)
        if w_right_pre > 0 and af.size > 0:
            af = widen_1d_right(af, w_right_pre)
        vecs.append(af)
    if w_right_pre > 0:
        tot = float(sum(float(v.sum()) for v in vecs))
        if tot > 1e-12:
            vecs = [v / tot for v in vecs]

    log_vecs = [np.log(np.clip(v, 1e-7, None)) for v in vecs if v.size > 0]
    if not log_vecs:
        return 0, 0, 0, -1e9
    valid_vals = np.concatenate(log_vecs, axis=0)
    mu0 = float(np.median(valid_vals))
    mad = float(np.median(np.abs(valid_vals - mu0)))
    sigma0 = max(1.4826 * mad, float(np.std(valid_vals)) * 0.25, 1e-4)

    best_p, best_a, best_b = 0, 0, 0
    best_val = -1e18

    for p, v in enumerate(vecs):
        lp = int(v.size)
        if lp == 0:
            continue
        s_p = np.log(np.clip(v, 1e-7, None))
        ell = (s_p - mu0) / sigma0 - tau0
        csum = np.empty(lp + 1, dtype=np.float64)
        csum[0] = 0.0
        np.cumsum(ell, out=csum[1:])

        max_w = min(int(max_span_len), lp)
        for width in range(1, max_w + 1):
            scores_w = (csum[width:] - csum[:-width]) - (beta_open + (width - 1) * beta_len)
            idx = int(np.argmax(scores_w))
            val = float(scores_w[idx])
            if val > best_val:
                best_val = val
                best_p = p
                best_a = idx
                best_b = idx + width - 1

    return best_p, best_a, best_b, float(best_val)


def decode_glr_spans_per_candidate(
    p_texts: Sequence[str],
    cs_list: Sequence[Sequence[Tuple[int, int]]],
    attn_list: Sequence[np.ndarray],
    cand_indices: Optional[Sequence[int]] = None,
    tau0: float = 1.5,
    beta_open: float = 0.5,
    beta_len: float = 0.05,
    max_len: int = 10,
    w_right_pre: int = 0,
) -> List[Dict[str, Any]]:
    """Decode one best contiguous GLR-Viterbi span for each selected candidate passage."""
    idxs = list(range(len(p_texts))) if cand_indices is None else [int(i) for i in cand_indices]
    spans: List[Dict[str, Any]] = []
    for c_idx in idxs:
        if not (0 <= c_idx < len(p_texts)):
            continue
        attn_arr = attn_list[c_idx]
        if attn_arr.size == 0 or not cs_list[c_idx]:
            continue
        _, ba, bb, score = decode_glr_viterbi_span_multi(
            [attn_arr],
            tau0=tau0,
            beta_open=beta_open,
            beta_len=beta_len,
            max_span_len=max_len,
            w_right_pre=w_right_pre,
        )
        text = extract_word_snapped_span(p_texts[c_idx], cs_list[c_idx], ba, bb)
        spans.append(
            {
                "cand_idx": int(c_idx),
                "tok_start": int(ba),
                "tok_end": int(bb),
                "text": text,
                "score": float(score),
            }
        )
    spans.sort(key=lambda x: x["score"], reverse=True)
    return spans


def extract_cand_frontier_bridge(
    cand_text: str,
    char_spans: Sequence[Tuple[int, int]],
    span_logits: Sequence[float] | np.ndarray,
    queried_terms: Optional[Sequence[str] | set[str]] = None,
    question: str = "",
    bm25: Optional[Any] = None,
    ada_cfg: Optional[Dict[str, Any]] = None,
    glr_cfg: Optional[Dict[str, Any]] = None,
) -> Tuple[List[Tuple[str, float]], str]:
    """Per-candidate frontier Head-3 extractor masking `queried_terms` BEFORE AdaSparse & GLR-Viterbi."""
    logits = np.asarray(span_logits, dtype=np.float32).reshape(-1)
    n_tok = min(int(logits.size), len(char_spans))
    if n_tok == 0 or not cand_text:
        return [], ""
    logits = logits[:n_tok]
    cs_trim = list(char_spans[:n_tok])

    excl_set = (
        {w for t in queried_terms for w in bm25_tokenize(str(t))}
        if queried_terms
        else set()
    )
    q_set = set(bm25_tokenize(question)) if question else set()

    tok_masked = np.zeros(n_tok, dtype=bool)
    if excl_set:
        span_ptr = 0
        for m in re.finditer(r"[a-zA-Z0-9]+", cand_text):
            if m.group(0).lower() not in excl_set:
                continue
            ws, we = m.start(), m.end()
            while span_ptr < n_tok and cs_trim[span_ptr][1] <= ws:
                span_ptr += 1
            for ti in range(span_ptr, n_tok):
                ts, te = cs_trim[ti]
                if ts >= we:
                    break
                if te > ws:
                    tok_masked[ti] = True

    if bool(tok_masked.all()):
        return [], ""

    masked_logits = np.where(tok_masked, -1.0e9, logits)
    shifted = masked_logits - float(masked_logits.max())
    ex = np.where(tok_masked, 0.0, np.exp(shifted))
    denom = float(ex.sum())
    attn = (ex / denom).astype(np.float32) if denom > 1e-12 else np.zeros(n_tok, dtype=np.float32)

    ada_params = dict(ADA_CFG)
    if ada_cfg:
        ada_params.update(ada_cfg)
    kept_terms, _, _ = extract_adasparse_kept(
        question=question,
        p_texts=[cand_text],
        cs_list=[cs_trim],
        attn_list=[attn],
        bm25=bm25,
        k_max=int(ada_params["k_max"]),
        alpha_mass=float(ada_params["alpha_mass"]),
        tau_rel=float(ada_params["tau_rel"]),
        w_right=int(ada_params["w_right"]),
        exclude_q=bool(ada_params["exclude_q"]),
        exclude_terms=excl_set,
    )

    glr_params = dict(GLR_BM25)
    if glr_cfg:
        glr_params.update(glr_cfg)
    _, a_idx, b_idx, score = decode_glr_viterbi_span_multi(
        attn_list=[attn],
        tau0=float(glr_params["tau0"]),
        beta_open=float(glr_params["beta_open"]),
        beta_len=float(glr_params["beta_len"]),
        max_span_len=int(glr_params["max_len"]),
        w_right_pre=int(glr_params["w_right_pre"]),
    )
    span_str = ""
    if score > -1e17:
        cand_span = extract_word_snapped_span(cand_text, cs_trim, a_idx, b_idx)
        span_toks = [
            w
            for w in bm25_tokenize(cand_span)
            if w not in STOPWORDS and w not in excl_set and w not in q_set
        ]
        if span_toks:
            span_str = cand_span
    if not span_str and kept_terms:
        span_str = " ".join(w for w, _ in kept_terms[:4])
    return kept_terms, span_str
