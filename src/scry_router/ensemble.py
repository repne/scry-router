"""Multi-permutation symmetric ensemble wrapper for Scry v2.1."""

from __future__ import annotations

import math
import random
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from scry_router.config import (
    SET_MAX_SIZE,
    SET_TOP_M,
    VALID_BRIDGE_ANCHOR_MODES,
    ResolvedCalibrationProfile,
    resolve_calibration_profile,
)
from scry_router.decoders import (
    ADA_CFG,
    GLR_BM25,
    decode_glr_spans_per_candidate,
    extract_adasparse_kept,
)
from scry_router.heads import select_dynamic_k
from scry_router.set_head import SubsetTables, decode_from_log_probs, resolve_utility_params


def _stable_sigmoid(x: float) -> float:
    if x >= 0.0:
        z = math.exp(-x)
        return float(1.0 / (1.0 + z))
    z = math.exp(x)
    return float(z / (1.0 + z))


def generate_deterministic_permutations(k: int, k_ens: int, seed: int = 42) -> List[List[int]]:
    """Return `k_ens` deterministic candidate permutations of `range(k)`.

    Pass 0 is identity, Pass 1 (when `k_ens >= 2` and `k >= 2`) is exact reverse,
    and remaining passes are distinct seeded permutations.
    """
    n = int(k)
    m = max(1, int(k_ens))
    ident = list(range(n))
    if n <= 1 or m == 1:
        return [ident for _ in range(m)]

    perms: List[List[int]] = [ident]
    seen = {tuple(ident)}
    if m >= 2:
        rev = list(reversed(ident))
        perms.append(rev)
        seen.add(tuple(rev))

    rng = random.Random(int(seed) * 1000003 + n * 97 + m * 13)
    max_unique = math.factorial(n) if n <= 10 else 10**9
    for _ in range(len(perms), m):
        cand = list(ident)
        for _attempt in range(32):
            rng.shuffle(cand)
            t = tuple(cand)
            if t not in seen or len(seen) >= max_unique:
                seen.add(t)
                break
        perms.append(list(cand))
    return perms


class ScryEnsemble:
    """Multi-permutation ensemble wrapper around any `ScryModel` or `ScryRouter`."""

    def __init__(
        self,
        model_or_router: Any,
        k_ens: int = 4,
        k_ens_by_depth: Optional[Dict[int, int]] = None,
        seed: int = 42,
        cand_bi_use_flex: Optional[bool] = None,
        batched_perms: bool = True,
    ) -> None:
        self.model = getattr(model_or_router, "model", model_or_router)
        self.model.eval()
        self.calibration_profile: str = str(
            getattr(model_or_router, "calibration_profile", "default")
        )
        raw_bias = getattr(model_or_router, "set_card_bias_override", None)
        self.set_card_bias_override: Optional[List[float]] = (
            [float(x) for x in raw_bias] if raw_bias is not None else None
        )
        self.decode_mode: Optional[str] = getattr(model_or_router, "decode_mode", None)
        self.utility_lambda: Optional[float] = getattr(model_or_router, "utility_lambda", None)
        self.utility_beta: Optional[float] = getattr(model_or_router, "utility_beta", None)
        self.k_ens = max(1, int(k_ens))
        self.k_ens_by_depth: Dict[int, int] = (
            {int(k): max(1, int(v)) for k, v in k_ens_by_depth.items()} if k_ens_by_depth else {}
        )
        self.seed = int(seed)
        self.cand_bi_use_flex = cand_bi_use_flex
        self.batched_perms = bool(batched_perms)
        sh = getattr(self.model, "set_head", None)
        self._tables = SubsetTables(
            m=int(getattr(sh, "m", SET_TOP_M)) if sh is not None else SET_TOP_M,
            max_size=int(getattr(sh, "max_size", SET_MAX_SIZE)) if sh is not None else SET_MAX_SIZE,
        )
        self.name = f"{getattr(self.model, 'name', 'scry')}_ens{self.k_ens}"

    @property
    def version(self) -> str:
        return str(getattr(self.model, "version", "v2.1"))

    @property
    def config(self) -> Any:
        return self.model.config

    @property
    def device(self) -> torch.device:
        return self.model.device

    @property
    def heads(self) -> Any:
        return self.model.heads

    @property
    def set_head(self) -> Any:
        return getattr(self.model, "set_head", None)

    @property
    def tau_sel(self) -> float:
        cal = self._resolve_cal()[2]
        return float(cal.tau_sel) if cal.tau_sel is not None else float(self.model.tau_sel)

    @property
    def tau_stop(self) -> float:
        cal = self._resolve_cal()[2]
        return float(cal.tau_stop) if cal.tau_stop is not None else float(self.model.tau_stop)

    @property
    def set_temperature(self) -> float:
        cal = self._resolve_cal()[2]
        return (
            float(cal.set_temperature)
            if cal.set_temperature is not None
            else float(getattr(self.model, "set_temperature", 1.0))
        )

    @property
    def set_card_bias(self) -> List[float]:
        cal = self._resolve_cal()[2]
        if cal.set_card_bias is not None:
            return list(cal.set_card_bias)
        return list(getattr(self.model, "set_card_bias", [0.0, 0.0, 0.0, 0.0]))

    @property
    def set_decode_utility(self) -> str:
        cal = self._resolve_cal()[2]
        eff_u, _, _ = resolve_utility_params(
            utility=cal.set_decode_utility if self.decode_mode is None else self.decode_mode,
            utility_lambda=self.utility_lambda,
            utility_beta=self.utility_beta,
        )
        return eff_u

    def resolve_k_ens(self, pool_size: int, override: Optional[int] = None) -> int:
        if override is not None:
            return max(1, int(override))
        if not self.k_ens_by_depth:
            return self.k_ens
        if int(pool_size) in self.k_ens_by_depth:
            return self.k_ens_by_depth[int(pool_size)]
        nearest_d = min(self.k_ens_by_depth.keys(), key=lambda d: abs(d - int(pool_size)))
        return self.k_ens_by_depth[nearest_d]

    def _resolve_cal(
        self,
        calibration_profile: Optional[str] = None,
        set_card_bias: Optional[Sequence[float]] = None,
    ) -> Tuple[str, Optional[Sequence[float]], ResolvedCalibrationProfile]:
        eff_cal_profile = (
            self.calibration_profile if calibration_profile is None else str(calibration_profile)
        )
        eff_card_bias = (
            self.set_card_bias_override
            if (set_card_bias is None and calibration_profile is None)
            else set_card_bias
        )
        if hasattr(self.model, "resolve_calibration_profile"):
            cal = self.model.resolve_calibration_profile(
                calibration_profile=eff_cal_profile,
                set_card_bias=eff_card_bias,
            )
        else:
            cal = resolve_calibration_profile(
                base_card_bias=list(getattr(self.model, "set_card_bias", [0.0, 0.0, 0.0, 0.0])),
                calibration_profile=eff_cal_profile,
                set_card_bias=eff_card_bias,
                default_min_dynamic_k=self.model.config.min_dynamic_k,
                default_max_dynamic_k=self.model.config.max_dynamic_k,
                max_size=int(self._tables.max_size),
            )
        return eff_cal_profile, eff_card_bias, cal

    @torch.inference_mode()
    def predict_pool(
        self,
        question: str,
        candidates: Sequence[Any],
        bm25: Optional[Any] = None,
        use_compiled: bool = False,
        ada_cfg: Optional[Dict[str, Any]] = None,
        glr_cfg: Optional[Dict[str, Any]] = None,
        k_ens: Optional[int] = None,
        cand_bi_use_flex: Optional[bool] = None,
        decode_spans: bool = True,
        bridge_anchor_mode: Optional[str] = None,
        calibration_profile: Optional[str] = None,
        set_card_bias: Optional[Sequence[float]] = None,
        decode_mode: Optional[str] = None,
        utility_lambda: Optional[float] = None,
        utility_beta: Optional[float] = None,
    ) -> Dict[str, Any]:
        del use_compiled
        self.model.eval()
        eff_cal_profile, eff_card_bias, cal = self._resolve_cal(
            calibration_profile=calibration_profile,
            set_card_bias=set_card_bias,
        )
        inherit_util = decode_mode is None and calibration_profile is None
        eff_decode_mode = self.decode_mode if inherit_util else decode_mode
        eff_lam_in = (
            self.utility_lambda
            if (utility_lambda is None and inherit_util)
            else utility_lambda
        )
        eff_beta_in = (
            self.utility_beta
            if (utility_beta is None and inherit_util)
            else utility_beta
        )
        eff_util_name, eff_lam, eff_beta = resolve_utility_params(
            utility=cal.set_decode_utility if eff_decode_mode is None else eff_decode_mode,
            utility_lambda=eff_lam_in,
            utility_beta=eff_beta_in,
        )
        eff_tau_stop = (
            float(cal.tau_stop) if cal.tau_stop is not None else float(self.model.tau_stop)
        )
        cands_list = list(candidates)
        k_count = len(cands_list)
        if k_count == 0:
            return {
                "scores": [],
                "probs": [],
                "selected_dynamic": [],
                "p_sufficient": 0.0,
                "suff_logit": -1e4,
                "stop_search": False,
                "effective_tau_stop": eff_tau_stop,
                "set_decode_utility": eff_util_name,
                "utility_lambda": float(eff_lam),
                "utility_beta": float(eff_beta),
                "bridge_terms": [],
                "spans": [],
                "k_ens": 0,
            }

        eff_k_ens = self.resolve_k_ens(k_count, override=k_ens)
        perms = generate_deterministic_permutations(k_count, eff_k_ens, seed=self.seed)
        eff_flex = self.cand_bi_use_flex if cand_bi_use_flex is None else cand_bi_use_flex

        use_batched = (
            self.batched_perms
            and eff_k_ens > 1
            and hasattr(self.model, "predict_pool_batch")
        )
        if use_batched:
            perm_questions = [question] * eff_k_ens
            perm_cands_list = [[cands_list[i] for i in perm] for perm in perms]
            per_pass_preds = self.model.predict_pool_batch(
                perm_questions,
                perm_cands_list,
                bm25=bm25,
                cand_bi_use_flex=eff_flex,
                batch_size=eff_k_ens,
                decode_spans=decode_spans,
                ada_cfg=ada_cfg,
                glr_cfg=glr_cfg,
                bridge_anchor_mode=bridge_anchor_mode,
                return_token_scores=decode_spans,
                calibration_profile=eff_cal_profile,
                set_card_bias=eff_card_bias,
                decode_mode=eff_util_name,
                utility_lambda=eff_lam,
                utility_beta=eff_beta,
            )
        else:
            per_pass_preds = []
            for perm in perms:
                perm_cands = [cands_list[i] for i in perm]
                per_pass_preds.append(
                    self.model.predict_pool(
                        question=question,
                        candidates=perm_cands,
                        bm25=bm25,
                        ada_cfg=ada_cfg,
                        glr_cfg=glr_cfg,
                        cand_bi_use_flex=eff_flex,
                        decode_spans=decode_spans,
                        bridge_anchor_mode=bridge_anchor_mode,
                        return_token_scores=decode_spans,
                        calibration_profile=eff_cal_profile,
                        set_card_bias=eff_card_bias,
                        decode_mode=eff_util_name,
                        utility_lambda=eff_lam,
                        utility_beta=eff_beta,
                    )
                )

        return self._aggregate_perm_preds(
            question=question,
            k_count=k_count,
            perms=perms,
            per_pass_preds=per_pass_preds,
            bm25=bm25,
            ada_cfg=ada_cfg,
            glr_cfg=glr_cfg,
            decode_spans=decode_spans,
            bridge_anchor_mode=bridge_anchor_mode,
            cal=cal,
            decode_mode=eff_util_name,
            utility_lambda=eff_lam,
            utility_beta=eff_beta,
        )

    def _aggregate_perm_preds(
        self,
        *,
        question: str,
        k_count: int,
        perms: Sequence[Sequence[int]],
        per_pass_preds: Sequence[Dict[str, Any]],
        bm25: Optional[Any] = None,
        ada_cfg: Optional[Dict[str, Any]] = None,
        glr_cfg: Optional[Dict[str, Any]] = None,
        decode_spans: bool = True,
        bridge_anchor_mode: Optional[str] = None,
        cal: Optional[ResolvedCalibrationProfile] = None,
        decode_mode: Optional[str] = None,
        utility_lambda: Optional[float] = None,
        utility_beta: Optional[float] = None,
    ) -> Dict[str, Any]:
        eff_anchor_mode = (
            str(getattr(getattr(self.model, "config", None), "bridge_anchor_mode", "dynamic"))
            if bridge_anchor_mode is None
            else str(bridge_anchor_mode)
        )
        if eff_anchor_mode not in VALID_BRIDGE_ANCHOR_MODES:
            raise ValueError(
                f"Invalid bridge_anchor_mode={eff_anchor_mode!r}; expected one of {VALID_BRIDGE_ANCHOR_MODES}"
            )
        eff_k_ens = len(perms)
        scores_sum = np.zeros(k_count, dtype=np.float64)
        probs_sum = np.zeros(k_count, dtype=np.float64)
        suff_logit_sum = 0.0
        term_weights: Dict[str, float] = {}
        term_surface: Dict[str, Tuple[float, str]] = {}
        spans_all: List[Dict[str, Any]] = []
        cand_logit_lists: Dict[int, List[List[float]]] = {}
        cand_meta: Dict[int, Tuple[str, List[Tuple[int, int]]]] = {}

        has_set = getattr(self.model, "set_head", None) is not None
        t_set = max(
            float(cal.set_temperature)
            if (cal is not None and cal.set_temperature is not None)
            else float(getattr(self.model, "set_temperature", 1.0)),
            1e-4,
        )
        orig_subset_prob_sum: Dict[Tuple[int, ...], float] = {}

        for p_idx, (perm, pred) in enumerate(zip(perms, per_pass_preds)):
            p_scores = pred["scores"]
            p_probs = pred["probs"]
            for slot_j, orig_i in enumerate(perm):
                scores_sum[orig_i] += float(p_scores[slot_j])
                probs_sum[orig_i] += float(p_probs[slot_j])
            suff_logit_sum += float(pred["suff_logit"])

            if decode_spans:
                cand_map = pred.get("per_cand_token_scores")
                if isinstance(cand_map, dict) and cand_map:
                    for slot_j, orig_i in enumerate(perm):
                        entry = cand_map.get(slot_j)
                        if entry is None:
                            entry = cand_map.get(str(slot_j))
                        if entry is None:
                            continue
                        orig_idx = int(orig_i)
                        logits_seq = entry.get("span_logits")
                        if logits_seq is not None:
                            cand_logit_lists.setdefault(orig_idx, []).append(
                                [float(x) for x in logits_seq]
                            )
                            if orig_idx not in cand_meta or p_idx == 0:
                                cand_meta[orig_idx] = (
                                    str(entry.get("text", "")),
                                    list(entry.get("char_spans") or []),
                                )

                for term, wt in pred.get("bridge_terms") or []:
                    key = str(term).strip().lower()
                    if not key:
                        continue
                    wf = float(wt)
                    term_weights[key] = term_weights.get(key, 0.0) + wf
                    prev = term_surface.get(key)
                    if prev is None or wf > prev[0]:
                        term_surface[key] = (wf, str(term))

                if p_idx == 0:
                    for sp in pred.get("spans") or []:
                        sp_c = dict(sp)
                        ci = int(sp_c["cand_idx"])
                        if 0 <= ci < len(perm):
                            sp_c["cand_idx"] = int(perm[ci])
                            spans_all.append(sp_c)

            if has_set and pred.get("subset_logits_162") is not None:
                top8_perm = [
                    int(x)
                    for x in (pred.get("top8_indices") or pred.get("set_top_m_cands") or [])
                ]
                lg = np.asarray(pred["subset_logits_162"], dtype=np.float64) / t_set
                n_top = len(top8_perm)
                valid_mask = np.array(
                    [all(r < n_top for r in s) for s in self._tables.subsets], dtype=bool
                )
                lg_m = np.where(valid_mask, lg, -1e9)
                ex = np.exp(lg_m - lg_m.max()) * valid_mask
                pr = ex / max(float(ex.sum()), 1e-12)
                for s_idx, sub_slots in enumerate(self._tables.subsets):
                    if not valid_mask[s_idx]:
                        continue
                    p_val = float(pr[s_idx])
                    if p_val <= 0.0:
                        continue
                    orig_sub = tuple(sorted(int(perm[top8_perm[r]]) for r in sub_slots))
                    orig_subset_prob_sum[orig_sub] = orig_subset_prob_sum.get(orig_sub, 0.0) + p_val

        inv_k = 1.0 / float(eff_k_ens)
        scores_avg = [float(x) for x in (scores_sum * inv_k).tolist()]
        probs_avg = [float(x) for x in (probs_sum * inv_k).tolist()]
        suff_logit_avg = float(suff_logit_sum * inv_k)

        temp_s = max(
            float(cal.suff_temperature)
            if (cal is not None and cal.suff_temperature is not None)
            else float(self.model.heads.suff_temperature.detach().cpu().item()),
            1e-3,
        )
        bias_s = (
            float(cal.suff_bias)
            if (cal is not None and cal.suff_bias is not None)
            else float(self.model.heads.suff_bias.detach().cpu().item())
        )
        p_suff = _stable_sigmoid((suff_logit_avg + bias_s) / temp_s)
        tau_sel = (
            float(cal.tau_sel)
            if (cal is not None and cal.tau_sel is not None)
            else float(self.model.tau_sel)
        )
        tau_stop = (
            float(cal.tau_stop)
            if (cal is not None and cal.tau_stop is not None)
            else float(self.model.tau_stop)
        )
        stop_search = bool(p_suff >= tau_stop)

        selected_dynamic = select_dynamic_k(
            scores=scores_avg,
            probs=probs_avg,
            tau_sel=tau_sel,
            min_k=(cal.min_dynamic_k if cal is not None else self.model.config.min_dynamic_k),
            max_k=(cal.max_dynamic_k if cal is not None else self.model.config.max_dynamic_k),
        )

        bridge_terms: List[Tuple[str, float]] = []
        avg_cand_token_scores: Dict[int, Dict[str, Any]] = {}
        if decode_spans:
            if cand_logit_lists:
                for orig_i in range(k_count):
                    seqs = cand_logit_lists.get(orig_i)
                    if not seqs:
                        continue
                    txt, cs = cand_meta.get(orig_i, ("", []))
                    min_len = min(len(s) for s in seqs)
                    if min_len > 0:
                        arr = np.mean([s[:min_len] for s in seqs], axis=0, dtype=np.float64)
                        avg_logits = [float(x) for x in arr.tolist()]
                    else:
                        avg_logits = []
                    avg_cand_token_scores[int(orig_i)] = {
                        "cand_idx": int(orig_i),
                        "text": txt,
                        "char_spans": list(cs[:min_len]),
                        "span_logits": avg_logits,
                    }

                top4_anchors = sorted(range(k_count), key=lambda i: (-scores_avg[i], i))[
                    : min(4, k_count)
                ]
                raw_anchors = top4_anchors if eff_anchor_mode == "top4" else list(selected_dynamic)
                anchor_cands = [int(c) for c in raw_anchors if int(c) in avg_cand_token_scores]
                if anchor_cands:
                    sel_texts = [avg_cand_token_scores[c]["text"] for c in anchor_cands]
                    sel_cs_list = [avg_cand_token_scores[c]["char_spans"] for c in anchor_cands]
                    sel_chunks = [
                        torch.tensor(avg_cand_token_scores[c]["span_logits"], dtype=torch.float32)
                        for c in anchor_cands
                    ]
                    chunk_lens = [int(ch.numel()) for ch in sel_chunks]
                    sel_attn_list: List[np.ndarray] = []
                    if sum(chunk_lens) > 0:
                        cat_logits = torch.cat([ch for ch in sel_chunks if ch.numel() > 0], dim=0)
                        cat_attn = F.softmax(cat_logits, dim=-1).numpy().astype(np.float32)
                        offset = 0
                        for ln in chunk_lens:
                            if ln > 0:
                                sel_attn_list.append(cat_attn[offset : offset + ln])
                                offset += ln
                            else:
                                sel_attn_list.append(np.zeros((0,), dtype=np.float32))
                    else:
                        sel_attn_list = [np.zeros((0,), dtype=np.float32) for _ in chunk_lens]

                    ada_params = dict(ADA_CFG)
                    if ada_cfg:
                        ada_params.update(ada_cfg)
                    bridge_terms, _, _ = extract_adasparse_kept(
                        question=question,
                        p_texts=sel_texts,
                        cs_list=sel_cs_list,
                        attn_list=sel_attn_list,
                        bm25=bm25,
                        k_max=int(ada_params["k_max"]),
                        alpha_mass=float(ada_params["alpha_mass"]),
                        tau_rel=float(ada_params["tau_rel"]),
                        w_right=int(ada_params["w_right"]),
                        exclude_q=bool(ada_params["exclude_q"]),
                    )

                    glr_params = dict(GLR_BM25)
                    if glr_cfg:
                        glr_params.update(glr_cfg)
                    raw_spans = decode_glr_spans_per_candidate(
                        p_texts=sel_texts,
                        cs_list=sel_cs_list,
                        attn_list=sel_attn_list,
                        cand_indices=list(range(len(anchor_cands))),
                        tau0=float(glr_params["tau0"]),
                        beta_open=float(glr_params["beta_open"]),
                        beta_len=float(glr_params["beta_len"]),
                        max_len=int(glr_params["max_len"]),
                        w_right_pre=int(glr_params["w_right_pre"]),
                    )
                    spans_all = []
                    for sp in raw_spans:
                        sp_mapped = dict(sp)
                        sp_mapped["cand_idx"] = int(anchor_cands[int(sp["cand_idx"])])
                        spans_all.append(sp_mapped)
            else:
                k_max_terms = int((ada_cfg or {}).get("k_max", 8))
                sorted_terms = sorted(term_weights.items(), key=lambda kv: (-kv[1], kv[0]))[
                    :k_max_terms
                ]
                bridge_terms = [(term_surface[k][1], float(v * inv_k)) for k, v in sorted_terms]

        base_util = cal.set_decode_utility if cal is not None else "bayes_f1"
        eff_utility, eff_lam, eff_beta = resolve_utility_params(
            utility=base_util if decode_mode is None else decode_mode,
            utility_lambda=utility_lambda,
            utility_beta=utility_beta,
        )
        out_dict: Dict[str, Any] = {
            "scores": scores_avg,
            "probs": probs_avg,
            "selected_dynamic": selected_dynamic,
            "p_sufficient": p_suff,
            "suff_logit": suff_logit_avg,
            "stop_search": stop_search,
            "effective_tau_stop": tau_stop,
            "set_decode_utility": eff_utility,
            "utility_lambda": float(eff_lam),
            "utility_beta": float(eff_beta),
            "bridge_terms": bridge_terms,
            "spans": spans_all,
            "k_ens": int(eff_k_ens),
        }
        if decode_spans and avg_cand_token_scores:
            out_dict["per_cand_token_scores"] = avg_cand_token_scores

        if has_set and orig_subset_prob_sum:
            m_slots = int(self._tables.m)
            order_avg = sorted(range(k_count), key=lambda j: (-scores_avg[j], j))
            top_m_orig = order_avg[: min(m_slots, k_count)]
            n_valid_slots = len(top_m_orig)

            n_sub = self._tables.n_subsets
            probs_162 = np.zeros(n_sub, dtype=np.float64)
            valid_162 = np.zeros(n_sub, dtype=bool)
            for s_idx, sub_slots in enumerate(self._tables.subsets):
                if all(r < n_valid_slots for r in sub_slots):
                    valid_162[s_idx] = True
                    orig_sub = tuple(sorted(top_m_orig[r] for r in sub_slots))
                    probs_162[s_idx] = orig_subset_prob_sum.get(orig_sub, 0.0) * inv_k

            total_p = float(probs_162.sum())
            if total_p > 1e-12:
                probs_162 = probs_162 / total_p
            else:
                probs_162 = np.where(valid_162, 1.0 / max(1, int(valid_162.sum())), 0.0)

            log_p_162 = np.where(valid_162, np.log(np.clip(probs_162, 1e-12, 1.0)), -1.0e4)
            subset_logits_162 = np.where(valid_162, log_p_162 * t_set, -1.0e4)

            pi_pad = top_m_orig + [0] * max(0, m_slots - n_valid_slots)
            slot_valid_t = torch.tensor([i < n_valid_slots for i in range(m_slots)], dtype=torch.bool)

            dec = decode_from_log_probs(
                log_probs=torch.tensor(log_p_162, dtype=torch.float32),
                subset_valid=torch.tensor(valid_162, dtype=torch.bool),
                pi=torch.tensor(pi_pad, dtype=torch.long),
                slot_valid=slot_valid_t,
                tables=self._tables,
                utility=eff_utility,
                utility_lambda=eff_lam,
                utility_beta=eff_beta,
            )
            out_dict.update(dec)
            out_dict["subset_logits_162"] = [float(x) for x in subset_logits_162.tolist()]

        return out_dict

    @torch.inference_mode()
    def predict_pool_batch(
        self,
        questions: Sequence[str],
        candidates_list: Sequence[Sequence[Any]],
        *,
        bm25: Optional[Any] = None,
        cand_bi_use_flex: Optional[bool] = None,
        batch_size: int = 16,
        decode_spans: bool = True,
        ada_cfg: Optional[Dict[str, Any]] = None,
        glr_cfg: Optional[Dict[str, Any]] = None,
        bridge_anchor_mode: Optional[str] = None,
        calibration_profile: Optional[str] = None,
        set_card_bias: Optional[Sequence[float]] = None,
        decode_mode: Optional[str] = None,
        utility_lambda: Optional[float] = None,
        utility_beta: Optional[float] = None,
    ) -> List[Dict[str, Any]]:
        """Cross-pool batched ensemble inference."""
        eff_cal_profile, eff_card_bias, cal = self._resolve_cal(
            calibration_profile=calibration_profile,
            set_card_bias=set_card_bias,
        )
        inherit_util = decode_mode is None and calibration_profile is None
        eff_decode_mode = self.decode_mode if inherit_util else decode_mode
        eff_lam_in = (
            self.utility_lambda
            if (utility_lambda is None and inherit_util)
            else utility_lambda
        )
        eff_beta_in = (
            self.utility_beta
            if (utility_beta is None and inherit_util)
            else utility_beta
        )
        eff_util_name, eff_lam, eff_beta = resolve_utility_params(
            utility=cal.set_decode_utility if eff_decode_mode is None else eff_decode_mode,
            utility_lambda=eff_lam_in,
            utility_beta=eff_beta_in,
        )
        eff_tau_stop = (
            float(cal.tau_stop) if cal.tau_stop is not None else float(self.model.tau_stop)
        )
        n = len(questions)
        if n == 0:
            return []
        if not (self.batched_perms and hasattr(self.model, "predict_pool_batch")):
            return [
                self.predict_pool(
                    q,
                    cands,
                    bm25=bm25,
                    cand_bi_use_flex=cand_bi_use_flex,
                    decode_spans=decode_spans,
                    ada_cfg=ada_cfg,
                    glr_cfg=glr_cfg,
                    bridge_anchor_mode=bridge_anchor_mode,
                    calibration_profile=eff_cal_profile,
                    set_card_bias=eff_card_bias,
                    decode_mode=eff_util_name,
                    utility_lambda=eff_lam,
                    utility_beta=eff_beta,
                )
                for q, cands in zip(questions, candidates_list)
            ]

        eff_flex = self.cand_bi_use_flex if cand_bi_use_flex is None else cand_bi_use_flex
        flat_q: List[str] = []
        flat_cands: List[List[Any]] = []
        pool_slices: List[Tuple[int, int, int, str, List[List[int]]]] = []

        for q, cands in zip(questions, candidates_list):
            c_list = list(cands)
            k_c = len(c_list)
            if k_c == 0:
                pool_slices.append((0, 0, 0, str(q), []))
                continue
            eff_k = self.resolve_k_ens(k_c)
            perms = generate_deterministic_permutations(k_c, eff_k, seed=self.seed)
            st = len(flat_q)
            for pm in perms:
                flat_q.append(str(q))
                flat_cands.append([c_list[i] for i in pm])
            pool_slices.append((st, len(flat_q), k_c, str(q), perms))

        flat_preds = (
            self.model.predict_pool_batch(
                flat_q,
                flat_cands,
                bm25=bm25,
                cand_bi_use_flex=eff_flex,
                batch_size=max(1, int(batch_size)),
                decode_spans=decode_spans,
                ada_cfg=ada_cfg,
                glr_cfg=glr_cfg,
                bridge_anchor_mode=bridge_anchor_mode,
                return_token_scores=decode_spans,
                calibration_profile=eff_cal_profile,
                set_card_bias=eff_card_bias,
                decode_mode=eff_util_name,
                utility_lambda=eff_lam,
                utility_beta=eff_beta,
            )
            if flat_q
            else []
        )
        out: List[Dict[str, Any]] = []
        for st, ed, k_c, q_str, perms in pool_slices:
            if k_c == 0:
                out.append(
                    {
                        "scores": [],
                        "probs": [],
                        "selected_dynamic": [],
                        "p_sufficient": 0.0,
                        "suff_logit": -1e4,
                        "stop_search": False,
                        "effective_tau_stop": eff_tau_stop,
                        "set_decode_utility": eff_util_name,
                        "utility_lambda": float(eff_lam),
                        "utility_beta": float(eff_beta),
                        "bridge_terms": [],
                        "spans": [],
                        "k_ens": 0,
                    }
                )
                continue
            out.append(
                self._aggregate_perm_preds(
                    question=q_str,
                    k_count=k_c,
                    perms=perms,
                    per_pass_preds=flat_preds[st:ed],
                    bm25=bm25,
                    ada_cfg=ada_cfg,
                    glr_cfg=glr_cfg,
                    decode_spans=decode_spans,
                    bridge_anchor_mode=bridge_anchor_mode,
                    cal=cal,
                    decode_mode=eff_util_name,
                    utility_lambda=eff_lam,
                    utility_beta=eff_beta,
                )
            )
        return out
