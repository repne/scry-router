"""Scry v2 link-driven Top-8 (162-subset) set reranker (Head 1B)."""

from __future__ import annotations

import itertools
import math
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn

from scry_router.config import (
    DEFAULT_UTILITY_BETA,
    DEFAULT_UTILITY_LAMBDA,
    SET_MAX_SIZE,
    SET_TOP_M,
    VALID_SET_DECODE_UTILITIES,
)

_NEG = -1.0e4


def enumerate_subsets(m: int = SET_TOP_M, max_size: int = SET_MAX_SIZE) -> List[Tuple[int, ...]]:
    """All non-empty subsets of `range(m)` with size `1..max_size`, ordered by `(size, lexicographic)`."""
    out: List[Tuple[int, ...]] = []
    for c in range(1, int(max_size) + 1):
        out.extend(itertools.combinations(range(int(m)), c))
    return out


def _validate_lambda_beta(utility_lambda: float, utility_beta: float) -> Tuple[float, float]:
    lam = float(utility_lambda)
    beta = float(utility_beta)
    if not math.isfinite(lam) or not (0.0 <= lam <= 1.0):
        raise ValueError(f"utility_lambda must be finite in [0, 1], got {utility_lambda!r}")
    if not math.isfinite(beta) or beta <= 0.0:
        raise ValueError(f"utility_beta must be finite and > 0, got {utility_beta!r}")
    return lam, beta


def compute_u_lambda_beta(
    pred_set: Sequence[int] | set[int],
    true_set: Sequence[int] | set[int],
    utility_lambda: float = DEFAULT_UTILITY_LAMBDA,
    utility_beta: float = DEFAULT_UTILITY_BETA,
) -> float:
    """Compute scalar composite utility `U_{lambda, beta}(S, S') = lambda * I[S == S'] + (1 - lambda) * F_beta(S, S')`.

    Edge cases:
      - `U_{lambda, beta}(empty, empty) = 1.0`
      - `U_{lambda, beta}(S, S') = 0.0` when exactly one of `(S, S')` is empty.
    """
    lam, beta = _validate_lambda_beta(utility_lambda, utility_beta)
    s_set = set(pred_set)
    sp_set = set(true_set)
    if not s_set and not sp_set:
        return 1.0
    if not s_set or not sp_set:
        return 0.0
    exact = 1.0 if s_set == sp_set else 0.0
    inter = float(len(s_set & sp_set))
    b2 = beta * beta
    f_beta = (1.0 + b2) * inter / (b2 * float(len(sp_set)) + float(len(s_set)))
    return float(lam * exact + (1.0 - lam) * f_beta)


def _f_beta_matrix(memb: torch.Tensor, beta: float) -> torch.Tensor:
    inter = memb @ memb.t()
    card = memb.sum(dim=1)
    b2 = float(beta) ** 2
    denom = b2 * card.view(1, -1) + card.view(-1, 1)
    f_mat = (1.0 + b2) * inter / denom.clamp(min=1e-9)
    both_empty = (card.view(-1, 1) == 0) & (card.view(1, -1) == 0)
    one_empty = (card.view(-1, 1) == 0) ^ (card.view(1, -1) == 0)
    if bool(both_empty.any()) or bool(one_empty.any()):
        f_mat = torch.where(both_empty, torch.ones_like(f_mat), f_mat)
        f_mat = torch.where(one_empty, torch.zeros_like(f_mat), f_mat)
    return f_mat


def _u_lambda_beta_matrix(memb: torch.Tensor, utility_lambda: float, utility_beta: float) -> torch.Tensor:
    lam, beta = _validate_lambda_beta(utility_lambda, utility_beta)
    n_sub = int(memb.shape[0])
    f_mat = _f_beta_matrix(memb, beta)
    if lam == 0.0:
        return f_mat
    eye = torch.eye(n_sub, dtype=f_mat.dtype, device=f_mat.device)
    if lam == 1.0:
        return eye
    return lam * eye + (1.0 - lam) * f_mat


class SubsetTables(nn.Module):
    """Static subset enumeration tables registered as non-persistent buffers."""

    def __init__(self, m: int = SET_TOP_M, max_size: int = SET_MAX_SIZE) -> None:
        super().__init__()
        self.m = int(m)
        self.max_size = int(max_size)
        subsets = enumerate_subsets(self.m, self.max_size)
        self.subsets: List[Tuple[int, ...]] = subsets
        n_sub = len(subsets)
        pairs = list(itertools.combinations(range(self.m), 2))
        self.pairs: List[Tuple[int, int]] = pairs

        memb = torch.zeros((n_sub, self.m), dtype=torch.float32)
        for s_idx, s in enumerate(subsets):
            for i in s:
                memb[s_idx, i] = 1.0
        pair_memb = torch.zeros((n_sub, len(pairs)), dtype=torch.float32)
        for s_idx, s in enumerate(subsets):
            ss = set(s)
            for p_idx, (i, j) in enumerate(pairs):
                if i in ss and j in ss:
                    pair_memb[s_idx, p_idx] = 1.0
        card = memb.sum(dim=1).long()

        self.register_buffer("memb", memb, persistent=False)
        self.register_buffer("pair_memb", pair_memb, persistent=False)
        self.register_buffer("card", card, persistent=False)
        self.register_buffer(
            "pair_i", torch.tensor([p[0] for p in pairs], dtype=torch.long), persistent=False
        )
        self.register_buffer(
            "pair_j", torch.tensor([p[1] for p in pairs], dtype=torch.long), persistent=False
        )
        f1_mat = _f_beta_matrix(memb, 1.0)
        u14_mat = 0.25 * torch.eye(n_sub, dtype=torch.float32) + 0.75 * f1_mat
        self.register_buffer("f1_matrix", f1_mat, persistent=False)
        self.register_buffer("f2_matrix", _f_beta_matrix(memb, 2.0), persistent=False)
        self.register_buffer("u14_matrix", u14_mat, persistent=False)
        # Device-aware cache keyed by `(round(lambda, 6), round(beta, 6), device)`.
        self._utility_cache: Dict[Tuple[float, float, torch.device], torch.Tensor] = {}

    @property
    def n_subsets(self) -> int:
        return len(self.subsets)

    def get_utility_matrix(
        self,
        utility_lambda: float = DEFAULT_UTILITY_LAMBDA,
        utility_beta: float = DEFAULT_UTILITY_BETA,
    ) -> torch.Tensor:
        """Return cached `[N_sub, N_sub]` `U_{lambda, beta}` matrix on `self.memb.device` (`0.00 ms` cached)."""
        lam, beta = _validate_lambda_beta(utility_lambda, utility_beta)
        key_lam = round(lam, 6)
        key_beta = round(beta, 6)
        if key_lam == 0.25 and key_beta == 1.0:
            return self.u14_matrix
        if key_lam == 0.0 and key_beta == 1.0:
            return self.f1_matrix
        if key_lam == 0.0 and key_beta == 2.0:
            return self.f2_matrix
        dev = self.memb.device
        cache_key = (key_lam, key_beta, dev)
        cached = self._utility_cache.get(cache_key)
        if cached is not None:
            return cached
        mat = _u_lambda_beta_matrix(self.memb, key_lam, key_beta)
        if len(self._utility_cache) >= 64:
            del self._utility_cache[next(iter(self._utility_cache))]
        self._utility_cache[cache_key] = mat
        return mat


@dataclass
class SetHeadOutputs:
    """Outputs of Head 1B (`LinkSetHead`)."""

    pi: torch.Tensor
    slot_valid: torch.Tensor
    subset_logits: torch.Tensor
    subset_valid: torch.Tensor
    log_probs: torch.Tensor
    link_features: torch.Tensor
    sorted_top_scores: torch.Tensor


def _masked_softmax(scores: torch.Tensor, mask: torch.Tensor, dim: int = -1) -> torch.Tensor:
    neg = torch.full_like(scores, _NEG)
    s = torch.where(mask, scores, neg)
    p = torch.softmax(s, dim=dim) * mask.to(scores.dtype)
    denom = p.sum(dim=dim, keepdim=True).clamp(min=1e-12)
    return p / denom


class LinkSetHead(nn.Module):
    """Scry v2 Head 1B: link-driven Top-8 (`162`-subset) permutation-equivariant set reranker."""

    def __init__(
        self,
        hidden_size: int,
        num_link_layers: int = 2,
        num_q_heads: int = 8,
        m: int = SET_TOP_M,
        max_size: int = SET_MAX_SIZE,
        link_tokens: int = 8,
        d_set: int = 256,
        n_set_heads: int = 4,
        n_set_layers: int = 2,
        card_emb_dim: int = 32,
    ) -> None:
        super().__init__()
        self.hidden_size = int(hidden_size)
        self.m = int(m)
        self.max_size = int(max_size)
        self.link_tokens = int(link_tokens)
        self.d_set = int(d_set)
        self.num_link_layers = int(num_link_layers)
        self.num_q_heads = int(num_q_heads)
        self.link_feat_dim = 2 * self.num_link_layers * self.num_q_heads

        self.tables = SubsetTables(self.m, self.max_size)

        self.u_proj = nn.Linear(self.hidden_size, self.d_set)
        self.q_proj = nn.Linear(self.hidden_size, self.d_set)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=self.d_set,
            nhead=int(n_set_heads),
            dim_feedforward=4 * self.d_set,
            dropout=0.0,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.set_encoder = nn.TransformerEncoder(
            enc_layer, num_layers=int(n_set_layers), enable_nested_tensor=False
        )
        self.set_norm = nn.LayerNorm(self.d_set)

        self.alpha_un = nn.Parameter(torch.tensor(1.0))
        self.psi_un = nn.Sequential(
            nn.Linear(3 * self.d_set, self.d_set), nn.GELU(), nn.Linear(self.d_set, 1)
        )
        self.link_norm = nn.LayerNorm(self.link_feat_dim)
        self.phi = nn.Sequential(
            nn.Linear(3 * self.d_set + 2 * self.link_feat_dim, self.d_set),
            nn.GELU(),
            nn.Linear(self.d_set, 1),
        )
        self.card_emb = nn.Embedding(self.max_size + 1, int(card_emb_dim))
        self.psi_set = nn.Sequential(
            nn.Linear(3 * self.d_set + int(card_emb_dim), self.d_set),
            nn.GELU(),
            nn.Linear(self.d_set, 1),
        )

        self.register_buffer("set_temperature", torch.tensor(1.0, dtype=torch.float32))
        self.register_buffer("set_card_bias", torch.zeros(self.max_size, dtype=torch.float32))

    def select_top_candidates(
        self, cand_scores: torch.Tensor, cand_valid_mask: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        bsz, k_count = cand_scores.shape
        masked = cand_scores.float().masked_fill(~cand_valid_mask, float("-inf"))
        m_eff = min(self.m, k_count)
        top_vals, top_idx = torch.topk(masked, k=m_eff, dim=-1, sorted=True)
        if m_eff < self.m:
            pad = self.m - m_eff
            top_idx = torch.cat([top_idx, top_idx.new_zeros((bsz, pad))], dim=-1)
            top_vals = torch.cat([top_vals, top_vals.new_full((bsz, pad), float("-inf"))], dim=-1)
        slot_valid = torch.isfinite(top_vals)
        sorted_scores = torch.where(slot_valid, top_vals, torch.zeros_like(top_vals))
        return top_idx, slot_valid, sorted_scores

    def pool_candidate_vectors(
        self,
        h_last: torch.Tensor,
        s_t: torch.Tensor,
        token_to_cand: torch.Tensor,
        pi: torch.Tensor,
        slot_valid: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        tok_in_slot = (token_to_cand.unsqueeze(1) == pi.unsqueeze(-1)) & slot_valid.unsqueeze(-1)
        w = _masked_softmax(s_t.float().unsqueeze(1).expand_as(tok_in_slot), tok_in_slot, dim=-1)
        u = torch.bmm(w, h_last.float())
        return u, tok_in_slot

    def compute_link_features(
        self,
        qk_layers: Sequence[Tuple[torch.Tensor, torch.Tensor]],
        s_t: torch.Tensor,
        tok_in_slot: torch.Tensor,
        num_key_value_groups: int,
        scaling: float,
    ) -> torch.Tensor:
        """Directed `G[b, i, j]` = `(max, mean)` over `top-n(i) x top-n(j)` scaled logits per `(layer, head)`."""
        bsz, m, seq_len = tok_in_slot.shape
        n_tok = self.link_tokens
        s_masked = (
            s_t.float()
            .unsqueeze(1)
            .expand(bsz, m, seq_len)
            .masked_fill(~tok_in_slot, float("-inf"))
        )
        k_eff = min(n_tok, seq_len)
        top_v, top_pos = torch.topk(s_masked, k=k_eff, dim=-1)
        tok_valid = torch.isfinite(top_v)
        if k_eff < n_tok:
            pad = n_tok - k_eff
            top_pos = torch.cat([top_pos, top_pos.new_zeros((bsz, m, pad))], dim=-1)
            tok_valid = torch.cat([tok_valid, tok_valid.new_zeros((bsz, m, pad))], dim=-1)
        flat_pos = top_pos.reshape(bsz, m * n_tok)
        flat_valid = tok_valid.reshape(bsz, m * n_tok)
        pair_valid = flat_valid.unsqueeze(-1) & flat_valid.unsqueeze(-2)

        feats: List[torch.Tensor] = []
        for q_states, k_states in qk_layers:
            h_q = int(q_states.shape[1])
            d_h = int(q_states.shape[-1])
            idx_q = flat_pos.view(bsz, 1, m * n_tok, 1).expand(bsz, h_q, m * n_tok, d_h)
            q_sel = torch.gather(q_states.float(), 2, idx_q)
            h_kv = int(k_states.shape[1])
            idx_k = flat_pos.view(bsz, 1, m * n_tok, 1).expand(bsz, h_kv, m * n_tok, d_h)
            k_sel = torch.gather(k_states.float(), 2, idx_k)
            if num_key_value_groups > 1:
                k_sel = k_sel.repeat_interleave(int(num_key_value_groups), dim=1)
            logits = torch.matmul(q_sel, k_sel.transpose(-1, -2)) * float(scaling)
            pv = pair_valid.unsqueeze(1)
            lg = logits.view(bsz, h_q, m, n_tok, m, n_tok)
            pv6 = pv.view(bsz, 1, m, n_tok, m, n_tok)
            lg_max = lg.masked_fill(~pv6, float("-inf")).amax(dim=(3, 5))
            cnt = pv6.to(lg.dtype).sum(dim=(3, 5))
            lg_mean = (lg * pv6.to(lg.dtype)).sum(dim=(3, 5)) / cnt.clamp(min=1.0)
            any_valid = cnt > 0
            lg_max = torch.where(any_valid, lg_max, torch.zeros_like(lg_max))
            lg_mean = torch.where(any_valid, lg_mean, torch.zeros_like(lg_mean))
            feats.append(lg_max.permute(0, 2, 3, 1))
            feats.append(lg_mean.permute(0, 2, 3, 1))
        return torch.cat(feats, dim=-1)

    def forward(
        self,
        h_last: torch.Tensor,
        h_suff: torch.Tensor,
        s_t: torch.Tensor,
        cand_scores: torch.Tensor,
        cand_valid_mask: torch.Tensor,
        token_to_cand: torch.Tensor,
        qk_layers: Sequence[Tuple[torch.Tensor, torch.Tensor]],
        num_key_value_groups: int,
        scaling: float,
        card_bias_override: Optional[Sequence[float]] = None,
        temperature_override: Optional[float] = None,
    ) -> SetHeadOutputs:
        pi, slot_valid, sorted_scores = self.select_top_candidates(cand_scores, cand_valid_mask)
        u, tok_in_slot = self.pool_candidate_vectors(h_last, s_t, token_to_cand, pi, slot_valid)
        g = self.compute_link_features(
            qk_layers,
            s_t,
            tok_in_slot,
            num_key_value_groups=num_key_value_groups,
            scaling=scaling,
        )
        pair_slot_valid = slot_valid.unsqueeze(-1) & slot_valid.unsqueeze(-2)
        g = torch.where(pair_slot_valid.unsqueeze(-1), g, torch.zeros_like(g))

        tokens = torch.cat([self.q_proj(h_suff.float()).unsqueeze(1), self.u_proj(u)], dim=1)
        pad_mask = torch.cat([slot_valid.new_zeros((slot_valid.shape[0], 1)), ~slot_valid], dim=1)
        enc = self.set_norm(self.set_encoder(tokens, src_key_padding_mask=pad_mask))
        q_t = enc[:, 0, :]
        u_t = enc[:, 1:, :]

        bsz, m, d = u_t.shape
        q_exp = q_t.unsqueeze(1).expand(bsz, m, d)
        unary = self.alpha_un * sorted_scores + self.psi_un(
            torch.cat([u_t, q_exp, u_t * q_exp], dim=-1)
        ).squeeze(-1)
        unary = torch.where(slot_valid, unary, torch.zeros_like(unary))

        g_n = self.link_norm(g)
        g_t = g_n.transpose(1, 2)
        ui = u_t.unsqueeze(2).expand(bsz, m, m, d)
        uj = u_t.unsqueeze(1).expand(bsz, m, m, d)
        phi_dir = self.phi(torch.cat([ui, uj, ui * uj, g_n, g_t], dim=-1)).squeeze(-1)
        pair_sym = 0.5 * (phi_dir + phi_dir.transpose(1, 2))
        tb = self.tables
        pair_vals = pair_sym[:, tb.pair_i, tb.pair_j]

        memb = tb.memb.to(u_t.dtype)
        n_sub = memb.shape[0]
        sum_u = torch.einsum("sm,bmd->bsd", memb, u_t)
        member_mask = memb.bool().view(1, n_sub, m, 1)
        u_rep = u_t.unsqueeze(1).expand(bsz, n_sub, m, d)
        max_u = u_rep.masked_fill(~member_mask, float("-inf")).amax(dim=2)
        max_u = torch.where(torch.isfinite(max_u), max_u, torch.zeros_like(max_u))
        card_e = self.card_emb(tb.card).unsqueeze(0).expand(bsz, n_sub, -1)
        q_sub = q_t.unsqueeze(1).expand(bsz, n_sub, d)
        set_pot = self.psi_set(torch.cat([q_sub, card_e, sum_u, max_u], dim=-1)).squeeze(-1)

        raw_logits = (
            unary @ memb.t() + pair_vals @ tb.pair_memb.to(pair_vals.dtype).t() + set_pot
        )
        subset_valid = (
            memb.view(1, n_sub, m) <= slot_valid.view(bsz, 1, m).to(memb.dtype)
        ).all(dim=-1)
        neg_fill = torch.full_like(raw_logits.float(), _NEG)
        if card_bias_override is not None:
            card_bias_vec = torch.as_tensor(
                list(card_bias_override), dtype=raw_logits.dtype, device=raw_logits.device
            )
            if card_bias_vec.numel() != self.max_size:
                raise ValueError(
                    f"card_bias_override must have length {self.max_size}, "
                    f"got {card_bias_vec.numel()}"
                )
        else:
            card_bias_vec = self.set_card_bias.to(
                dtype=raw_logits.dtype, device=raw_logits.device
            )
        card_bias_per_sub = card_bias_vec[
            (tb.card - 1).clamp(min=0, max=self.max_size - 1)
        ]
        subset_logits = torch.where(
            subset_valid, raw_logits.float() + card_bias_per_sub.unsqueeze(0), neg_fill
        )
        if temperature_override is not None:
            temp: Any = max(float(temperature_override), 1e-3)
        else:
            temp = self.set_temperature.clamp(min=1e-3)
        log_probs = torch.log_softmax(subset_logits / temp, dim=-1)

        return SetHeadOutputs(
            pi=pi,
            slot_valid=slot_valid,
            subset_logits=subset_logits,
            subset_valid=subset_valid,
            log_probs=log_probs,
            link_features=g,
            sorted_top_scores=sorted_scores,
        )

    @torch.no_grad()
    def decode(
        self,
        out: SetHeadOutputs,
        row: int = 0,
        utility: str = "bayes_f1",
        utility_lambda: Optional[float] = None,
        utility_beta: Optional[float] = None,
    ) -> Dict[str, Any]:
        return decode_from_log_probs(
            log_probs=out.log_probs[row],
            subset_valid=out.subset_valid[row],
            pi=out.pi[row],
            slot_valid=out.slot_valid[row],
            tables=self.tables,
            utility=utility,
            utility_lambda=utility_lambda,
            utility_beta=utility_beta,
        )


def load_set_head_state(
    set_head: LinkSetHead,
    state_dict: dict[str, torch.Tensor],
    source_desc: str = "",
) -> None:
    """Load `scry_set_head.pt`, cleanly ignoring legacy ablation `count_mlp.*` keys if present."""
    sd = dict(state_dict)
    sd.setdefault("set_card_bias", torch.zeros(set_head.max_size, dtype=torch.float32))
    missing, unexpected = set_head.load_state_dict(sd, strict=False)
    real_unexpected = [k for k in unexpected if not k.startswith("count_mlp.")]
    if missing or real_unexpected:
        raise RuntimeError(
            f"scry_set_head.pt mismatch loading {source_desc}: missing={missing}, unexpected={real_unexpected}"
        )


def resolve_utility_params(
    utility: str = "bayes_f1",
    utility_lambda: Optional[float] = None,
    utility_beta: Optional[float] = None,
) -> Tuple[str, float, float]:
    """Normalize `(utility, utility_lambda, utility_beta)` into canonical `(name, lam, beta)`."""
    eff_utility = str(utility)
    if eff_utility not in VALID_SET_DECODE_UTILITIES:
        raise ValueError(
            f"Unknown set_decode_utility={eff_utility!r}; expected one of {VALID_SET_DECODE_UTILITIES}"
        )
    if eff_utility == "u14":
        eff_utility = "u_1_4"

    if utility_lambda is None and utility_beta is None:
        if eff_utility == "bayes_f1":
            return "bayes_f1", 0.0, 1.0
        if eff_utility == "u_1_4":
            return "u_1_4", 0.25, 1.0
        return "u_lambda_beta", DEFAULT_UTILITY_LAMBDA, DEFAULT_UTILITY_BETA

    default_lam = 0.0 if eff_utility == "bayes_f1" else DEFAULT_UTILITY_LAMBDA
    default_beta = (
        1.0 if eff_utility in ("bayes_f1", "u_1_4") else DEFAULT_UTILITY_BETA
    )
    lam, beta = _validate_lambda_beta(
        default_lam if utility_lambda is None else utility_lambda,
        default_beta if utility_beta is None else utility_beta,
    )
    key_lam, key_beta = round(lam, 6), round(beta, 6)
    if key_lam == 0.0 and key_beta == 1.0:
        canon_name = "bayes_f1"
    elif key_lam == 0.25 and key_beta == 1.0:
        canon_name = "u_1_4"
    else:
        canon_name = "u_lambda_beta"
    return canon_name, lam, beta


@torch.no_grad()
def decode_from_log_probs(
    log_probs: torch.Tensor,
    subset_valid: torch.Tensor,
    pi: torch.Tensor,
    slot_valid: torch.Tensor,
    tables: SubsetTables,
    top_n_subsets: int = 5,
    utility: str = "bayes_f1",
    utility_lambda: Optional[float] = None,
    utility_beta: Optional[float] = None,
) -> Dict[str, Any]:
    """Shared Bayes decoder over the `162` subsets supporting `"bayes_f1"`, `"u_1_4"` (`"u14"`), and `U_{lambda, beta}`."""
    eff_utility, eff_lam, eff_beta = resolve_utility_params(
        utility=utility,
        utility_lambda=utility_lambda,
        utility_beta=utility_beta,
    )
    t_dev = tables.card.device
    log_probs = log_probs.to(device=t_dev)
    subset_valid = subset_valid.to(device=t_dev)
    pi = pi.to(device=t_dev)
    slot_valid = slot_valid.to(device=t_dev)
    if not bool(subset_valid.any()):
        return {
            "top8_indices": [],
            "set_selected_by_k": {},
            "set_selected_f1": [],
            "set_selected_f2": [],
            "set_selected_map": [],
            "set_top_subsets": [],
            "set_decode_utility": eff_utility,
            "utility_lambda": float(eff_lam),
            "utility_beta": float(eff_beta),
        }
    lp = log_probs.float().masked_fill(~subset_valid, float("-inf"))
    probs = torch.softmax(lp, dim=-1)
    pi_list = [int(x) for x in pi.tolist()]

    def _to_cands(s_idx: int) -> List[int]:
        return [pi_list[i] for i in tables.subsets[int(s_idx)]]

    by_k: Dict[int, List[int]] = {}
    for k in range(1, tables.max_size + 1):
        mask_k = subset_valid & (tables.card == k)
        if bool(mask_k.any()):
            s_best = int(torch.argmax(lp.masked_fill(~mask_k, float("-inf"))).item())
            by_k[k] = _to_cands(s_best)

    util_mat = tables.get_utility_matrix(eff_lam, eff_beta)
    exp_f1 = (probs @ util_mat.t()).masked_fill(~subset_valid, float("-inf"))
    exp_f2 = (probs @ tables.f2_matrix.t()).masked_fill(~subset_valid, float("-inf"))
    s_f1 = int(torch.argmax(exp_f1).item())
    s_f2 = int(torch.argmax(exp_f2).item())
    s_map = int(torch.argmax(lp).item())

    n_valid_slots = int(slot_valid.sum().item())
    top_vals, top_idx = torch.topk(probs, k=min(int(top_n_subsets), int(probs.numel())))
    top_subsets = [
        {"cands": _to_cands(int(si)), "prob": float(pv)}
        for pv, si in zip(top_vals.tolist(), top_idx.tolist())
        if bool(subset_valid[int(si)].item())
    ]
    return {
        "top8_indices": pi_list[:n_valid_slots],
        "set_selected_by_k": by_k,
        "set_selected_f1": _to_cands(s_f1),
        "set_selected_f2": _to_cands(s_f2),
        "set_selected_map": _to_cands(s_map),
        "set_top_subsets": top_subsets,
        "set_decode_utility": eff_utility,
        "utility_lambda": float(eff_lam),
        "utility_beta": float(eff_beta),
    }
