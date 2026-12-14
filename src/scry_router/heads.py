"""Scry v2/v2.1 inference heads: Multi-Hop Ranker (Head 1A), Sufficiency Gate (Head 2), Bridge Pointer (Head 3)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple

import torch
import torch.nn as nn


@dataclass
class ScryHeadOutputs:
    """Outputs of the three primary Scry heads for a batch."""

    s_t: torch.Tensor  # [B, L] per-token attention score
    cand_scores: torch.Tensor  # [B, K] top-m pooled candidate scores
    member_logits: torch.Tensor  # [B, K] dynamic-k membership logits
    member_probs: torch.Tensor  # [B, K] dynamic-k membership probabilities
    suff_logits: torch.Tensor  # [B] raw sufficiency logits
    suff_probs: torch.Tensor  # [B] calibrated sufficiency probabilities
    span_logits: torch.Tensor  # [B, L] Head-3 bridge-entity token logits
    per_head_entropy: torch.Tensor  # [B, M] normalized Shannon entropy over I_C
    per_head_top2_mass: torch.Tensor  # [B, M] sum of top-2 candidate attention masses
    sorted_top6_scores: torch.Tensor  # [B, 6] sorted top-6 candidate scores


def pool_candidates_top_m(
    s_t: torch.Tensor,
    cand_spans: Sequence[Sequence[Tuple[int, int]]],
    top_m: int = 8,
    tau: float = 1.0,
) -> torch.Tensor:
    """Length-invariant top-`m` logsumexp pooling `S_attn(C_k) = logsumexp_{t in top-m(C_k)}(s_t / tau)`."""
    bsz = s_t.shape[0]
    max_k = max((len(spans) for spans in cand_spans), default=0)
    if max_k == 0:
        return s_t.new_zeros((bsz, 0))

    inv_tau = 1.0 / max(float(tau), 1e-4)
    seq_len = int(s_t.shape[1])
    starts = torch.zeros((bsz, max_k), dtype=torch.long)
    ends = torch.zeros((bsz, max_k), dtype=torch.long)
    for b, spans_b in enumerate(cand_spans):
        for k_idx, (s, e) in enumerate(spans_b):
            starts[b, k_idx] = int(s)
            ends[b, k_idx] = int(e)

    lens = (ends - starts).clamp(min=0)
    max_cand_len = int(lens.max().item())
    if max_cand_len == 0 or seq_len == 0:
        return s_t.new_full((bsz, max_k), -1e4)

    dev = s_t.device
    starts_d = starts.to(dev)
    lens_d = lens.to(dev)
    offsets = torch.arange(max_cand_len, device=dev, dtype=torch.long).view(1, 1, max_cand_len)
    valid = offsets < lens_d.unsqueeze(-1)
    gather_idx = (starts_d.unsqueeze(-1) + offsets).clamp(max=seq_len - 1)
    batch_idx = torch.arange(bsz, device=dev, dtype=torch.long).view(bsz, 1, 1)
    seg = s_t[batch_idx, gather_idx]  # [B, max_k, max_cand_len]

    has_tok = lens_d > 0
    seg_masked = seg.masked_fill(~valid, float("-inf"))
    # Keep empty spans finite before logsumexp; masked back to -1e4 below.
    seg_safe = torch.where(has_tok.unsqueeze(-1), seg_masked, torch.zeros_like(seg_masked))
    m_eff = min(int(top_m), max_cand_len)
    top_vals = torch.topk(seg_safe, k=m_eff, dim=-1).values
    lse = torch.logsumexp(top_vals * inv_tau, dim=-1)
    return torch.where(has_tok, lse, s_t.new_tensor(-1e4))


def compute_head_distribution_stats(
    r: torch.Tensor,
    cand_token_mask: torch.Tensor,
    cand_spans: Sequence[Sequence[Tuple[int, int]]],
    cand_scores: torch.Tensor,
    cand_valid_mask: torch.Tensor,
    top_k_scores: int = 6,
    token_to_cand: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute Head-2 attention distribution features: entropy, top-2 candidate mass, sorted top-6 scores."""
    bsz, n_heads, seq_len = r.shape

    n_cand_tok = cand_token_mask.sum(dim=-1, keepdim=True).clamp(min=2).float()
    log_denom = torch.log(n_cand_tok)
    r_safe = r.clamp(min=1e-8)
    ent_terms = torch.where(
        cand_token_mask.unsqueeze(1),
        -r * torch.log(r_safe),
        torch.zeros_like(r),
    )
    per_head_entropy = ent_terms.sum(dim=-1) / log_denom

    max_k = int(cand_scores.shape[1])
    if max_k == 0:
        per_head_top2_mass = r.new_zeros((bsz, n_heads))
    elif token_to_cand is not None:
        is_c = token_to_cand >= 0
        idx_safe = token_to_cand.clamp(min=0, max=max_k - 1)
        r_valid = r * is_c.unsqueeze(1).to(r.dtype)
        cand_masses = r.new_zeros((bsz, n_heads, max_k))
        cand_masses.scatter_add_(
            2, idx_safe.unsqueeze(1).expand(bsz, n_heads, seq_len), r_valid
        )
        k_top = min(2, max_k)
        per_head_top2_mass = torch.topk(cand_masses, k=k_top, dim=-1).values.sum(dim=-1)
    else:
        top2_rows: List[torch.Tensor] = []
        for b in range(bsz):
            spans_b = cand_spans[b]
            if not spans_b:
                top2_rows.append(r.new_zeros((n_heads,)))
                continue
            mass_list: List[torch.Tensor] = []
            for s, e in spans_b:
                if e > s:
                    mass_list.append(r[b, :, s:e].sum(dim=-1))
                else:
                    mass_list.append(r.new_zeros((n_heads,)))
            cand_masses = torch.stack(mass_list, dim=-1)
            k_top = min(2, cand_masses.shape[-1])
            top2_rows.append(torch.topk(cand_masses, k=k_top, dim=-1).values.sum(dim=-1))
        per_head_top2_mass = torch.stack(top2_rows, dim=0)

    if max_k == 0:
        sorted_top6_scores = cand_scores.new_zeros((bsz, top_k_scores))
    else:
        sc_masked = cand_scores.masked_fill(~cand_valid_mask, float("-inf"))
        sorted_sc, _ = torch.sort(sc_masked, dim=-1, descending=True)
        valid_counts = cand_valid_mask.sum(dim=-1)
        has_any = valid_counts > 0
        last_valid_idx = (valid_counts - 1).clamp(min=0)
        min_valid = sorted_sc[torch.arange(bsz, device=cand_scores.device), last_valid_idx]
        min_valid = torch.where(has_any, min_valid, torch.zeros_like(min_valid))
        if max_k >= top_k_scores:
            top6 = sorted_sc[:, :top_k_scores]
        else:
            pad = min_valid.unsqueeze(-1).expand(bsz, top_k_scores - max_k)
            top6 = torch.cat([sorted_sc, pad], dim=-1)
        sorted_top6_scores = torch.where(torch.isfinite(top6), top6, min_valid.unsqueeze(-1))

    return per_head_entropy, per_head_top2_mass, sorted_top6_scores


def select_dynamic_k(
    scores: Sequence[float],
    probs: Sequence[float],
    tau_sel: float = 0.5,
    min_k: int = 2,
    max_k: int = 4,
) -> List[int]:
    """Select `k in [min_k, max_k]` candidate indices using `p_k > tau_sel` ordered by score."""
    n = len(scores)
    if n == 0:
        return []
    ranked = sorted(range(n), key=lambda i: float(scores[i]), reverse=True)
    above = [i for i in ranked if float(probs[i]) > float(tau_sel)]
    k_lo = min(int(min_k), n)
    k_hi = min(int(max_k), n)
    if len(above) < k_lo:
        return ranked[:k_lo]
    if len(above) > k_hi:
        return above[:k_hi]
    return above


class ScryHeads(nn.Module):
    """Joint Head 1A (candidate ranker), Head 2 (sufficiency gate), and Head 3 (bridge pointer)."""

    def __init__(
        self,
        hidden_size: int,
        num_full_layers: int,
        num_heads_per_layer: int,
        top_m: int = 8,
        pool_tau: float = 1.0,
        suff_hidden_dim: int = 256,
        suff_dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.hidden_size = int(hidden_size)
        self.num_full_layers = int(num_full_layers)
        self.num_heads_per_layer = int(num_heads_per_layer)
        self.total_heads = self.num_full_layers * self.num_heads_per_layer
        self.top_m = int(top_m)
        self.pool_tau = float(pool_tau)

        self.w = nn.Parameter(
            torch.full((self.total_heads,), 1.0 / self.total_heads, dtype=torch.float32)
        )
        self.b = nn.Parameter(torch.zeros((), dtype=torch.float32))

        self.alpha_0 = nn.Parameter(torch.tensor(1.0, dtype=torch.float32))
        self.alpha_1 = nn.Parameter(torch.tensor(0.5, dtype=torch.float32))
        self.beta_0 = nn.Parameter(torch.tensor(-1.0, dtype=torch.float32))
        self.register_buffer("tau_sel", torch.tensor(0.5, dtype=torch.float32))

        suff_in_dim = self.hidden_size + 2 * self.total_heads + 6
        self.suff_norm = nn.LayerNorm(suff_in_dim)
        self.suff_mlp = nn.Sequential(
            nn.Linear(suff_in_dim, int(suff_hidden_dim)),
            nn.GELU(),
            nn.Dropout(float(suff_dropout)),
            nn.Linear(int(suff_hidden_dim), 1),
        )
        self.register_buffer("suff_temperature", torch.tensor(1.0, dtype=torch.float32))
        self.register_buffer("suff_bias", torch.tensor(0.0, dtype=torch.float32))
        self.register_buffer("tau_stop", torch.tensor(0.5, dtype=torch.float32))

        self.span_log_scale = nn.Parameter(torch.zeros((), dtype=torch.float32))
        self.span_bias = nn.Parameter(torch.tensor(-2.0, dtype=torch.float32))

    def forward(
        self,
        r: torch.Tensor,
        h_suff: torch.Tensor,
        cand_token_mask: torch.Tensor,
        cand_spans: Sequence[Sequence[Tuple[int, int]]],
        cand_valid_mask: torch.Tensor,
        token_to_cand: Optional[torch.Tensor] = None,
    ) -> ScryHeadOutputs:
        """Compute Heads 1A, 2, and 3 in fp32 from `r` (`[B, M, L]`) and `h_suff` (`[B, D]`)."""
        r_f = r.float()
        log_r = torch.log(r_f.clamp(min=1e-6))

        s_t = torch.einsum("m,bml->bl", self.w, log_r) + self.b
        cand_scores = pool_candidates_top_m(s_t, cand_spans, top_m=self.top_m, tau=self.pool_tau)

        if cand_scores.shape[1] > 0:
            masked_scores = cand_scores.masked_fill(~cand_valid_mask, float("-inf"))
            max_scores = masked_scores.max(dim=-1, keepdim=True).values
            max_scores = torch.where(
                torch.isfinite(max_scores), max_scores, torch.zeros_like(max_scores)
            )
            member_logits = (
                self.alpha_0 * cand_scores
                + self.alpha_1 * (cand_scores - max_scores)
                + self.beta_0
            )
            member_probs = torch.sigmoid(member_logits)
        else:
            member_logits = cand_scores.new_zeros((cand_scores.shape[0], 0))
            member_probs = cand_scores.new_zeros((cand_scores.shape[0], 0))

        per_head_entropy, per_head_top2_mass, sorted_top6_scores = compute_head_distribution_stats(
            r=r_f,
            cand_token_mask=cand_token_mask,
            cand_spans=cand_spans,
            cand_scores=cand_scores,
            cand_valid_mask=cand_valid_mask,
            top_k_scores=6,
            token_to_cand=token_to_cand,
        )
        suff_feat = torch.cat(
            [h_suff.float(), per_head_entropy, per_head_top2_mass, sorted_top6_scores],
            dim=-1,
        )
        suff_logits = self.suff_mlp(self.suff_norm(suff_feat)).squeeze(-1)
        temp = self.suff_temperature.clamp(min=1e-3)
        suff_probs = torch.sigmoid((suff_logits + self.suff_bias) / temp)

        span_scale = torch.exp(self.span_log_scale.clamp(min=-4.0, max=4.0))
        span_logits = span_scale * s_t + self.span_bias

        return ScryHeadOutputs(
            s_t=s_t,
            cand_scores=cand_scores,
            member_logits=member_logits,
            member_probs=member_probs,
            suff_logits=suff_logits,
            suff_probs=suff_probs,
            span_logits=span_logits,
            per_head_entropy=per_head_entropy,
            per_head_top2_mass=per_head_top2_mass,
            sorted_top6_scores=sorted_top6_scores,
        )


def load_scry_heads_state(
    heads: ScryHeads,
    state_dict: dict[str, torch.Tensor],
    source_desc: str = "",
) -> None:
    """Load `scry_heads.pt`, slicing head-indexed weights automatically when layers are truncated."""
    sd = dict(state_dict)
    sd.setdefault("suff_bias", torch.tensor(0.0, dtype=torch.float32))

    orig_m = int(sd["w"].shape[0])
    target_m = int(heads.total_heads)
    if orig_m > target_m:
        d = int(heads.hidden_size)
        sd["w"] = sd["w"][:target_m]
        keep_idx = torch.cat(
            [
                torch.arange(0, d, dtype=torch.long),
                torch.arange(d, d + target_m, dtype=torch.long),
                torch.arange(d + orig_m, d + orig_m + target_m, dtype=torch.long),
                torch.arange(d + 2 * orig_m, d + 2 * orig_m + 6, dtype=torch.long),
            ]
        )
        for key in ("suff_norm.weight", "suff_norm.bias"):
            if key in sd:
                sd[key] = sd[key].index_select(0, keep_idx)
        if "suff_mlp.0.weight" in sd:
            sd["suff_mlp.0.weight"] = sd["suff_mlp.0.weight"].index_select(1, keep_idx)
    elif orig_m < target_m:
        raise RuntimeError(
            f"scry_heads.pt has {orig_m} heads but model expects {target_m} ({source_desc})"
        )

    missing, unexpected = heads.load_state_dict(sd, strict=False)
    real_unexpected = [k for k in unexpected if not k.startswith(("stage_w.", "stage_b."))]
    if missing or real_unexpected:
        raise RuntimeError(
            f"scry_heads.pt mismatch loading {source_desc}: missing={missing}, unexpected={real_unexpected}"
        )
