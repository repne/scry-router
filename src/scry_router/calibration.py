"""Pure-Python/PyTorch calibration math: Clopper-Pearson bounds & 5-fold OOF Platt Head-2 fitting."""

from __future__ import annotations

import math
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
import torch


def _betacf(a: float, b: float, x: float, max_iter: int = 200, eps: float = 3.0e-14) -> float:
    """Evaluate continued fraction for incomplete beta function via modified Lentz's method."""
    fpmin = 1.0e-300
    qab = a + b
    qap = a + 1.0
    qam = a - 1.0
    c = 1.0
    d = 1.0 - qab * x / qap
    if abs(d) < fpmin:
        d = fpmin
    d = 1.0 / d
    h = d
    for m in range(1, max_iter + 1):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        if abs(d) < fpmin:
            d = fpmin
        c = 1.0 + aa / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        h *= d * c

        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        if abs(d) < fpmin:
            d = fpmin
        c = 1.0 + aa / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < eps:
            break
    return h


def regularized_incomplete_beta(x: float, a: float, b: float) -> float:
    """Compute regularized incomplete beta function `I_x(a, b)` in pure Python `math`."""
    if a <= 0.0 or b <= 0.0:
        raise ValueError(f"Beta shape parameters must be > 0, got a={a!r}, b={b!r}")
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    log_bt = (
        math.lgamma(a + b)
        - math.lgamma(a)
        - math.lgamma(b)
        + a * math.log(x)
        + b * math.log1p(-x)
    )
    bt = math.exp(log_bt)
    if x < (a + 1.0) / (a + b + 2.0):
        val = bt * _betacf(a, b, x) / a
    else:
        val = 1.0 - bt * _betacf(b, a, 1.0 - x) / b
    return min(max(val, 0.0), 1.0)


def clopper_pearson_lower_bound(k: int, n: int, alpha: float = 0.10) -> float:
    """Exact 1-sided Clopper-Pearson lower confidence bound for `k` successes in `n` trials.

    At confidence `1 - alpha` (e.g. `alpha=0.10` for a 90% lower confidence bound):
      - `0.0` if `k <= 0` or `n <= 0`
      - `alpha ** (1 / n)` if `k == n` (exact `Beta^{-1}(alpha; n, 1)`)
      - `Beta^{-1}(alpha; k, n - k + 1)` for `0 < k < n`.
    """
    if not (0.0 < float(alpha) < 1.0):
        raise ValueError(f"alpha must be strictly in (0, 1), got {alpha!r}")
    n_i = int(n)
    k_i = int(k)
    if n_i < 0:
        raise ValueError(f"n must be >= 0, got {n_i}")
    if k_i > n_i:
        raise ValueError(f"k ({k_i}) cannot exceed n ({n_i})")
    if n_i == 0 or k_i <= 0:
        return 0.0
    if k_i == n_i:
        return float(float(alpha) ** (1.0 / float(n_i)))

    a = float(k_i)
    b = float(n_i - k_i + 1)
    lo, hi = 0.0, 1.0
    target = float(alpha)
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        if regularized_incomplete_beta(mid, a, b) < target:
            lo = mid
        else:
            hi = mid
        if hi - lo <= 1e-13:
            break
    return 0.5 * (lo + hi)


def _stable_sigmoid(x: float) -> float:
    if x >= 0.0:
        z = math.exp(-x)
        return float(1.0 / (1.0 + z))
    z = math.exp(x)
    return float(z / (1.0 + z))


def _fit_platt_lbfgs(
    logits: np.ndarray,
    labels: np.ndarray,
    l2_reg: float = 1e-5,
) -> Tuple[float, float, float]:
    """Fit `sigmoid(logit / T + b_post)` in float64 via `strong_wolfe` L-BFGS.

    Safe to call inside `torch.no_grad()` or `torch.inference_mode()`.
    Returns `(suff_temperature=T, suff_bias=T * b_post, grad_inf)`.
    """
    with torch.inference_mode(False), torch.enable_grad():
        x_t = torch.tensor(np.asarray(logits, dtype=np.float64), dtype=torch.float64)
        y_t = torch.tensor(np.asarray(labels, dtype=np.float64), dtype=torch.float64)
        log_temp = torch.zeros((), dtype=torch.float64, requires_grad=True)
        b_post = torch.zeros((), dtype=torch.float64, requires_grad=True)
        reg = float(l2_reg)

        opt = torch.optim.LBFGS(
            [log_temp, b_post],
            lr=1.0,
            max_iter=200,
            tolerance_grad=1e-11,
            tolerance_change=1e-15,
            line_search_fn="strong_wolfe",
        )

        def _closure() -> torch.Tensor:
            opt.zero_grad()
            temp = torch.exp(log_temp.clamp(min=-6.0, max=6.0))
            scaled = x_t / temp + b_post
            loss = torch.nn.functional.binary_cross_entropy_with_logits(scaled, y_t)
            if reg > 0.0:
                loss = loss + reg * (log_temp * log_temp + b_post * b_post)
            loss.backward()
            return loss

        opt.step(_closure)
        # Re-evaluate gradient norm at the final point.
        _closure()
        g_t = float(log_temp.grad.abs().item()) if log_temp.grad is not None else 0.0
        g_b = float(b_post.grad.abs().item()) if b_post.grad is not None else 0.0
        grad_inf = max(g_t, g_b)

        temp_val = float(torch.exp(log_temp.detach().clamp(min=-6.0, max=6.0)).item())
        b_post_val = float(b_post.detach().item())
        suff_bias = temp_val * b_post_val
    return temp_val, suff_bias, grad_inf


def _stratified_kfold_indices(
    labels: np.ndarray,
    n_folds: int,
    seed: int,
) -> List[Tuple[np.ndarray, np.ndarray]]:
    rng = np.random.default_rng(int(seed))
    pos_idx = np.flatnonzero(labels == 1).copy()
    neg_idx = np.flatnonzero(labels == 0).copy()
    rng.shuffle(pos_idx)
    rng.shuffle(neg_idx)

    pos_splits = np.array_split(pos_idx, n_folds)
    neg_splits = np.array_split(neg_idx, n_folds)
    folds: List[Tuple[np.ndarray, np.ndarray]] = []
    n_total = len(labels)
    all_mask = np.ones(n_total, dtype=bool)
    for f in range(n_folds):
        val_idx = np.concatenate([pos_splits[f], neg_splits[f]])
        mask = all_mask.copy()
        mask[val_idx] = False
        tr_idx = np.flatnonzero(mask)
        folds.append((tr_idx, val_idx))
    return folds


def fit_oof_head2_platt_clopper_pearson(
    suff_logits: Sequence[float] | np.ndarray,
    suff_labels: Sequence[int] | np.ndarray,
    *,
    n_folds: int = 5,
    seed: int = 20261211,
    min_suff0_recall: float = 0.90,
    alpha: float = 0.10,
    l2_reg: float = 1e-5,
) -> Dict[str, Any]:
    """Fit Head-2 Platt scaling via stratified K-fold OOF cross-fitting + Clopper-Pearson `tau_stop`.

    Selects `tau_stop` maximizing OOF balanced sufficiency accuracy `0.5 * (TPR_1 + TNR_0)`
    subject to `clopper_pearson_lower_bound(k_escalated_0, n_0, alpha=alpha) >= min_suff0_recall`,
    falling back to maximum `suff=0` escalation recall if the bound is infeasible.
    """
    logits = np.asarray(suff_logits, dtype=np.float64).reshape(-1)
    labels = np.asarray(suff_labels, dtype=np.int64).reshape(-1)
    if logits.shape != labels.shape or logits.size == 0:
        raise ValueError(
            f"suff_logits ({logits.shape}) and suff_labels ({labels.shape}) must be non-empty and match"
        )
    if not bool(np.all(np.isfinite(logits))):
        raise ValueError("suff_logits must contain only finite values (no NaN or Inf)")
    if not np.all((labels == 0) | (labels == 1)):
        raise ValueError("suff_labels must contain only 0 and 1")
    n_pos = int((labels == 1).sum())
    n_neg = int((labels == 0).sum())
    if n_pos == 0 or n_neg == 0:
        raise ValueError(f"Both classes required for Platt fitting (n_pos={n_pos}, n_neg={n_neg})")

    k_folds = max(2, min(int(n_folds), n_pos, n_neg))
    folds = _stratified_kfold_indices(labels, n_folds=k_folds, seed=seed)

    p_oof = np.empty_like(logits, dtype=np.float64)
    fold_grad_infs: List[float] = []
    for tr_idx, val_idx in folds:
        t_f, b_f, g_f = _fit_platt_lbfgs(logits[tr_idx], labels[tr_idx], l2_reg=l2_reg)
        fold_grad_infs.append(g_f)
        z_val = (logits[val_idx] + b_f) / max(t_f, 1e-6)
        p_oof[val_idx] = np.array([_stable_sigmoid(float(z)) for z in z_val], dtype=np.float64)

    suff_temperature, suff_bias, full_grad_inf = _fit_platt_lbfgs(logits, labels, l2_reg=l2_reg)

    # Evaluate every distinct OOF threshold operating point (stop_search iff p >= tau).
    uniq = np.unique(p_oof)
    mids = 0.5 * (uniq[:-1] + uniq[1:]) if uniq.size > 1 else np.empty((0,), dtype=np.float64)
    candidates = np.concatenate(
        [
            np.array([0.0], dtype=np.float64),
            uniq,
            mids,
            np.array([min(1.0, float(uniq[-1]) + 1e-9), 1.0], dtype=np.float64),
        ]
    )
    candidates = np.unique(np.clip(candidates, 0.0, 1.0))

    p_pos = p_oof[labels == 1]
    p_neg = p_oof[labels == 0]

    # Cache Clopper-Pearson LCB by integer k_esc for instant lookup across candidates.
    lcb_cache: Dict[int, float] = {}

    def _lcb(k_esc: int) -> float:
        if k_esc not in lcb_cache:
            lcb_cache[k_esc] = clopper_pearson_lower_bound(k_esc, n_neg, alpha=alpha)
        return lcb_cache[k_esc]

    best_feasible: Tuple[float, float, int, float, int, int] | None = None
    best_fallback: Tuple[int, float, float, int, int] | None = None

    for tau in candidates:
        tau_f = float(tau)
        k_esc = int((p_neg < tau_f).sum())
        k_stop1 = int((p_pos >= tau_f).sum())
        tpr1 = k_stop1 / float(n_pos)
        tnr0 = k_esc / float(n_neg)
        bal_acc = 0.5 * (tpr1 + tnr0)
        lcb_val = _lcb(k_esc)

        if lcb_val >= float(min_suff0_recall):
            # Prefer highest balanced accuracy; tie-break by higher escalation recall then lower tau.
            score_key = (round(bal_acc, 12), round(lcb_val, 12), k_esc, -tau_f)
            if best_feasible is None or score_key > best_feasible[:4]:
                best_feasible = (*score_key, tau_f, k_esc, k_stop1)

        fb_key = (k_esc, round(bal_acc, 12), -tau_f)
        if best_fallback is None or fb_key > best_fallback[:3]:
            best_fallback = (*fb_key, tau_f, k_esc, k_stop1)

    if best_feasible is not None:
        _, _, _, _, best_tau, best_k_esc, best_k_stop1 = best_feasible
        constraint_satisfied = True
    else:
        assert best_fallback is not None
        _, _, _, best_tau, best_k_esc, best_k_stop1 = best_fallback
        constraint_satisfied = False

    return {
        "suff_temperature": float(suff_temperature),
        "suff_bias": float(suff_bias),
        "tau_stop": float(best_tau),
        "oof_balanced_acc": float(0.5 * (best_k_stop1 / float(n_pos) + best_k_esc / float(n_neg))),
        "oof_suff0_escalation_recall": float(best_k_esc / float(n_neg)),
        "oof_suff0_clopper_pearson_lcb": float(_lcb(best_k_esc)),
        "oof_suff1_stop_rate": float(best_k_stop1 / float(n_pos)),
        "constraint_satisfied": bool(constraint_satisfied),
        "min_suff0_recall_target": float(min_suff0_recall),
        "alpha": float(alpha),
        "n_folds": int(k_folds),
        "n_total": int(logits.size),
        "n_suff1": int(n_pos),
        "n_suff0": int(n_neg),
        "head2_grad_inf": float(full_grad_inf),
        "max_fold_grad_inf": float(max(fold_grad_infs)),
    }
