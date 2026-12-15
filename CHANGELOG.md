# Changelog

All notable changes to `scry-router` are documented in this file.

## [2.2.0] - 2026-12-15

### Added
- **Generalized Recall-Weighted Bayes Set Decoder (`U_{λ, β}`):**
  - Parameterized `Head 1B` (`LinkSetHead`) 162-subset utility $U_{\lambda, \beta}(S, S') = \lambda\,\mathbb{I}[S = S'] + (1 - \lambda)\,\operatorname{F}_\beta(S, S')$ with bounded device-aware `[162, 162]` matrix caching keyed by `(round(λ, 6), round(β, 6))` (`0.00 ms` per-query overhead).
  - Exposed `decode_mode`, `utility_lambda`, and `utility_beta` across `ScryModel`, `ScryRouter`, `ScryEnsemble`, and the `scry-router route` CLI (`--decode-mode`, `--utility-lambda`, `--utility-beta`), plus round-specific `utility_beta_mid` / `utility_beta_final` in `MultiHopRetriever`.
  - Guaranteed bit-exact parity (`max |Δ| == 0.0`) between `(λ = 0.25, β = 1.00)` and `"u14"` / `"u_1_4"`, leaving single-pass Round-1 fast-path routing unchanged (`0.0 pp` 1-hop drift).
- **Anchor-Pinned Round-Robin Multi-Round Pool Merger (`merge_round_pool_anchor_rr`) + Cross-Round Query Dedup:**
  - Added `merge_round_pool_anchor_rr`, `normalize_frontier_query` (`norm_alnum_v1`), and `dedup_frontier_queries` to pin Head 1B's selected anchors $S_{t-1}^*$ (optionally cumulative up to `max_pinned_anchors = 6`), deduplicate normalized Head 3 frontier queries across rounds, and fill remaining pool slots deterministically round-robin across multi-branch frontier streams.
  - Added `MultiHopRetriever(..., preset="v21_recall_rr" | "paper_v21_repro")` defaulting to combined `U_{0.25, 1.50}` + `Anchor-RR` (**`+4.50 pp` `3–4h` Exact-Set EM** and **`+3.33 pp` `Qwen3.5-4B` Reader EM** on 3-round open-corpus `musique_dev_tune` `3–4h` with frozen `Scry2.1-0.8B` at `0.00 ms` overhead; `Anchor-RR` drives the `+4.50 pp` Exact-Set EM jump while intermediate `U_{0.25, 1.50}` adds ever-seen ceiling `+0.5 pp` and Passage F1 `+0.42 pp`), while keeping `preset="paper_v21_repro"` (`u14` + legacy pool merging) intact for bit-for-bit paper unseal reproducibility.

## [2.1.0] - 2026-12-14

### Added
- First-class **Scry v2.1** checkpoints (`v2.1-4b`, `v2.1-4b-w4w8`, `v2.1-0.8b`, `v2.1-0.8b-w4w8`) with one-shot sealed unseal benchmarks (`N = 4,702`, `7/8` confirmatory PASS).
- Closed-form `u_1_4` composite set utility and checkpoint-local `calibration_profiles.json` multi-head calibration (5-fold OOF Platt + 1-sided 90% Clopper-Pearson `Head 2` halting).
- Monotonic best-sufficiency round retention (`retain_best_round=True`) and active-slot batch compaction (`MultiHopRetriever.search_batch`).

### Removed
- Removed superseded Scry v1 and frozen Scry v2 presets while preserving full packed `W4/W8` (`scry_int4_asym_v1`) quantization and layer-truncation support.

## [2.0.0] - 2026-12-12

### Added
- Initial standalone production release of `scry-router` (`ScryRouter`, `ScryModel`, `ScryEnsemble`, `MultiHopRetriever`, `BM25Index`, packed `W4/W8` runtime loader, and `scry-router` CLI).
