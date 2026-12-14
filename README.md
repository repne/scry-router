# scry-router

**Zero-Decode Prefill Multi-Hop Retrieval Router (Scry v1 & v2)**

`scry-router` is a self-contained production Python package for running **Scry v1** and **Scry v2** checkpoints (`0.8B` and `4B`, BF16 and mixed `W4/W8` GPTQ) ahead of any local LLM or commercial API with **zero generated tokens per pass**.

In a single prefill forward pass over 20–100 retrieved passages, `ScryRouter` makes three decisions simultaneously:
1. **Selects the linked evidence subset** — trims 80–95% of distractor passages before your downstream answering LLM reads or bills for them.
2. **Predicts context sufficiency** (Head 2) — flags whether all required hops are already present (`stop_search=True`) or another search round is needed (`stop_search=False`).
3. **Extracts next-hop bridge terms & entity spans** (Head 3) — pulls missing bridge entities directly out of prefill attention (`AdaSparse` K=8 + 2-state `GLR-Viterbi`) with zero autoregressive query generation.

---

## Installation

```bash
pip install -e .
```

Optional CUDA kernels for faster Qwen3.5 Gated DeltaNet prefill on GPU:

```bash
pip install -e ".[fast-kernels]"
```

---

## Checkpoints (v1, v2, & v2.1)

| Alias | Version | Size | Format | VRAM / Resident | Solo `d=20 / d=50` | Default Profile | Hugging Face Repo | Architecture |
| :--- | :---: | :---: | :--- | :---: | :---: | :---: | :--- | :--- |
| `v2.1-4b` | v2.1 | 4B | BF16 | ~7.85 GiB | 79 ms / 230 ms | `mixed_1hop` (`u_1_4`) | `repne/Scry2.1-4B` | Unified 1–4 Hop: Bidirectional FullAttn + `LinkSetHead` + `u_1_4` |
| `v2.1-0.8b` (`v2.1`) | v2.1 | 0.8B | BF16 | ~1.5 GiB | 25 ms / 64 ms | `mixed_1hop` (`u_1_4`) | `repne/Scry2.1-0.8B` | Unified 1–4 Hop: Bidirectional FullAttn + `LinkSetHead` + `u_1_4` |
| `v2-4b` | v2 | 4B | BF16 | ~7.85 GiB | 79.4 ms / 229.6 ms | `default` (`bayes_f1`) | `repne/Scry2-4B` | Pure Multi-Hop: Bidirectional FullAttn + `LinkSetHead` (128 FullAttn heads) |
| `v2-4b-w4w8` (`v2-w4w8`) | v2 | 4B | Mixed W4/W8 GPTQ | ~2.48 GiB (`2.41 GiB` disk) | 82.1 ms / — | `default` (`bayes_f1`) | `repne/Scry2-4B-W4W8` | Pure Multi-Hop: Bidirectional FullAttn + `LinkSetHead` (`<=0.17 pp` BF16 parity) |
| `v2-0.8b` (`v2`) | v2 | 0.8B | BF16 | ~1.5 GiB | 25.0 ms / 64.3 ms | `default` (`bayes_f1`) | `repne/Scry2-0.8B` | Pure Multi-Hop: Bidirectional FullAttn + Top-8 `162`-subset `LinkSetHead` |
| `v1-0.8b-w4w8` (`v1`) | v1 | 0.8B | Mixed W4/W8 GPTQ | ~533 MiB | ~21 ms / ~49 ms | `default` | `repne/scry-0.8b-omni-w4w8` (`v1.0.0`) | Repeated-query causal FullAttn + Head 1A/2/3 |
| `v1-0.8b` | v1 | 0.8B | BF16 | ~1.44 GiB | ~20.8 ms / ~49.0 ms | `default` | `repne/scry-0.8b-omni` (`v1.0.0`) | Repeated-query causal FullAttn + Head 1A/2/3 |

> **Tip (faster downloads):** Passing `token="hf_..."` or setting `HF_TOKEN` enables higher Hugging Face Hub download rate limits.

### Benchmark Highlights (Scry v2, 3-Seed Closed-Pool & Reader Transfer)

From the Scry 2 evaluation suite (strictly calibrated on `MuSiQue-tune`, zero fitting on `MuSiQue-eval` or `2Wiki`; solo `bs=1` medians at `600 W`):

| Model / Router | MSQ `d=20` 3–4h (%) | MSQ `d=20` Exact-Set (%) | MSQ `d=50` 3–4h (%) | 2Wiki OOD (%) | `\|Fwd−Rev\|` (pp) | `Qwen4-35B-A3B` EM (`d=50`) | `Llama-3.1-8B` EM (`d=50`) | `35B` E2E Speedup (`d=50 / d=100`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Scry2-4B`** (`head1b_f2` / `f1`) | **78.0** | **75.0** | **65.5** | **95.2** | **0.1** | **53.5** (11.3× comp.) | **43.5** | 1.75× / 2.27× |
| **`Scry2-0.8B`** (`head1b_f2` / `f1`) | 66.3 | 64.0 | 48.7 | 90.8 | 0.9 | 49.2 (10.9× comp.) | 38.0 | **2.40× / 3.82×** |
| `QRRanker-4B` (top-4) | 49.4 | 44.4 | 26.6 | 76.0 | 5.8 | 44.4 (9.0× comp.) | 32.8 | 1.92× / 2.69× |
| `jina-reranker-v3.5` (0.6B, top-4) | 20.8 | 20.8 | 10.1 | 36.4 | 28.2 | 33.4 (8.9× comp.) | 25.2 | — |
| `bge-reranker-v2-m3` (0.6B) | 14.8 | 15.8 | 7.4 | 25.2 | 0.0 | — | — | — |
| `stuff_top50` (no routing) | — | — | — | — | — | 40.1 (1.0×) | 21.6 | 1.00× / 1.00× |

- **`Scry2-4B-W4W8` parity:** Compresses `7.85 GiB` BF16 to **`2.48 GiB` resident VRAM** (`2.41 GiB` on disk, `3.17×` VRAM reduction) within **`<= 0.17 pp` max drop** across `MuSiQue-tune` metrics (`82.1 ms` vs. `80.1 ms` BF16 at `d=20`).
- **Zero-retraining `24L` truncation (`num_layers=24` on `v2-4b`):** Runs in **`60.6 / 162.5 ms`** (`d=20 / d=50`) while retaining **`81.2%` overall (`77.0%` 3–4h)** known-`k` recall at `d=20` and **`66.6%` 3–4h** known-`k` recall at `d=50` (with a tune-fit 9-parameter linear readout per Scry 2 Table 3 Panel B).

---

## Integrating Into an Existing System (Quick Architecture Guide)

Most production systems already have a search backend (Elasticsearch, OpenSearch, pgvector, Qdrant, Milvus, Pinecone, Weaviate, LanceDB, FAISS, etc.) and an answering LLM. **`scry-router` is designed to drop straight between them without replacing either:**

```text
User Query ─► Your Existing Retriever (Elasticsearch / pgvector / Qdrant / ...)
                    │  20–50 candidate passages
                    ▼
              ScryRouter.route()   ◄── 1 zero-decode prefill pass (~19–80 ms)
               ├─► selected_texts (2–4 linked passages) ─► Your Answering LLM (local or API)
               └─► if not stop_search: bridge_terms / spans ─► Round 2 query to Your Retriever
```

- **Core (always use):** `ScryRouter.from_pretrained(...)` + `router.route(...)` (or `router.route_batch(...)`).
- **Optional — Multi-round helper (`MultiHopRetriever`):** Automates the 2–3 round bridge-expansion loop against **your existing search backend** via a 2-method `RetrieverProtocol` adapter. The bundled `BM25Index` is only a lightweight in-RAM fallback for prototyping, tests, or small local corpora — **in production, keep your existing Elasticsearch / pgvector / Qdrant / hybrid retriever.**
- **Optional — Multi-permutation ensembling (`ScryEnsemble`):** **Not needed in most production setups.** `ScryRouter` already handles single-pass bidirectional attention on v2 (`mode="fast"`) and 2-pass reversal symmetry on v1 (`mode="order_invariant"`). Only use `ScryEnsemble` in the narrow case where `v2-4b` does not fit in VRAM and you want to trade 3–4× latency on `v2-0.8b` for ~1–2 pp extra accuracy.

---

## Choosing the Optimal Setup (Decision Guide)

Use this matrix to select the right checkpoint, mode, selection policy, and retrieval loop for your workload:

| Workload / Constraint | Checkpoint | `mode` / Wrapper | `selection_policy` | `operating_point` | Notes |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Unified 1–4 hop & single-hop production RAG (4B max accuracy)** | `v2.1-4b` | `fast` + `cand_bi_use_flex=True` for `d >= 50` on CUDA | `auto` (`head1b_f1` with `u_1_4`) or `head1b_f2` | `id_tau_stop` (mixed 1h/multi-hop) or `always_escalate` | Defaults to `calibration_profile="mixed_1hop"` + `u_1_4`; `67.1%` Mixed 1–4h Unified EM & `96.8%` `2Wiki-VarCard` Exact-Set (3-seed dev) at `79 / 230 ms` |
| **Unified 1–4 hop & single-hop production RAG (0.8B low latency)** | `v2.1-0.8b` | `fast` (`bs=1` is already bidirectional) | `auto` (`head1b_f1` with `u_1_4`) or `head1b_f2` | `id_tau_stop` or `always_escalate` | Defaults to `calibration_profile="mixed_1hop"` + `u_1_4`; `60.2%` Mixed 1–4h Unified EM & `87.6%` `2Wiki-VarCard` Exact-Set at `25 / 64 ms` |
| **Pure 2–4 hop RAG on tight VRAM (~2.5 GiB) or laptop self-hosting** | `v2-4b-w4w8` | `fast` + `cand_bi_use_flex=True` for `d >= 50` on CUDA | `head1b_f2` (for LLM reader) or `head1b_f1` (exact set) | `always_escalate` or `bayes_prior_pi025` | `3.17×` smaller than BF16 (`2.48 GiB` VRAM, `<=0.17 pp` drop, `~82 ms` at `d=20`); beats `0.8B` ensemble by `+14.2 pp` at `d=50` |
| **Pure 2–4 hop RAG, maximum multi-hop recall & long pools (`d=50..100`)** | `v2-4b` or `v2-0.8b` | `fast` + `cand_bi_use_flex=True` for `d >= 50` on CUDA | `head1b_f2` (for LLM reader) or `head1b_f1` (exact set) | `always_escalate` or `bayes_prior_pi025` | `v2-4b` (`7.85 GiB`, `79 / 230 ms`, `num_layers=24` runs `60.6 / 162.5 ms`); `v2-0.8b` (`~1.5 GiB`, `25 / 64 ms`, `2.40× / 3.82×` 35B E2E speedup) |
| **Tight VRAM (~550 MiB) or edge/sidecar, 2-hop RAG** | `v1-0.8b-w4w8` | `fast` (rank-ordered) or `order_invariant` (unordered pools) | `auto` (`head1a_dynamic`) | `always_escalate` (fast local index) or `id_tau_stop` (slow API) | Lowest memory footprint (~533 MiB), ~21 ms/pass at `d=20` |
| **High-throughput offline / batch indexing** | `v2.1-4b`, `v2.1-0.8b`, `v2-4b-w4w8`, or `v2-0.8b` | `router.route_batch(..., batch_size=16)` | `head1b_f1` or `head1b_f2` | — | Length-sorted batching minimizes padding waste |

### When Scry Helps (and When It Doesn't)
- **Unified 1–4 hop RAG (`v2.1-4b` / `v2.1-0.8b`):** Use **Scry v2.1** when production traffic mixes single-hop lookups and 2–4-hop cross-document queries in one router (`67.1%` Mixed 1–4h Unified EM and `73.4%` Head 2 Balanced Sufficiency Acc on the verified non-MS MARCO `NQ + SciFact + Multi-Hop` view [`69.1%` full `N=2,000`], 3-seed dev pending final sealed unseal update).
- **Pure multi-hop retrieval (`v2-4b` / `v2-4b-w4w8` / `v2-0.8b`):** Use **Scry v2** when workloads are strictly 2–4 interdependent passages (multi-hop QA, schema/table join selection, incident triage across logs + deploys, caller → callee → definition code chains) where pairwise cross-encoders miss bridge passages that don't mention the original question.
- **Pure single-hop raw web keyword snippet search (e.g., `MS MARCO`):** While `Scry2.1` brings `MS MARCO d=50 nDCG@10` to `35.5%` (`4B`) / `34.5%` (`0.8B`), dedicated 1-hop IR cross-encoders trained on millions of web-snippet pairs remain strong alternatives when queries are exclusively isolated single-hop web keyword search.
- **When to enable early stopping (`operating_point`)**:
  - **`"always_escalate"`**: Best when your retriever is fast and cheap (e.g., in-RAM BM25 or local FAISS taking 2–5 ms) and queries are mostly multi-hop — running round 2 costs ~20 ms and avoids false-early-stop recall loss.
  - **`"id_tau_stop"`**: Best when traffic is roughly 50/50 single-hop vs. multi-hop and your retriever has high latency or per-query API cost.
  - **`"bayes_prior_pi025"`**: Best when live round-1 pools are only sufficient ~25% of the time (shifts Head 2's decision threshold conservatively via closed-form Bayes log-odds adjustment; customize with `pi_live` / `pi_cal`).

---

## Quickstart

### 1. Load a v1, v2, or v2.1 Checkpoint

```python
from huggingface_hub import snapshot_download
from scry_router import ScryRouter

# Option A: Built-in preset alias (downloads + caches + loads automatically)
router = ScryRouter.from_pretrained("v2.1-4b", device="cuda")        # Scry v2.1 4B Unified 1–4h (auto mixed_1hop + u_1_4)
router = ScryRouter.from_pretrained("v2.1-0.8b", device="cuda")      # Scry v2.1 0.8B Unified 1–4h (auto mixed_1hop + u_1_4)
router = ScryRouter.from_pretrained("v2-4b-w4w8", device="cuda")     # Scry v2 4B (Mixed W4/W8 GPTQ, ~2.48 GiB)
router = ScryRouter.from_pretrained("v2-4b", device="cuda")          # Scry v2 4B (BF16, ~7.85 GiB)
router = ScryRouter.from_pretrained("v2-0.8b", device="cuda")        # Scry v2 0.8B (BF16, ~1.5 GiB)
router = ScryRouter.from_pretrained("v1-0.8b-w4w8", device="cuda")   # Scry v1 0.8B (W4/W8 GPTQ, ~533 MiB)
router = ScryRouter.from_pretrained("v1-0.8b", device="cuda")        # Scry v1 0.8B (BF16, ~1.44 GiB)

# Option B: Direct Hugging Face repo ID (optional token for faster Hub downloads)
router = ScryRouter.from_pretrained("repne/Scry2.1-4B", device="cuda", token="hf_...")
router = ScryRouter.from_pretrained("repne/Scry2-4B-W4W8", device="cuda", token="hf_...")

# Option C: Explicit snapshot_download path
ckpt_dir = snapshot_download("repne/Scry2.1-4B")
router = ScryRouter.from_pretrained(ckpt_dir, calibration_profile="mixed_1hop", device="cuda")

# Option D: Layer-truncated / head-chopped variant (e.g. 24L or 28L on 32-layer 4B)
router = ScryRouter.from_pretrained("v2-4b", num_layers=24, device="cuda")
router = ScryRouter.from_pretrained("v2-4b-w4w8", num_layers=24, device="cuda")
router = ScryRouter.from_pretrained("v2-4b", num_layers=24, use_set_head=False, device="cuda")  # Head-1A-only
```

`quantization="auto"` (default) auto-detects BF16 vs. packed W4/W8 checkpoints, and `router.version` automatically returns `"v1"` or `"v2"`. `dtype=None` (default) automatically selects `torch.bfloat16` on CUDA and `torch.float32` on CPU/MPS for laptop self-hosting:

```python
# Laptop / CPU self-hosting (automatically uses float32 on CPU/MPS):
router = ScryRouter.from_pretrained("v2-4b-w4w8", device="cpu")    # packed W4/W8 4B (~2.41 GiB on disk)
router = ScryRouter.from_pretrained("v1-0.8b-w4w8", device="cpu")  # packed W4/W8 0.8B (~533 MiB on disk)
router = ScryRouter.from_pretrained("v2-0.8b", device="cpu")
```

> **Concurrency:** `ScryRouter.route()`, `ScryRouter.route_batch()`, and `BM25Index` are thread-safe for concurrent requests (backbone prefill is serialized via an internal re-entrant lock, and `BM25Index` uses per-call score buffers). For maximum multi-core throughput, run one process per worker.

### 2. Single-Pass Routing (`route` & `route_batch`)

```python
out = router.route(
    question="Where was the director of the film 'Inception' born?",
    candidates=retrieved_passages,      # list of strings or {"title": ..., "text": ...} dicts
    operating_point="always_escalate",  # "id_tau_stop" | "bayes_prior_pi025" | "always_escalate"
    selection_policy="head1b_f2",       # "auto" | "head1b_f1" | "head1b_f2" | "head1b_map" | "head1a_dynamic" | "top_k"
)

# RouteResult supports both attribute access and dict indexing:
selected_passages = out.selected_texts          # or out["selected_texts"]
selected_indices = out.selected_indices         # or out["selected_indices"]
if not out.stop_search:
    next_hop_terms = out.bridge_terms           # [(term, weight), ...]
    next_hop_spans = out.spans                  # [{"cand_idx": ..., "text": ..., "score": ...}, ...]
```

For multiple queries, use length-sorted batching:

```python
results = router.route_batch(questions, candidate_pools, batch_size=16)
```

For long v2 pools (`50–100+` passages) on CUDA, enable leaf-compiled `flex_attention` to keep memory and latency low:

```python
out = router.route(question, candidates_50, cand_bi_use_flex=True)
```

#### Understanding `selection_policy`
| Policy | Supported Versions | Behavior | When to Use |
| :--- | :---: | :--- | :--- |
| `"auto"` *(default)* | v1 & v2 | `head1b_f1` on v2, `head1a_dynamic` on v1 | Safe default for any checkpoint |
| `"head1b_f1"` | v2 & v2.1 | Bayes optimal subset over Top-8 (`162` subsets) using `set_decode_utility` (`"bayes_f1"` on v2; `"u_1_4"` on v2.1 `mixed_1hop`/`single_hop`) | Exact-set evidence selection when hop count $|Y^+|$ is unknown |
| `"head1b_f2"` | v2 & v2.1 | Bayes F2-optimal (recall-weighted) subset | **Recommended before an answering LLM** — prefers keeping a borderline gold passage over dropping it |
| `"head1b_map"` | v2 & v2.1 | Maximum a posteriori subset | Highest exact-match probability under the calibrated subset distribution |
| `"head1b_fixed_k"` | v2 & v2.1 | Best subset of exact size `top_k` (`1..4`) | When hop count / budget is known in advance |
| `"head1a_dynamic"` | v1, v2, & v2.1 | Calibrated Head 1A dynamic-$k$ (`tau_sel`, $k \in [2, 4]$; $k \in [1, 4]$ under `mixed_1hop`, $k = 1$ under `single_hop`) | Canonical v1 selection mode (or head-chopped `use_set_head=False`) |
| `"top_k"` | v1, v2, & v2.1 | Fixed `top_k` passages ranked by Head 1A score | Fixed context budget |

#### Single-Hop, Mixed-Traffic Calibration & `u_1_4` Set Utility

Scry v2 and v2.1 ship with **non-mutating, thread-safe multi-head calibration profiles** (`calibration_profile="default" | "mixed_1hop" | "single_hop"`) and closed-form composite set decoding (`set_decode_utility="bayes_f1" | "u_1_4"`):

- **Closed-form `u_1_4` composite set utility (`0.0 ms` overhead):**
  - Under `"bayes_f1"` (V2 `"default"`, bit-exact V2 parity), `"head1b_f1"` selects $\arg\max_S \sum_{S'} P(S')\,\mathrm{F1}(S, S')$.
  - Under `"u_1_4"` (used by `v2.1-4b` and `v2.1-0.8b` `"mixed_1hop"` / `"single_hop"` profiles via `calibration_profiles.json`), `"head1b_f1"` selects $\arg\max_S \sum_{S'} P(S')\,U_{1/4}(S, S')$ where $U_{1/4}(S, S') = 0.25\,\mathbb{I}[S = S'] + 0.75\,\mathrm{F1}(S, S')$. This prevents Bayes-F1 hedging from over-selecting 2 passages on confident 1-hop queries while leaving `"head1b_f2"`, `"head1b_map"`, and `"head1b_fixed_k"` exact and unchanged. The active utility is reported in `out.extras["set_decode_utility"]` (and `router.set_decode_utility`).
- **Three-tier resolution (zero weight mutation):**
  1. **`"default"`:** Uses the checkpoint's locked multi-hop buffers and `"bayes_f1"` bit-for-bit (`set_card_bias`, `set_temperature`, `tau_sel`, `min_dynamic_k=2`, `max_dynamic_k=4`, `suff_temperature`, `suff_bias`, `tau_stop`).
  2. **Checkpoint-local `calibration_profiles.json`:** Automatically loaded from `ckpt_dir / "calibration_profiles.json"` when present (`schema_version = "scry_v21_calibration_profiles_v1"`, including `"set_decode_utility": "u_1_4"` on `Scry2.1-*`). Preset aliases `v2.1-4b` and `v2.1-0.8b` default to `calibration_profile="mixed_1hop"` when loaded via `ScryRouter.from_pretrained("v2.1-4b")` (explicit `calibration_profile="default"` or `"single_hop"` always wins).
  3. **Built-in validated v2.1 presets for published frozen `Scry2-4B` / `Scry2-4B-W4W8` & `Scry2-0.8B`:** When no on-disk `calibration_profiles.json` is bundled, full v2 checkpoints automatically apply validated multi-head profiles covering **Head 1B** (`set_temperature`, `set_card_bias`), **Head 1A** (`tau_sel`, `min_dynamic_k`, `max_dynamic_k`), and **Head 2** (`suff_temperature`, `suff_bias`, `tau_stop` fitted via **5-fold OOF Platt cross-fitting + 1-sided 90% Clopper-Pearson lower bound `>= 0.90`** on `suff=0` escalation recall over all `N = 2,408` `v21_cal_tune` items). Custom, truncated, or v1 checkpoints cleanly fall back to scalar singleton floors.

- **Audited 3-seed dev highlights (`Scry v2.1`, pending final sealed unseal update):**

| Model (Solo `d=20 / d=50`) | Mixed 1–4h Unified EM (%) | `Qwen3.5-4B` Reader EM (%)† | `2Wiki-VarCard` OOD Exact-Set / `k=gold` (%) | `MuSiQue d=20` Exact-Set / `k=gold` (%) | `NQ` / `SciFact` / `MS MARCO` `d=50` `nDCG@10` (%) | Head 2 Bal. Suff. Acc (%)‡ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Scry2.1-4B`** (`79 / 230 ms`) | **67.1** (`+30.5 pp` vs best ext. SOTA) | **51.8** (`+13.4–24.4 pp`) | **96.8 / 99.0** | **73.4 / 80.8** | **60.8 / 76.1 / 35.5** | **73.4** (`0.027 pp` slot bias) |
| **`Scry2.1-0.8B`** (`25 / 64 ms`) | 60.2 | — | 87.6 / — | 64.6 / — | 56.9 / 73.3 / 34.5 | — |

- *† `Qwen3.5-4B` Reader EM evaluated on the short-answer-annotated `NQ(DPR) + MuSiQue(500)` subset (`N = 835`). ‡ Head 2 Balanced Sufficiency Acc reported on the verified non-MS MARCO (`NQ + SciFact + Multi-Hop`, `N = 1,500`) view (`69.1%` on full `N = 2,000` incl. MS MARCO).*
- *(For frozen `Scry2-4B` without v2.1 retraining, `calibration_profile="mixed_1hop"` reaches `54.4%` Mixed 1–4h Unified EM, `51.4%` `Qwen3.5-4B` Reader EM on `NQ(DPR) + MuSiQue(500)`, and `73.5%` zero-shot `SciFact` `nDCG@10`, with conservative Head 2 halting and a `-3.57 pp` Exact-Set tradeoff on `2Wiki-VarCard` vs. `"default"`.)*

| Profile | Heads Calibrated | `set_decode_utility` | `head1a_dynamic` `k` Range | Intended Use |
| :--- | :--- | :---: | :---: | :--- |
| `"default"` | Locked checkpoint buffers (unchanged) | `"bayes_f1"` | `[2, 4]` | Pure multi-hop RAG / V2 paper parity |
| `"mixed_1hop"` | Full Heads 1A, 1B (`t_set` + `set_card_bias`), & 2 (OOF Clopper-Pearson halting) | `"u_1_4"` (v2.1) / `"bayes_f1"` (v2) | `[1, 4]` | Mixed 1–4 hop production traffic (default on `v2.1-*`) |
| `"single_hop"` | Full Heads 1A, 1B (singleton prior), & 2 (OOF Clopper-Pearson halting) | `"u_1_4"` (v2.1) / `"bayes_f1"` (v2) | `[1, 1]` | Predominantly 1-hop QA / single-passage selection |

```python
from scry_router import ScryRouter

# Scry v2.1 automatically activates calibration_profile="mixed_1hop" + set_decode_utility="u_1_4":
router = ScryRouter.from_pretrained("v2.1-4b", device="cuda")
out = router.route(question, candidates)
assert out["set_decode_utility"] == "u_1_4"

# Or override per-request (thread-safe across concurrent requests, never mutates weights):
out_1h = router.route(question, candidates, calibration_profile="single_hop")
out_v2_default = router.route(question, candidates, calibration_profile="default")

# Or pass a custom 4-float set_card_bias fitted on your own validation mix:
out_custom = router.route(question, candidates, set_card_bias=[-2.12, 0.0, 3.20, 16.95])
```

---

## Multi-Round Zero-Decode Retrieval (`MultiHopRetriever`, Optional)

### Why use `MultiHopRetriever` (and how it fits your existing search stack)
In open-corpus RAG, the initial top-20 results often contain **Hop 1** (*"Inception was directed by Christopher Nolan"*) but miss **Hop 2** (*"Christopher Nolan was born in Westminster, London"*) because Hop 2 does not share keywords with the original question.

You can either drive round 2 directly inside your own pipeline using `out.stop_search` and `out.bridge_terms` / `out.spans`, or let `MultiHopRetriever` manage the loop for you:
1. **Round 1:** Fetches `pool_size` initial passages from your retriever and runs `router.route(...)`.
2. **Sufficiency Gate:** If `out.stop_search` is `True` (controlled by `operating_point`), returns immediately.
3. **Bridge Expansion:** Keeps the top `k_keep` highest-scoring passages and fills the remaining slots with novel hits retrieved using Head 3's extracted bridge terms/spans:
   - **`expansion_strategy="global"` (v1 default for 2 rounds):** Expands using global `AdaSparse` terms + top `GLR-Viterbi` span across the selected anchors.
   - **`expansion_strategy="frontier"` (v2 default / `max_rounds >= 3`):** Tracks which anchor passages and query terms have already been expanded, applies a **hard `0.0×` mask** over previously queried terms (`extract_cand_frontier_bridge`) so Round 3 never re-queries Round 2's bridge entity, and interleaves `Search(Q + bridge)` with focused `Search(bridge)` per unexpanded anchor.
4. **Best-Round Retention & Final Round:** With `retain_best_round=True` (default), if a later expansion round pulls in noisy distractors that lower sufficiency (`p_sufficient_operating` / `suff_logit`) without triggering `stop_search`, `MultiHopRetriever` retains the highest-sufficiency earlier round's evidence set (`best_round_idx`) instead of overwriting it.
5. **Active-Slot Batch Compaction (`search_batch`):** For batched multi-round retrieval, `mh.search_batch(questions, batch_size=16)` physically compacts halted queries (`stop_search=True`) out of the active batch after each round so Round `2..T` retriever calls and GPU `route_batch` prefills run strictly on remaining unhalted queries.

### Recommended Production Pattern: Wrap Your Existing Retriever (`RetrieverProtocol`)

In production, plug `MultiHopRetriever` directly into **Elasticsearch, OpenSearch, pgvector, Qdrant, Milvus, Pinecone, FAISS, or `bm25s`** by implementing the two-method `RetrieverProtocol` (`search_text` + `get_document`, plus optional `search_weighted` if your backend supports weighted sparse queries):

```python
from typing import List, Optional, Sequence
from scry_router import MultiHopRetriever, ScryRouter


class ExistingSearchAdapter:
    """Thin adapter around Elasticsearch, pgvector, Qdrant, OpenSearch, etc."""

    def __init__(self, client, docs_by_id: dict[int, str]):
        self.client = client
        self.docs = docs_by_id

    def search_text(
        self, query: str, k: int, exclude_ids: Optional[Sequence[int]] = None
    ) -> List[int]:
        excluded = set(exclude_ids or ())
        hits = self.client.search(query=query, limit=k + len(excluded))
        return [int(h.id) for h in hits if int(h.id) not in excluded][:k]

    def get_document(self, doc_id: int) -> str:
        return self.docs[int(doc_id)]


router = ScryRouter.from_pretrained("v2-4b-w4w8", calibration_profile="mixed_1hop", device="cuda")
mh = MultiHopRetriever(
    router=router,
    retriever=ExistingSearchAdapter(client, docs_by_id),
    pool_size=20,
    k_keep=4,
    max_rounds=3,                         # 2 for 2-hop (v1/v2); 3 for 3–4 hop chains (v2)
    operating_point="id_tau_stop",        # halt Round-1 sufficient 1-hop queries early (OOF Clopper-Pearson Head 2)
    selection_policy="head1b_f1",
    expansion_strategy="auto",            # "frontier" on v2 / >=3 rounds; "global" on v1 2-round
    max_frontier_anchors=2,
    retain_best_round=True,               # preserve higher-sufficiency earlier round if expansion degrades pool
)
result = mh.search("Which river runs through the birthplace of the director of Inception?")
print(result.selected_texts, result.best_round_idx)

# Batched multi-round search with active-slot compaction (halted 1-hop queries exit after Round 1):
batch_results = mh.search_batch(questions, batch_size=16)
```

### Prototyping / Local-Only Fallback: Built-in `BM25Index`

> **Note:** `BM25Index` is provided only for quick local prototyping, tests, or small in-RAM corpora. In production systems, replace it with your existing search engine (Elasticsearch, pgvector, Qdrant, etc.) via `RetrieverProtocol` above.

```python
from scry_router import BM25Index, MultiHopRetriever, ScryRouter

index = BM25Index(corpus_passages)
router = ScryRouter.from_pretrained("v2-0.8b", device="cuda")

retriever = MultiHopRetriever(
    router=router,
    retriever=index,
    pool_size=20,
    max_rounds=2,
    operating_point="always_escalate",  # in-RAM BM25 is ~2 ms, so always running Round 2 maximizes recall
    selection_policy="head1b_f2",
)
result = retriever.search("Where was the director of 'Inception' born?")
```

---

## Multi-Permutation Ensembling (`ScryEnsemble`, Optional)

> **Optional in production:** Most deployments should **not** use `ScryEnsemble`.
> - On **v2 (`v2-0.8b`, `v2-4b`)**, `cand_bi_fullattn` is already bidirectional in a single `bs=1` pass (`mode="fast"`), giving `<1 pp` directional order bias with zero ensembling overhead.
> - On **v1 (`v1-0.8b`, `v1-0.8b-w4w8`)**, `mode="order_invariant"` (`bs=2` forward + reversed) is already built directly into `ScryRouter` for unordered pools.
> - Use `ScryEnsemble` only when `v2-4b` does not fit in VRAM, you have ~60–80 ms of latency headroom, and you want ~1–2 pp higher recall/exact-set accuracy from `v2-0.8b` by averaging 3–4 candidate permutations in one batch.

### `mode="fast"` vs. `mode="order_invariant"` vs. `ScryEnsemble`

| Mode | Forward Passes | Recommended For | Why |
| :--- | :---: | :--- | :--- |
| `router.route(..., mode="fast")` *(default)* | 1 (`bs=1`) | **v2** (`0.8B` or `4B`) on any pool; **v1** on rank-ordered retrieval pools | Lowest latency. v2's `cand_bi_fullattn` lets all candidates attend bidirectionally in one pass (`<1 pp` order bias). |
| `router.route(..., mode="order_invariant")` | 1 batched (`bs=2`: fwd + rev) | **v1** on unordered / shuffled pools | v1's causal attention has ~5–12 pp forward-vs-reverse bias; averaging forward + reverse cuts bias to `<1.5 pp` (~1.6× latency). |
| `ScryEnsemble(router, k_ens=3..4)` *(optional)* | 1 batched (`bs=K_ens`) | Tight-VRAM `0.8B` deployments that can trade ~3–4× latency for +1–2 pp accuracy | Averages Head-1A scores, Head-2 `suff_logit`, token-aligned Head-3 `span_logits`, and v2's `162`-subset Head-1B posteriors across $K$ deterministic permutations (Pass 0 = identity, Pass 1 = reverse, Pass 2+ = seeded shuffles). |

### Using `ScryEnsemble`

```python
from scry_router import ScryEnsemble, ScryRouter

router = ScryRouter.from_pretrained("v2-0.8b", device="cuda")

# Fixed K=4 permutations (run as a single zero-padding batch of size 4):
ens = ScryEnsemble(router, k_ens=4)
out = ens.predict_pool(question, candidates)

# Or adapt K by pool depth (e.g., K=3 at d=20, K=4 at d=50):
ens = ScryEnsemble(router, k_ens_by_depth={20: 3, 50: 4})
batch_out = ens.predict_pool_batch(questions, candidate_pools, batch_size=16)

selected_f1 = out["set_selected_f1"]   # v2 Bayes F1 set from merged 162-subset posterior
selected_f2 = out["set_selected_f2"]   # v2 Bayes F2 set for downstream reader
```

---

## Layer-Truncated / Head-Chopped Inference (`num_layers`, `use_set_head`)

`ScryRouter.from_pretrained` supports both pre-saved truncated checkpoints (e.g., `24L` or `28L` saved directly on Hugging Face) and dynamic top-layer truncation at load time on both BF16 and packed W4/W8 checkpoints:

```python
# Load only the first 24 layers (6 FullAttn) of the 32-layer 4B model (~25% less VRAM & latency):
router = ScryRouter.from_pretrained("v2-4b", num_layers=24, device="cuda")

# Optionally chop Head 1B as well to run Head-1A-only:
router_h1a = ScryRouter.from_pretrained("v2-4b", num_layers=24, use_set_head=False, device="cuda")
```

Upper layers beyond `num_layers` are never allocated on GPU, and `ScryHeads` weights are automatically sliced to match the active FullAttn layers.

---

## CLI

```bash
# List available v1, v2, & v2.1 presets
scry-router models

# Download a checkpoint (optional --token or HF_TOKEN for higher rate limits)
scry-router download v2.1-4b
scry-router download v2-4b-w4w8

# Inspect checkpoint architecture, version, layer count, quantization & calibration profiles/utilities
scry-router info v2.1-4b

# Route passages from JSON stdin or file (v2.1-* defaults to --calibration-profile mixed_1hop + u_1_4)
scry-router route v2.1-4b --question "..." --candidates-file passages.json
scry-router route v2.1-0.8b --calibration-profile single_hop --question "..." --candidates-file passages.json
scry-router route v2-4b-w4w8 --question "..." --candidates-file passages.json
scry-router route v2-4b --num-layers 24 --question "..." --candidates-file passages.json
scry-router route v2-4b-w4w8 --calibration-profile mixed_1hop --question "..." --candidates-file passages.json
scry-router route v2-4b-w4w8 --set-card-bias "-0.93,0.0,0.76,6.0" --question "..." --candidates-file passages.json
```

---

## Development & Tests

```bash
pip install -e ".[dev]"
pytest -v
```

## License

Apache License 2.0. See [LICENSE](LICENSE).
