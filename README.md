# scry-router

**Zero-Decode Prefill 1–4 Hop Retrieval Router (Scry v2.1)**

[Scry 2 Paper & Reproduction](https://github.com/repne/scry-2-paper) · [Scry 1 Paper & Reproduction](https://github.com/repne/scry-paper)

![Scry v2.1 One-Shot Sealed Results](docs/assets/scry_v21_sealed_landscape.png)

`scry-router` is a self-contained production Python package for running **Scry v2.1** checkpoints (`0.8B` and `4B`, BF16 and packed mixed `W4/W8` GPTQ) ahead of any local LLM or commercial API with **zero generated tokens per pass**.

In a single prefill forward pass (`30–84 ms` at `d = 20`) over 20–100 retrieved passages, `ScryRouter` makes three decisions simultaneously:
1. **Selects the exact linked evidence subset (1–4 passages)** — bidirectional full-attention + Top-8 `162`-subset `LinkSetHead` (`u_1_4` composite utility) handles both single-hop lookups and 2–4 hop cross-document chains, pruning 80–95% of distractors before your answering LLM reads or bills for them.
2. **Predicts context sufficiency (Head 2)** — flags whether all required hops are already present (`stop_search=True`) or another retrieval round is needed (`stop_search=False`), stopping sufficient 1-hop queries in Round 1 without firing redundant searches.
3. **Extracts next-hop bridge terms & entity spans (Head 3)** — pulls missing bridge entities directly out of prefill attention (`AdaSparse` K=8 + 2-state `GLR-Viterbi`) with zero autoregressive query generation.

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

## Checkpoints (Scry v2.1)

| Alias | Size | Format | VRAM / Resident | Solo `d=20` / `d=100` (`~30K+ tok`) | Default Profile | Hugging Face Repo | Architecture |
| :--- | :---: | :--- | :---: | :---: | :---: | :--- | :--- |
| `v2.1-4b` (`4b`) | 4B | BF16 | ~7.85 GiB | 84 ms / 1,487 ms | `mixed_1hop` (`u_1_4`) | `repne/Scry2.1-4B` | Unified 1–4 Hop: Bidirectional FullAttn (128 heads) + `LinkSetHead` + `u_1_4` |
| `v2.1-4b-w4w8` (`4b-w4w8`) | 4B | Mixed W4/W8 GPTQ | ~2.48 GiB (`2.41 GiB` disk) | ~114 ms / — | `mixed_1hop` (`u_1_4`) | `repne/Scry2.1-4B-W4W8` | Unified 1–4 Hop (`3.26×` compression vs BF16, **`<=0.50 pp` 12-metric dev parity PASS**) |
| `v2.1-0.8b` (`v2.1`, `0.8b`) | 0.8B | BF16 | ~1.5 GiB | 30 ms / 511 ms | `mixed_1hop` (`u_1_4`) | `repne/Scry2.1-0.8B` | Unified 1–4 Hop: Bidirectional FullAttn (48 heads) + `LinkSetHead` + `u_1_4` |
| `v2.1-0.8b-w4w8` (`0.8b-w4w8`, `v2.1-w4w8`) | 0.8B | Mixed W4/W8 GPTQ | ~0.50 GiB (`0.49 GiB` disk) | ~34 ms / — | `mixed_1hop` (`u_1_4`) | `repne/Scry2.1-0.8B-W4W8` | Unified 1–4 Hop (`2.87×` compression vs BF16, `<=0.80 pp` max dev drop; `+0.40 pp` Mixed EM) |

> **Packed `W4/W8` quantization:** `ScryRouter.from_pretrained(..., quantization="auto")` natively supports packed `scry_int4_asym_v1` mixed W4/W8 checkpoints (`PackedInt4Linear`, `PackedInt8Linear`, `PackedInt4Embedding`) on CUDA and CPU with zero external quantization dependencies.
>
> **Tip (faster downloads):** Passing `token="hf_..."` or setting `HF_TOKEN` enables higher Hugging Face Hub download rate limits.

---

## One-Shot Sealed Benchmark Results (`N = 4,702`, 3-Seed Means, `7/8` Confirmatory PASS)

All Scry v2.1 checkpoints and calibration profiles were cryptographically locked prior to one-shot evaluation on `v21_sealed_eval` (`N = 4,702` unseen queries, `10,000`-draw paired bootstrap 95% CIs, `0` hits on permanent holdouts). Latencies are audited solo `bs=1` medians at `600.00 W` (`0` decoded tokens).

### 1. Sealed Multi-Hop (`N = 1,000`, `d = 20`) & Sealed Mixed 1–4 Hop (`N = 2,006` Gold-Present)

| Router | Sealed 2Wiki `2 & 4h` `k=gold` (%) | Sealed HotpotQA `2h` `k=gold` (%) | Multi-Hop Unknown-`k` Exact-Set (%) | Mixed 1–4h Unified Exact-Set EM (%) | Mixed 1–4h Passage F1 (%) | Verified Head 2 Suff. Bal-Acc (%)† | Solo `d=20` (`NQ`) / `d=100` (`~30K tok`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Scry2.1-4B`** (3-seed) | **99.5** | **92.3** | **91.9** | **74.3** (`+36.9–47.8 pp`) | **78.4** | **79.7** (`+22.1–29.7 pp`) | 84 ms / 1,487 ms |
| **`Scry2.1-0.8B`** (3-seed) | 99.1 | 88.7 | 84.8 | 65.8 (`+28.4–39.3 pp`) | 73.0 | 73.5 (`+15.9–23.5 pp`) | **30 ms / 511 ms** |
| `QRRanker-4B` (EMNLP '26) | 73.6 | 83.4 | — | 37.4 | 58.5 | 52.5 | 58 ms / 1,493 ms |
| `jina-reranker-v3.5` (0.6B) | 58.2 | 72.8 | — | 30.5 | 59.7 | 57.6 | 32 ms / 2,053 ms |
| `bge-reranker-v2-m3` (0.6B) | 51.4 | 70.0 | — | — | — | 50.0 | 19 ms / 151 ms |
| `Qwen3-Reranker-4B` | 46.8 | 68.2 | — | 26.5 | 55.9 | 50.0 | 228 ms / 2,391 ms |

*† Head 2 Sufficiency Balanced Accuracy evaluated on the verified non-MS MARCO 50/50 view (`N = 1,660`: `79.7%` `4B` / `73.5%` `0.8B`; full MS MARCO-included 50/50 secondary: `75.3%` `4B` / `69.9%` `0.8B`). On `d = 100` (`SciFact`, `~30K+` tokens), `Scry2.1-0.8B` is `4.0×` faster than `jina-v3.5` (`511 ms` vs `2,053 ms`), and `Scry2.1-4B` (`1,487 ms`) beats `jina-v3.5`, `QRRanker-4B`, and `Qwen3-Reranker-4B`.*

### 2. Sealed Single-Hop `d = 50` Ranking (`nDCG@10`, %)

| Split (`d = 50`) | `Scry2.1-4B` | `Scry2.1-0.8B` | `bge-v2-m3` | `jina-v3.5` | `Qwen3-4B` | `QRRanker-4B` | Confirmatory Verdict |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **`NQ-sealed`** (`N = 1,000`) | **63.4** *( #1 overall )* | 57.6 | 60.0 | 62.4 | 59.4 | 57.1 | **H1 PASS** (`+4.02` vs Qwen3, `+0.98` vs jina) |
| **`BEIR/FiQA`** (0-shot Finance, `N = 648`) | 40.6 | 35.3 | 37.8 | 41.9 | **41.9** | 36.3 | **H3 PASS** (macro `+2.91` vs bge, `+2.75` vs QRRanker) |
| **`BEIR/SCIDOCS`** (0-shot Science, `N = 1,000`) | 20.1 | 19.0 | 17.2 | 21.6 | **23.3** | 18.9 | **H3 PASS** (macro FiQA+SCIDOCS `-2.22` vs Qwen3) |
| **`MS MARCO-sealed`** (`N = 1,000`) | 37.8 | 35.6 | **40.8** | 40.3 | 38.8 | 35.0 | **H2 MISS** (`-0.96` vs Qwen3, `-2.49` vs jina) |
| **`TREC-DL20`** (`N = 54`) | 65.1 | 61.0 | 68.9 | 69.2 | **69.3** | 62.7 | Diagnostic (`+2.4` vs QRRanker-4B) |

- **Pre-registered confirmatory scorecard (`7/8 PASS`):** `H1` (NQ), `H3` (0-shot FiQA+SCIDOCS), `H4` (`LinkSetHead` vs `Head 1C`, `+4.64 pp` Set-EM, `k_1h = 1.19`), `H5` (Mixed vs `Qwen3-4B`, `+47.76 pp` Set-EM / `+22.46 pp` F1), `H6` (Mixed vs `jina-v3.5` `+43.77 pp` / `QRRanker-4B` `+36.89 pp`), `H7` (Head 2 Sufficiency `+22.1–29.7 pp`), and `H8` (Sealed `HotpotQA + 2Wiki`, `91.9%` Exact-Set, `95.9%` `k=gold`, `96.3%` `F2` CR) all **PASS** (including overlap-excluded sensitivity splits). Only `H2` (`MS MARCO` raw web keyword snippets) missed its `-3.0 pp` non-inferiority bound vs. `jina-v3.5` (`-2.49 pp`, `CI_lo = -3.76 pp`; passed vs. `Qwen3-4B` at `-0.96 pp`, `CI_lo = -2.37 pp`).

---

## Integrating Into an Existing System (Quick Architecture Guide)

Most production systems already have a search backend (Elasticsearch, OpenSearch, pgvector, Qdrant, Milvus, Pinecone, Weaviate, LanceDB, FAISS, etc.) and an answering LLM. **`scry-router` is designed to drop straight between them without replacing either:**

```text
User Query ─► Your Existing Retriever (Elasticsearch / pgvector / Qdrant / ...)
                    │  20–100 candidate passages
                    ▼
              ScryRouter.route()   ◄── 1 zero-decode prefill pass (30–84 ms @ d=20)
               ├─► selected_texts (1–4 linked passages) ─► Your Answering LLM (local or API)
               └─► if not stop_search: bridge_terms / spans ─► Round 2–3 query to Your Retriever
```

- **Core (always use):** `ScryRouter.from_pretrained(...)` + `router.route(...)` (or `router.route_batch(...)`).
- **Optional — Multi-round helper (`MultiHopRetriever`):** Automates the 2–3 round bridge-expansion loop against **your existing search backend** via a 2-method `RetrieverProtocol` adapter, with monotonic best-round retention (`retain_best_round=True`) and active-slot batch compaction (`search_batch`). The bundled `BM25Index` is only a lightweight in-RAM fallback for prototyping, tests, or small local corpora — **in production, keep your existing Elasticsearch / pgvector / Qdrant / hybrid retriever.**
- **Optional — Multi-permutation ensembling (`ScryEnsemble`):** **Not needed in most production setups.** `ScryRouter` already runs bidirectional full-attention in a single `bs=1` pass (`mode="fast"`). Only use `ScryEnsemble` when `v2.1-4b` does not fit in VRAM and you want to trade 3–4× latency on `v2.1-0.8b` for ~1–2 pp extra accuracy.

---

## Choosing the Optimal Setup (Decision Guide)

| Workload / Constraint | Checkpoint | `selection_policy` | `calibration_profile` | `operating_point` | Notes |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Default production unified 1–4 hop RAG (max accuracy)** | `v2.1-4b` | `auto` (`head1b_f1` + `u_1_4`) or `head1b_f2` | `mixed_1hop` *(auto default)* | `id_tau_stop` (mixed 1h/multi-hop) or `always_escalate` | `74.3%` Mixed EM, `91.9%` Multi-Hop Exact-Set, `63.4%` NQ #1, `79.7%` Head 2 Bal-Acc (`84 ms @ d=20`) |
| **4B accuracy on tight VRAM (~2.5 GiB) or laptop self-hosting** | `v2.1-4b-w4w8` | `auto` (`head1b_f1` + `u_1_4`) or `head1b_f2` | `mixed_1hop` *(auto default)* | `id_tau_stop` or `always_escalate` | `2.48 GiB` VRAM / `2.41 GiB` disk (`3.26×` smaller than BF16, `<=0.50 pp` 12-metric parity PASS, `~114 ms @ d=20`) |
| **Low-latency (~1.5 GiB) unified 1–4 hop RAG** | `v2.1-0.8b` | `auto` (`head1b_f1` + `u_1_4`) or `head1b_f2` | `mixed_1hop` *(auto default)* | `id_tau_stop` or `always_escalate` | `65.8%` Mixed EM, `84.8%` Multi-Hop Exact-Set, `30 ms @ d=20`, `511 ms @ ~30K tok` (`4.0×` faster than `jina-v3.5`) |
| **Ultra-compact (~500 MiB VRAM) / edge / laptop CPU self-hosting** | `v2.1-0.8b-w4w8` | `auto` (`head1b_f1` + `u_1_4`) or `head1b_f2` | `mixed_1hop` *(auto default)* | `id_tau_stop` or `always_escalate` | `0.50 GiB` VRAM / `0.49 GiB` disk (`2.87×` smaller than BF16, `<=0.80 pp` max dev drop, `~34 ms @ d=20` on GPU) |
| **Long pools (`d = 50..100`) on CUDA** | `v2.1-4b`, `v2.1-4b-w4w8`, or `v2.1-0.8b` | `head1b_f2` (LLM reader) or `head1b_f1` | `mixed_1hop` | `id_tau_stop` or `always_escalate` | Pass `cand_bi_use_flex=True` on CUDA; supports `num_layers=24` on `4B` to trim ~25% VRAM & latency |
| **Predominantly single-hop QA** | Any `v2.1-*` checkpoint | `auto` (`head1b_f1` + `u_1_4`) | `single_hop` | `id_tau_stop` | Singleton prior + `max_dynamic_k=1` |
| **High-throughput offline / batch routing** | Any `v2.1-*` checkpoint | `auto` or `head1b_f2` | `mixed_1hop` | `id_tau_stop` | `router.route_batch(..., batch_size=16)` or `mh.search_batch(...)` with active-slot compaction |

### When Scry Helps (and When It Doesn't)
- **Use Scry v2.1 when** traffic spans **single-hop QA and 2–4 hop cross-document retrieval** (QA, schema/table joins, incident triage across logs + deploys, caller → callee → definition code chains), or when you want **1-pass sufficiency gating + zero-decode bridge extraction** without running a separate reranker, query rewriter, and judge LLM.
- **When dedicated 1-hop IR models still shine:** If your workload is *exclusively* isolated raw web keyword snippet search (like `MS MARCO`, where `bge-v2-m3` / `jina-v3.5` lead by `2.5–3.0 pp` on `nDCG@10`) and you never need multi-hop linking or sufficiency gating.
- **When to enable early stopping (`operating_point`)**:
  - **`"id_tau_stop"`**: Recommended for mixed 1-hop + multi-hop traffic (`79.7%` verified Bal-Acc on `v2.1-4b`, halting sufficient 1-hop queries in Round 1).
  - **`"always_escalate"`**: Best when your retriever is fast and cheap (e.g., in-RAM BM25 or local FAISS taking 2–5 ms) and queries are mostly multi-hop.
  - **`"bayes_prior_pi025"`**: Best when live round-1 pools are only sufficient ~25% of the time (shifts Head 2's decision threshold conservatively via closed-form Bayes log-odds adjustment; customize with `pi_live` / `pi_cal`).

---

## Quickstart

### 1. Load a Scry v2.1 Checkpoint

```python
from huggingface_hub import snapshot_download
from scry_router import ScryRouter

# Option A: Built-in preset alias (downloads + caches + loads automatically; activates mixed_1hop + u_1_4)
router = ScryRouter.from_pretrained("v2.1-4b-w4w8", device="cuda")    # Scry v2.1 4B (W4/W8 GPTQ, ~2.48 GiB)
router = ScryRouter.from_pretrained("v2.1-4b", device="cuda")         # Scry v2.1 4B (BF16, ~7.85 GiB)
router = ScryRouter.from_pretrained("v2.1-0.8b-w4w8", device="cuda")  # Scry v2.1 0.8B (W4/W8 GPTQ, ~0.50 GiB)
router = ScryRouter.from_pretrained("v2.1-0.8b", device="cuda")       # Scry v2.1 0.8B (BF16, ~1.5 GiB)

# Option B: Direct Hugging Face repo ID (optional token for faster Hub downloads)
router = ScryRouter.from_pretrained("repne/Scry2.1-4B-W4W8", device="cuda", token="hf_...")
router = ScryRouter.from_pretrained("repne/Scry2.1-0.8B-W4W8", device="cuda", token="hf_...")

# Option C: Explicit local directory (BF16 or packed W4/W8; auto-detected via quantization="auto")
ckpt_dir = snapshot_download("repne/Scry2.1-4B-W4W8")
router = ScryRouter.from_pretrained(ckpt_dir, calibration_profile="mixed_1hop", device="cuda")

# Option D: Layer-truncated / head-chopped variant (e.g. 24L or 28L on 32-layer 4B)
router = ScryRouter.from_pretrained("v2.1-4b", num_layers=24, device="cuda")
router = ScryRouter.from_pretrained("v2.1-4b-w4w8", num_layers=24, device="cuda")
router = ScryRouter.from_pretrained("v2.1-4b", num_layers=24, use_set_head=False, device="cuda")  # Head-1A-only
```

`quantization="auto"` (default) auto-detects BF16 vs. packed `W4/W8` (`scry_int4_asym_v1`) checkpoints. `dtype=None` (default) automatically selects `torch.bfloat16` on CUDA and `torch.float32` on CPU/MPS for laptop self-hosting:

```python
# Laptop / CPU self-hosting (automatically uses float32 on CPU/MPS):
router = ScryRouter.from_pretrained("v2.1-0.8b-w4w8", device="cpu")  # packed W4/W8 0.8B (~0.49 GiB on disk)
router = ScryRouter.from_pretrained("v2.1-4b-w4w8", device="cpu")    # packed W4/W8 4B (~2.41 GiB on disk)
router = ScryRouter.from_pretrained("v2.1-0.8b", device="cpu")       # BF16 0.8B (~1.5 GiB on disk)
```

> **Concurrency:** `ScryRouter.route()`, `ScryRouter.route_batch()`, and `BM25Index` are thread-safe for concurrent requests (backbone prefill is serialized via an internal re-entrant lock, and `BM25Index` uses per-call score buffers). For maximum multi-core throughput, run one process per worker.

### 2. Single-Pass Routing (`route` & `route_batch`)

```python
out = router.route(
    question="Where was the director of the film 'Inception' born?",
    candidates=retrieved_passages,      # list of strings or {"title": ..., "text": ...} dicts
    operating_point="id_tau_stop",      # "id_tau_stop" | "bayes_prior_pi025" | "always_escalate"
    selection_policy="auto",            # "auto" | "head1b_f1" | "head1b_f2" | "head1b_map" | "head1a_dynamic" | "top_k"
)

# RouteResult supports both attribute access and dict indexing:
selected_passages = out.selected_texts          # or out["selected_texts"]
selected_indices = out.selected_indices         # or out["selected_indices"]
active_utility = out["set_decode_utility"]      # "u_1_4" under v2.1 mixed_1hop/single_hop
if not out.stop_search:
    next_hop_terms = out.bridge_terms           # [(term, weight), ...]
    next_hop_spans = out.spans                  # [{"cand_idx": ..., "text": ..., "score": ...}, ...]
```

For multiple queries, use length-sorted batching:

```python
results = router.route_batch(questions, candidate_pools, batch_size=16)
```

For long pools (`50–100+` passages) on CUDA, enable leaf-compiled `flex_attention` to keep memory and latency low:

```python
out = router.route(question, candidates_50, cand_bi_use_flex=True)
```

#### Understanding `selection_policy`
| Policy | Behavior | When to Use |
| :--- | :--- | :--- |
| `"auto"` *(default)* | `head1b_f1` when `LinkSetHead` is active, else `head1a_dynamic` | Safe default for any checkpoint |
| `"head1b_f1"` | Bayes optimal subset over Top-8 (`162` subsets) using `set_decode_utility` (`"u_1_4"` under `mixed_1hop` / `single_hop`; `"bayes_f1"` under `default`) | Exact-set evidence selection when hop count $|Y^+|$ is unknown |
| `"head1b_f2"` | Bayes F2-optimal (recall-weighted) subset | **High-recall reader routing** — prefers keeping a borderline gold passage over dropping it |
| `"head1b_map"` | Maximum a posteriori subset | Highest exact-match probability under the calibrated subset distribution |
| `"head1b_fixed_k"` | Best subset of exact size `top_k` (`1..4`) | When hop count / budget is known in advance |
| `"head1a_dynamic"` | Calibrated Head 1A dynamic-$k$ (`tau_sel`, $k \in [1, 4]$ under `mixed_1hop`, $k = 1$ under `single_hop`, $k \in [2, 4]$ under `default`) | Head-chopped `use_set_head=False` checkpoints or Head-1A-only routing |
| `"top_k"` | Fixed `top_k` passages ranked by Head 1A score | Fixed context budget |

#### Calibration Profiles & Closed-Form `u_1_4` Set Utility

Every Scry v2.1 checkpoint bundles `calibration_profiles.json` (`schema_version = "scry_v21_calibration_profiles_v1"`), automatically loaded onto `ScryModel` and applied without mutating checkpoint weights (thread-safe per request):

- **Closed-form `u_1_4` composite set utility (`0.0 ms` overhead):**
  - Under `"u_1_4"` (active by default on `v2.1-4b` and `v2.1-0.8b` via `"mixed_1hop"` / `"single_hop"`), `"head1b_f1"` selects $\arg\max_S \sum_{S'} P(S')\,U_{1/4}(S, S')$ where $U_{1/4}(S, S') = 0.25\,\mathbb{I}[S = S'] + 0.75\,\mathrm{F1}(S, S')$. This eliminates Bayes-F1 over-selection on confident 1-hop queries (`k_1h = 1.19`) while keeping `"head1b_f2"`, `"head1b_map"`, and `"head1b_fixed_k"` exact and unchanged.
  - Under `"default"`, `"head1b_f1"` uses pure `"bayes_f1"` ($\arg\max_S \sum_{S'} P(S')\,\mathrm{F1}(S, S')$) with the checkpoint's native multi-hop buffers.

| Profile | Heads Calibrated | `set_decode_utility` | `head1a_dynamic` `k` Range | Intended Use |
| :--- | :--- | :---: | :---: | :--- |
| `"mixed_1hop"` *(default on `v2.1-*`)* | Full Heads 1A, 1B (`t_set` + `set_card_bias`), & 2 (OOF Clopper-Pearson halting) | `"u_1_4"` | `[1, 4]` | Unified 1–4 hop production traffic |
| `"single_hop"` | Full Heads 1A, 1B (singleton prior), & 2 (OOF Clopper-Pearson halting) | `"u_1_4"` | `[1, 1]` | Predominantly 1-hop QA / single-passage selection |
| `"default"` | Checkpoint native multi-hop buffers (unchanged) | `"bayes_f1"` | `[2, 4]` | Pure multi-hop parity |

```python
from scry_router import ScryRouter

# Automatically loads calibration_profiles.json with calibration_profile="mixed_1hop" + "u_1_4":
router = ScryRouter.from_pretrained("v2.1-4b", device="cuda")
out = router.route(question, candidates)
assert out["set_decode_utility"] == "u_1_4"

# Per-request overrides are thread-safe and never mutate checkpoint weights:
out_1h = router.route(question, candidates, calibration_profile="single_hop")
out_mh = router.route(question, candidates, calibration_profile="default")

# Or pass a custom 4-float set_card_bias fitted on your own validation mix:
out_custom = router.route(question, candidates, set_card_bias=[-2.12, 0.0, 3.20, 16.95])
```

---

## Multi-Round Zero-Decode Retrieval (`MultiHopRetriever`, Optional)

### Why use `MultiHopRetriever` (and how it fits your existing search stack)
In open-corpus RAG, the initial top-20 results often contain **Hop 1** (*"Inception was directed by Christopher Nolan"*) but miss **Hop 2** (*"Christopher Nolan was born in Westminster, London"*) because Hop 2 does not share keywords with the original question.

You can either drive round 2 directly inside your own pipeline using `out.stop_search` and `out.bridge_terms` / `out.spans`, or let `MultiHopRetriever` manage the loop for you:
1. **Round 1:** Fetches `pool_size` initial passages from your retriever and runs `router.route(...)`.
2. **Sufficiency Gate:** If `out.stop_search` is `True` (controlled by `operating_point`), returns immediately without firing Round 2.
3. **Bridge Expansion:** Keeps the top `k_keep` highest-scoring passages and fills the remaining slots with novel hits retrieved using Head 3's extracted bridge terms/spans:
   - **`expansion_strategy="frontier"` *(default)*:** Tracks which anchor passages and query terms have already been expanded, applies a **hard `0.0×` mask** over previously queried terms (`extract_cand_frontier_bridge`) so Round 3 never re-queries Round 2's bridge entity, and interleaves `Search(Q + bridge)` with focused `Search(bridge)` per unexpanded anchor.
   - **`expansion_strategy="global"`:** Unsplit global `AdaSparse` terms + top `GLR-Viterbi` span across the selected anchors (useful for single-chain lexical BM25).
4. **Best-Round Retention (`retain_best_round=True`):** If a later expansion round pulls in noisy distractors that lower sufficiency (`p_sufficient_operating` / `suff_logit`) without triggering `stop_search`, `MultiHopRetriever` retains the highest-sufficiency earlier round's evidence set (`best_round_idx`) instead of overwriting it.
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


router = ScryRouter.from_pretrained("v2.1-4b", device="cuda")
mh = MultiHopRetriever(
    router=router,
    retriever=ExistingSearchAdapter(client, docs_by_id),
    pool_size=20,
    k_keep=4,
    max_rounds=3,                         # 2 for 2-hop; 3 for 3–4 hop chains
    operating_point="id_tau_stop",        # halt Round-1 sufficient 1-hop queries early
    selection_policy="auto",              # head1b_f1 with u_1_4
    expansion_strategy="auto",            # defaults to "frontier"; pass "global" for single-chain lexical BM25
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
router = ScryRouter.from_pretrained("v2.1-0.8b", device="cuda")

retriever = MultiHopRetriever(
    router=router,
    retriever=index,
    pool_size=20,
    max_rounds=2,
    operating_point="always_escalate",
    selection_policy="head1b_f2",
)
result = retriever.search("Where was the director of 'Inception' born?")
```

---

## Multi-Permutation Ensembling (`ScryEnsemble`, Optional)

> **Optional in production:** Most deployments should **not** use `ScryEnsemble`.
> - `cand_bi_fullattn` is already bidirectional in a single `bs=1` pass, giving `< 0.1 pp` directional bias (`0.027 pp` slot bias on `v2.1-4b`) with zero ensembling overhead.
> - Use `ScryEnsemble` only when `v2.1-4b` does not fit in VRAM, you have latency headroom, and you want ~1–2 pp extra accuracy from `v2.1-0.8b` by averaging 3–4 candidate permutations in one batch.

```python
from scry_router import ScryEnsemble, ScryRouter

router = ScryRouter.from_pretrained("v2.1-0.8b", device="cuda")

# Fixed K=4 permutations (run as a single zero-padding batch of size 4):
ens = ScryEnsemble(router, k_ens=4)
out = ens.predict_pool(question, candidates)

# Or adapt K by pool depth (e.g., K=3 at d=20, K=4 at d=50):
ens = ScryEnsemble(router, k_ens_by_depth={20: 3, 50: 4})
batch_out = ens.predict_pool_batch(questions, candidate_pools, batch_size=16)

selected_u14 = out["set_selected_f1"]  # merged 162-subset posterior decoded with active utility (u_1_4)
selected_f2 = out["set_selected_f2"]   # Bayes F2 set for downstream reader
```

---

## Layer-Truncated / Head-Chopped Inference (`num_layers`, `use_set_head`)

`ScryRouter.from_pretrained` supports both pre-saved truncated checkpoints and dynamic top-layer truncation at load time on both BF16 and packed W4/W8 checkpoints:

```python
# Load only the first 24 layers (6 FullAttn) of the 32-layer 4B model (~25% less VRAM & latency):
router = ScryRouter.from_pretrained("v2.1-4b", num_layers=24, device="cuda")

# Optionally chop Head 1B as well to run Head-1A-only:
router_h1a = ScryRouter.from_pretrained("v2.1-4b", num_layers=24, use_set_head=False, device="cuda")
```

Upper layers beyond `num_layers` are never allocated on GPU, and `ScryHeads` weights are automatically sliced to match the active FullAttn layers.

---

## CLI

```bash
# List available Scry v2.1 presets
scry-router models

# Download a checkpoint (optional --token or HF_TOKEN for higher rate limits)
scry-router download v2.1-4b-w4w8
scry-router download v2.1-4b
scry-router download v2.1-0.8b-w4w8
scry-router download v2.1-0.8b

# Inspect checkpoint architecture, layer count, quantization & calibration profiles/utilities
scry-router info v2.1-4b-w4w8

# Route passages from JSON stdin or file (v2.1-* defaults to --calibration-profile mixed_1hop + u_1_4)
scry-router route v2.1-4b-w4w8 --question "..." --candidates-file passages.json
scry-router route v2.1-0.8b-w4w8 --question "..." --candidates-file passages.json
scry-router route v2.1-0.8b --calibration-profile single_hop --question "..." --candidates-file passages.json
scry-router route v2.1-4b-w4w8 --num-layers 24 --question "..." --candidates-file passages.json
```

---

## Development & Tests

```bash
pip install -e ".[dev]"
pytest -v
```

## Papers

- **Scry 2** (Bidirectional Full-Attention, `LinkSetHead`, & `4B` Scaling): [github.com/repne/scry-2-paper](https://github.com/repne/scry-2-paper)
- **Scry 1** (Zero-Decode Prefill Multi-Hop Routing): [github.com/repne/scry-paper](https://github.com/repne/scry-paper)

## License

Apache License 2.0. See [LICENSE](LICENSE).
