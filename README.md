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

## Checkpoints (v1 & v2)

| Alias | Version | Size | Format | VRAM / Resident | Hugging Face Repo | Architecture |
| :--- | :---: | :---: | :--- | :---: | :--- | :--- |
| `v1-0.8b-w4w8` (`v1`) | v1 | 0.8B | Mixed W4/W8 GPTQ | ~533 MiB | `repne/scry-0.8b-omni-w4w8` (`v1.0.0`) | Repeated-query causal FullAttn + Head 1A/2/3 |
| `v1-0.8b` | v1 | 0.8B | BF16 | ~1.44 GiB | `repne/scry-0.8b-omni` (`v1.0.0`) | Repeated-query causal FullAttn + Head 1A/2/3 |
| `v2-0.8b` (`v2`) | v2 | 0.8B | BF16 | ~1.45 GiB | `repne/Scry2-0.8B` | Bidirectional FullAttn + Top-8 `162`-subset `LinkSetHead` |
| `v2-4b` | v2 | 4B | BF16 | ~8.04 GiB | `repne/Scry2-4B` | Bidirectional FullAttn + Top-8 `162`-subset `LinkSetHead` (128 FullAttn heads) |

> **Tip (faster downloads):** Passing `token="hf_..."` or setting `HF_TOKEN` enables higher Hugging Face Hub download rate limits.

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
| **Tight VRAM (~550 MiB) or edge/sidecar, 2-hop RAG** | `v1-0.8b-w4w8` | `fast` (rank-ordered) or `order_invariant` (unordered pools) | `auto` (`head1a_dynamic`) | `always_escalate` (fast local index) or `id_tau_stop` (slow API) | Lowest memory footprint (~533 MiB), ~21 ms/pass at `d=20` |
| **Default production 2–4 hop RAG (best speed/quality)** | `v2-0.8b` | `fast` (`bs=1` is already bidirectional) | `head1b_f2` (for LLM reader) or `head1b_f1` (exact set) | `always_escalate` (fast local search) or `bayes_prior_pi025` (mixed 1h/multi-hop) | Strong 3–4 hop recall & variable-cardinality exact-set accuracy at ~20 ms |
| **Low-VRAM `0.8B` with maximum recall (latency budget ~60–80 ms)** | `v2-0.8b` | `ScryEnsemble(router, k_ens=3..4)` | `head1b_f2` / `head1b_f1` | Same as above | Averages 3–4 candidate permutations in one batched forward pass; cuts order variance further without 4B VRAM |
| **Maximum multi-hop accuracy & long pools (`d=50..100`) ahead of large LLMs** | `v2-4b` | `fast` + `cand_bi_use_flex=True` for `d >= 50` on CUDA | `head1b_f2` (for LLM reader) or `head1b_f1` (exact set) | `always_escalate` or `bayes_prior_pi025` | 128 FullAttn heads; supports `num_layers=24` or `28` to trim ~25% VRAM & latency |
| **High-throughput offline / batch indexing** | `v2-0.8b` or `v2-4b` | `router.route_batch(..., batch_size=16)` | `head1b_f1` or `head1b_f2` | — | Length-sorted batching minimizes padding waste |

### When Scry Helps (and When It Doesn't)
- **Original goal (multi-hop retrieval):** Scry was designed, trained, and benchmarked specifically for **linking 2–4 interdependent passages** (multi-hop QA, schema/table join selection, incident triage across logs + deploys, caller → callee → definition code chains) where pairwise cross-encoders miss bridge passages that don't mention the original question.
- **Pure 1-hop vs. mixed 1-hop + multi-hop traffic:**
  - **Pure 1-hop semantic similarity:** Prefer a standard bi-encoder or pairwise cross-encoder — they may be faster (depending on model size), are trained on massive 1-hop IR corpora, and don't pay cross-passage prefill overhead when passages can be judged in isolation.
  - **Mixed 1-hop + multi-hop traffic:** Scry v2 can serve mixed traffic in a single sidecar (v2 training includes `4,000` 1-hop pools so Head 1A ranks the answering passage and Head 2 can stop at Round 1), **with an important calibration caveat**: see [Single-Hop & Mixed-Traffic Calibration Workaround](#single-hop--mixed-traffic-calibration-workaround) below.
- **When to enable early stopping (`operating_point`)**:
  - **`"always_escalate"`**: Best when your retriever is fast and cheap (e.g., in-RAM BM25 or local FAISS taking 2–5 ms) and queries are mostly multi-hop — running round 2 costs ~20 ms and avoids false-early-stop recall loss.
  - **`"id_tau_stop"`**: Best when traffic is roughly 50/50 single-hop vs. multi-hop and your retriever has high latency or per-query API cost.
  - **`"bayes_prior_pi025"`**: Best when live round-1 pools are only sufficient ~25% of the time (shifts Head 2's decision threshold conservatively via closed-form Bayes log-odds adjustment; customize with `pi_live` / `pi_cal`).

---

## Quickstart

### 1. Load a v1 or v2 Checkpoint

```python
from huggingface_hub import snapshot_download
from scry_router import ScryRouter

# Option A: Built-in preset alias (downloads + caches + loads automatically)
router = ScryRouter.from_pretrained("v2-4b", device="cuda")          # Scry v2 4B (BF16)
router = ScryRouter.from_pretrained("v2-0.8b", device="cuda")        # Scry v2 0.8B (BF16)
router = ScryRouter.from_pretrained("v1-0.8b-w4w8", device="cuda")   # Scry v1 0.8B (W4/W8 GPTQ)
router = ScryRouter.from_pretrained("v1-0.8b", device="cuda")        # Scry v1 0.8B (BF16)

# Option B: Direct Hugging Face repo ID (optional token for faster Hub downloads)
router = ScryRouter.from_pretrained("repne/Scry2-4B", device="cuda", token="hf_...")

# Option C: Explicit snapshot_download path
ckpt_dir = snapshot_download("repne/Scry2-4B")
router = ScryRouter.from_pretrained(ckpt_dir, device="cuda")

# Option D: Layer-truncated / head-chopped variant (e.g. 24L or 28L on 32-layer 4B)
router = ScryRouter.from_pretrained("v2-4b", num_layers=24, device="cuda")
router = ScryRouter.from_pretrained("v2-4b", num_layers=24, use_set_head=False, device="cuda")  # Head-1A-only
```

`quantization="auto"` (default) auto-detects BF16 vs. packed W4/W8 checkpoints, and `router.version` automatically returns `"v1"` or `"v2"`. `dtype=None` (default) automatically selects `torch.bfloat16` on CUDA and `torch.float32` on CPU/MPS for laptop self-hosting:

```python
# Laptop / CPU self-hosting (automatically uses float32 on CPU/MPS):
router = ScryRouter.from_pretrained("v1-0.8b-w4w8", device="cpu")  # ~533 MiB packed W4/W8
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
| `"head1b_f1"` | v2 | Bayes F1-optimal subset over Top-8 (`162` subsets) | Exact-set evidence selection when hop count $|Y^+|$ is unknown |
| `"head1b_f2"` | v2 | Bayes F2-optimal (recall-weighted) subset | **Recommended before an answering LLM** — prefers keeping a borderline gold passage over dropping it |
| `"head1b_map"` | v2 | Maximum a posteriori subset | Highest exact-match probability under the calibrated subset distribution |
| `"head1b_fixed_k"` | v2 | Best subset of exact size `top_k` (`1..4`) | When hop count / budget is known in advance |
| `"head1a_dynamic"` | v1 & v2 | Calibrated Head 1A dynamic-$k$ (`tau_sel`, $k \in [2, 4]$; $k \in [1, 4]$ under `mixed_1hop`/`single_hop`) | Canonical v1 selection mode (or head-chopped `use_set_head=False`) |
| `"top_k"` | v1 & v2 | Fixed `top_k` passages ranked by Head 1A score | Fixed context budget |

#### Single-Hop & Mixed-Traffic Calibration Workaround

> **Validation Caveat (Temporary Workaround):** Scry's original research goal and evaluation suite are strictly **multi-hop (`|Y+| ∈ {2, 3, 4}`)**; **no pure 1-hop IR benchmark (MS MARCO, NQ, BEIR) has been formally evaluated or used for calibration yet.** Although v2's training schedule included `4,000` single-hop pools (mainly so Head 2 learns when a single passage is sufficient), post-hoc Head-1B calibration ran strictly on multi-hop `musique_dev_tune` (`0` single-hop items), which drove `set_card_bias[0]` (`|S|=1`) down to its `-6.0` floor on the published v2 checkpoints (and `head1a_dynamic` clamps `min_dynamic_k = 2`).
>
> Clear 1-hop hits often still overcome `-6.0` on their own, but borderline 1-hop queries with a close topical distractor will lean toward returning 2 passages instead of 1.

Until a dedicated 1-hop/mixed calibration split is benchmarked, `ScryRouter` exposes a **non-mutating, thread-safe runtime workaround** (`calibration_profile` and explicit `set_card_bias`):

| Profile | Effect on Head 1B `set_card_bias[0]` (`|S|=1`) | Effect on `{2,3,4}`-hop biases | `head1a_dynamic` `min_k` | Intended Use |
| :--- | :--- | :--- | :---: | :--- |
| `"default"` *(default)* | Checkpoint value (`-6.0` on published v2) | Unchanged | `2` | Locked multi-hop paper behavior |
| `"mixed_1hop"` | Lifted to `-0.92901` (A4 training prior debias) | Unchanged | `1` | Mixed 1-hop + multi-hop traffic *(temporary workaround)* |
| `"single_hop"` | Lifted to `0.0` (neutral vs. `|S|=2` gauge pin) | Unchanged | `1` | Predominantly 1-hop traffic *(temporary workaround)* |

```python
from scry_router import ScryRouter

# Set a router-wide default for mixed 1-hop + multi-hop traffic (weights are never mutated):
router = ScryRouter.from_pretrained("v2-4b", calibration_profile="mixed_1hop", device="cuda")

# Or override per-request (thread-safe across concurrent requests):
out = router.route(question, candidates, calibration_profile="single_hop")

# Or pass a custom 4-float set_card_bias fitted on your own validation mix:
out = router.route(question, candidates, set_card_bias=[-0.5, 0.0, 0.76, 6.0])
```

Note that lifting `set_card_bias[0]` has **zero effect** on Head-1A ranking or fixed-`k` multi-hop recall, but because it has not been formally validated on a held-out mixed 1-hop + multi-hop benchmark, you should verify it on your own query distribution (especially if strict multi-hop exact-set accuracy matters).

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
4. **Final Round:** Reranks the enriched pool and returns `SearchResult` (`selected_doc_ids`, `selected_texts`, `rounds_executed`, `stopped_early`, `trace`).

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


router = ScryRouter.from_pretrained("v2-4b", device="cuda")
mh = MultiHopRetriever(
    router=router,
    retriever=ExistingSearchAdapter(client, docs_by_id),
    pool_size=20,
    k_keep=4,
    max_rounds=3,                         # 2 for 2-hop (v1/v2); 3 for 3–4 hop chains (v2)
    operating_point="bayes_prior_pi025",  # skip extra rounds on slow/paid search APIs when Round 1 is sufficient
    selection_policy="head1b_f2",
    expansion_strategy="auto",            # "frontier" on v2 / >=3 rounds; "global" on v1 2-round
    max_frontier_anchors=2,
)
result = mh.search("Which river runs through the birthplace of the director of Inception?")
print(result.selected_texts)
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
# List available v1 & v2 presets
scry-router models

# Download a checkpoint (optional --token or HF_TOKEN for higher rate limits)
scry-router download v2-4b

# Inspect checkpoint architecture, version, layer count, quantization & calibration buffers
scry-router info v2-4b

# Route passages from JSON stdin or file (supports --num-layers, --no-set-head, and --calibration-profile)
scry-router route v1-0.8b-w4w8 --question "..." --candidates-file passages.json
scry-router route v2-4b --num-layers 24 --question "..." --candidates-file passages.json
scry-router route v2-4b --calibration-profile mixed_1hop --question "..." --candidates-file passages.json
scry-router route v2-4b --set-card-bias "-0.93,0.0,0.76,6.0" --question "..." --candidates-file passages.json
```

---

## Development & Tests

```bash
pip install -e ".[dev]"
pytest -v
```

## License

Apache License 2.0. See [LICENSE](LICENSE).
