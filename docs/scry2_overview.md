# Scry-2 Overview & System Integration

## What Scry-2 Is

**Scry-2** (`Scry2-0.8B` / `Scry2-4B`, built on Qwen3.5 hybrid Gated DeltaNet + Full-Attention backbones) is a **zero-decode prefill multi-hop context router** for RAG and agentic retrieval pipelines.

Instead of autoregressively generating reasoning chains, relevance labels, or follow-up search queries, Scry-2 reads a query together with `20–100` retrieved candidate passages in **one single prefill forward pass (0 generated tokens)** and produces three structured outputs simultaneously:

1. **Linked Evidence Set Selection (Head 1A + Head 1B `LinkSetHead`):**
   - Uses a **3-zone bidirectional full-attention mask (`cand_bi_fullattn`)** so all candidate passages attend to each other bidirectionally (eliminating candidate-order bias and letting earlier passages read later prerequisite hops in one pass).
   - **Head 1A** scores every passage from tail sentinel attention to narrow the pool to the Top-8 candidates.
   - **Head 1B (`LinkSetHead`)** extracts directed cross-candidate entity-link features from the final two full-attention layers and scores all `162` non-empty subsets of size `1..4` over those Top-8 candidates, selecting the optimal variable-cardinality linked chain (via Bayes F1 for exact set selection, Bayes F2 for downstream LLM readers, MAP, or fixed-`k`).
2. **Context Sufficiency Gating (Head 2):**
   - Reads the `<read_suff>` sentinel hidden state plus attention entropy/concentration features to output a calibrated probability `p_sufficient` and `stop_search` flag (with optional closed-form Bayes base-rate prior adjustment for live traffic distributions), deciding whether the retrieved pool already contains all required hops or another retrieval round is needed.
3. **Zero-Decode Bridge Extraction for Next-Hop Search (Head 3):**
   - Extracts missing bridge entities/terms directly from prefill attention using `AdaSparse` (top-K IDF-weighted sparse terms) and a 2-state `GLR-Viterbi` span decoder—with per-anchor frontier tracking and hard `0.0×` masking of previously queried terms so multi-round (`2–3` round) searches advance along the chain rather than re-querying earlier hops.

It ships as BF16 (`0.8B` ~1.45 GiB, `4B` ~8.04 GiB) or packed mixed `W4/W8` quantized checkpoints, supports dynamic top-layer truncation (e.g., loading 24 of 32 layers on `4B`), and runs on GPU (`SDPA` / leaf-compiled `flex_attention` for long pools) or self-hosted laptop CPU.

---

## How It Fits Into an Existing System

Scry-2 is a **drop-in middleware sidecar** placed between your existing search/retrieval backend and your downstream answering LLM—it does **not** replace your search index or your answering model:

```text
User Query
   │
   ▼
Existing Retriever (Elasticsearch / OpenSearch / pgvector / Qdrant / FAISS / Hybrid)
   │  20–100 candidate passages
   ▼
Scry-2 Router (single zero-decode prefill pass, ~20–80 ms on GPU)
   ├──► if not stop_search (multi-hop incomplete):
   │        bridge_terms / spans ──► Round 2–3 query back to Existing Retriever
   │                                  (keep top anchors + add novel hits, re-route)
   └──► selected_texts (1–4 linked passages, 80–95% context pruned)
            │
            ▼
        Existing Answering LLM (local model or commercial API)
```

Integration requires only:
- **Single-round:** call `router.route(question, candidates)` (or `route_batch(...)`) on the candidate list returned by your retriever and forward `out.selected_texts` to your LLM.
- **Multi-round:** either handle `out.stop_search` + `out.bridge_terms` / `out.spans` in your existing orchestration loop, or wrap your search client in the 2-method `RetrieverProtocol` (`search_text`, `get_document`) and let `MultiHopRetriever` manage the 2–3 round frontier loop.

---

## Components It Replaces

In a typical multi-hop / agentic RAG stack, Scry-2 replaces **four separate stages** with one prefill pass:

| Replaced Component | Typical Production Implementation | How Scry-2 Replaces It |
| :--- | :--- | :--- |
| **1. Reranker / Pairwise Cross-Encoder** | Bi-encoder top-`k` cutoff, pairwise cross-encoder (BGE/Cohere/Jina), or listwise LLM reranker | Jointly scores all `20–100` passages with bidirectional cross-candidate attention + `162`-subset `LinkSetHead`, capturing bridge passages that lack direct query overlap and dynamically choosing `1–4` passages instead of a fixed `top_k`. |
| **2. Context Compressor / Prompt Trimmer** | Extractive prompt compressors (LLMLingua-style) or stuffing 20–50 passages into the answering LLM | Prunes 80–95% of distractor passages up front so the expensive answering LLM only reads (and bills for) the 1–4 linked evidence passages. |
| **3. LLM-as-a-Judge Sufficiency / Loop Controller** | Dedicated LLM call or agent step deciding *"Do I have enough information to answer, or should I search again?"* | Head 2 outputs calibrated `p_sufficient` / `stop_search` inside the exact same prefill pass (0 extra LLM calls, 0 generated tokens). |
| **4. Autoregressive Query Rewriter / HyDE / Sub-Query Decomposer** | LLM call generating follow-up search queries or decomposed sub-questions for hop 2 and hop 3 (e.g., IRCoT / ReAct search turns) | Head 3 (`AdaSparse` + `GLR-Viterbi` + frontier term masking) extracts next-hop bridge terms and entity spans directly from attention weights with zero decoding. |

### What It Does *Not* Replace (and Mixed 1-Hop Caveat)
- **Primary corpus index / retriever** (Elasticsearch, pgvector, Qdrant, Milvus, FAISS, etc.) — Scry-2 operates on the top `20–100` candidates retrieved per round.
- **Answering / synthesis LLM** — Scry-2 never generates user-facing prose; it only routes the minimal linked evidence set to the answering model.
- **Pure 1-hop semantic lookup** where passages are independent of each other — Scry-2's original goal and benchmark suite are strictly multi-hop (`2–4` linked passages), and **no pure 1-hop IR benchmark (MS MARCO / NQ / BEIR) has been evaluated or calibrated on yet**. Standard bi-encoders or pairwise cross-encoders may be faster (depending on model size) and are specifically trained for pure 1-hop workloads.
- **Mixed 1-hop + multi-hop workaround:** Because published v2 checkpoints were calibrated strictly on multi-hop `musique_dev_tune` (zero 1-hop items), `set_card_bias[0]` (`|S|=1`) is clamped to `-6.0`. As an unvalidated temporary workaround for mixed traffic without retraining, pass `calibration_profile="mixed_1hop"` (lifts `set_card_bias[0]` to `-0.92901` and allows `min_dynamic_k=1`), `calibration_profile="single_hop"` (lifts to `0.0`), or an explicit `set_card_bias=[b1, b2, b3, b4]` fitted on your own validation mix.
