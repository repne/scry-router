# Scry v2.1 Overview & System Integration

## What Scry v2.1 Is

**Scry v2.1** (`Scry2.1-0.8B` / `Scry2.1-4B`, built on Qwen3.5 hybrid Gated DeltaNet + Full-Attention backbones) is a **zero-decode prefill 1–4 hop context router** for unified single-hop and multi-hop RAG pipelines.

Instead of autoregressively generating reasoning chains, relevance labels, or follow-up search queries, Scry v2.1 reads a query together with `20–100` retrieved candidate passages in **one single prefill forward pass (0 generated tokens, `30–84 ms` at `d = 20`)** and produces three structured outputs simultaneously:

1. **Linked Evidence Set Selection (Head 1A + Head 1B `LinkSetHead` + `u_1_4`):**
   - Uses a **3-zone bidirectional full-attention mask (`cand_bi_fullattn`)** so all candidate passages attend to each other bidirectionally (eliminating candidate-order bias and letting earlier passages read later prerequisite hops in one pass).
   - **Head 1A** scores every passage from tail sentinel attention to narrow the pool to the Top-8 candidates.
   - **Head 1B (`LinkSetHead`)** scores all `162` non-empty subsets of size `1..4` over those Top-8 candidates using the closed-form **`u_1_4` composite set utility** ($U_{1/4}(S, S') = 0.25\,\mathbb{I}[S = S'] + 0.75\,\mathrm{F1}(S, S')$), selecting 1 passage cleanly on single-hop queries (`k_1h = 1.19`) and linked 2–4 passage chains on multi-hop queries.
2. **Context Sufficiency Gating (Head 2):**
   - Reads the `<read_suff>` sentinel hidden state plus attention entropy/concentration features (calibrated via 5-fold OOF Platt + 90% Clopper-Pearson bounds) to output `p_sufficient` and `stop_search`, halting sufficient 1-hop queries in Round 1 without firing redundant searches.
3. **Zero-Decode Bridge Extraction for Next-Hop Search (Head 3):**
   - Extracts missing bridge entities/terms directly from prefill attention using `AdaSparse` (top-K IDF-weighted sparse terms) and a 2-state `GLR-Viterbi` span decoder—with per-anchor frontier tracking and hard `0.0×` masking of previously queried terms so multi-round (`2–3` round) searches advance along the chain rather than re-querying earlier hops.

It ships as BF16 (`Scry2.1-0.8B` `~1.5 GiB`, `Scry2.1-4B` `~7.85 GiB`) and packed mixed `W4/W8` GPTQ (`Scry2.1-0.8B-W4W8` `~0.50 GiB` VRAM / `0.49 GiB` disk, `<= 0.80 pp` max dev drop; `Scry2.1-4B-W4W8` `~2.48 GiB` VRAM / `2.41 GiB` disk, `<= 0.50 pp` 12-metric parity PASS), supports dynamic top-layer truncation (`num_layers=24`), and runs on GPU (`SDPA` / leaf-compiled `flex_attention` for long pools) or self-hosted laptop CPU.

**Key One-Shot Sealed Metrics (`v21_sealed_eval`, `N = 4,702`, 3-seed means, `7/8` confirmatory PASS):**
- **Sealed Multi-Hop (`N = 1,000`, `d = 20`, H8 PASS):** `Scry2.1-4B` reaches **`91.9%`** unknown-`k` Exact-Set (`99.5%` `2Wiki` `k=gold`, `92.3%` `HotpotQA` `k=gold`); `Scry2.1-0.8B` reaches **`84.8%`** Exact-Set (`99.1%` `2Wiki`, `88.7%` `HotpotQA`).
- **Sealed Mixed 1–4 Hop (`N = 2,006` gold-present, H4–H6 PASS):** `Scry2.1-4B` reaches **`74.3%` Unified Exact-Set EM / `78.4%` F1** (`+36.9–47.8 pp` EM vs `QRRanker-4B` `37.4%`, `jina-v3.5` `30.5%`, `Qwen3-4B` `26.5%`); `Scry2.1-0.8B` reaches **`65.8%` EM / `73.0%` F1**.
- **Sealed Single-Hop `nDCG@10` (`d = 50`):** **`63.4%`** on `NQ` (#1 overall, H1 PASS), **`40.6%`** on 0-shot `FiQA` & **`20.1%`** on 0-shot `SCIDOCS` (H3 PASS), **`37.8%`** on `MS MARCO` (H2 miss vs `jina-v3.5` `40.3%` / `bge-v2-m3` `40.8%`).
- **Sealed Head 2 Sufficiency Gate (H7 PASS):** **`79.7%`** (`4B`) / **`73.5%`** (`0.8B`) verified non-MS MARCO 50/50 Bal-Acc (`+22.1–29.7 pp` vs external SOTA; `75.3%` / `69.9%` full MS MARCO-included).
- **Solo `600 W` Latency:** `30 ms` (`0.8B`) / `84 ms` (`4B`) at `d = 20` (`NQ`, ~1.8K words), and `511 ms` (`0.8B`) / `1,487 ms` (`4B`) at `d = 100` (`SciFact`, ~30K+ tokens — beating `jina-v3.5` `2,053 ms`, `QRRanker-4B` `1,493 ms`, and `Qwen3-4B` `2,391 ms`).

---

## How It Fits Into an Existing System

Scry v2.1 is a **drop-in middleware sidecar** placed between your existing search/retrieval backend and your downstream answering LLM—it does **not** replace your search index or your answering model:

```text
User Query
   │
   ▼
Existing Retriever (Elasticsearch / OpenSearch / pgvector / Qdrant / FAISS / Hybrid)
   │  20–100 candidate passages
   ▼
Scry v2.1 Router (single zero-decode prefill pass, 30–84 ms @ d=20)
   ├──► if not stop_search (multi-hop incomplete):
   │        bridge_terms / spans ──► Round 2–3 query back to Existing Retriever
   │                                  (keep top anchors + add novel hits, re-route)
   └──► selected_texts (1–4 linked passages, 80–95% context pruned)
            │
            ▼
        Existing Answering LLM (local model or commercial API)
```

---

## Components It Replaces

In a typical RAG stack, Scry v2.1 replaces **four separate stages** with one prefill pass:

| Replaced Component | Typical Production Implementation | How Scry v2.1 Replaces It |
| :--- | :--- | :--- |
| **1. Reranker / Pairwise Cross-Encoder** | Bi-encoder top-`k` cutoff, pairwise cross-encoder (BGE/Cohere/Jina), or listwise LLM reranker | Jointly scores all `20–100` passages with bidirectional cross-candidate attention + `162`-subset `LinkSetHead` (`u_1_4`), returning 1 passage on single-hop queries and linked 2–4 passage chains on multi-hop queries. |
| **2. Context Compressor / Prompt Trimmer** | Extractive prompt compressors (LLMLingua-style) or stuffing 20–50 passages into the answering LLM | Prunes 80–95% of distractor passages up front so the expensive answering LLM only reads (and bills for) the 1–4 linked evidence passages. |
| **3. LLM-as-a-Judge Sufficiency / Loop Controller** | Dedicated LLM call or agent step deciding *"Do I have enough information to answer, or should I search again?"* | Head 2 outputs calibrated `p_sufficient` / `stop_search` inside the exact same prefill pass (0 extra LLM calls, 0 generated tokens). |
| **4. Autoregressive Query Rewriter / HyDE / Sub-Query Decomposer** | LLM call generating follow-up search queries or decomposed sub-questions for hop 2 and hop 3 (e.g., IRCoT / ReAct search turns) | Head 3 (`AdaSparse` + `GLR-Viterbi` + frontier term masking) extracts next-hop bridge terms and entity spans directly from attention weights with zero decoding. |

### What It Does *Not* Replace
- **Primary corpus index / retriever** (Elasticsearch, pgvector, Qdrant, Milvus, FAISS, etc.) — Scry v2.1 operates on the top `20–100` candidates retrieved per round.
- **Answering / synthesis LLM** — Scry v2.1 never generates user-facing prose; it only routes the minimal linked evidence set to the answering model.
- **Pure isolated web-snippet keyword search** (like `MS MARCO` where `bge-v2-m3` / `jina-v3.5` lead by `2.5–3.0 pp` on `nDCG@10` if multi-hop linking and sufficiency gating are never needed).
