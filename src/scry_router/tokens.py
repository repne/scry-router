"""Sentinel token helpers and inference input packing for Scry v1 & v2."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch

from scry_router.config import (
    QUERY_PREFIX_ORDER_MODES,
    SENTINEL_ID_LIST,
    SENTINEL_IDS,
    SENTINEL_NAMES,
    TAIL_IDX_HOP,
    TAIL_IDX_RANK,
    TAIL_IDX_SPAN,
    TAIL_IDX_SUFF,
    VALID_ORDER_MODES,
)


def validate_sentinel_ids(
    vocab_size: int,
    tokenizer: Any = None,
    sentinel_ids: Sequence[int] = SENTINEL_ID_LIST,
) -> Tuple[int, ...]:
    """Validate sentinel IDs are strictly within vocab bounds and unused by tokenizer."""
    ids = tuple(int(i) for i in sentinel_ids)
    if len(ids) != 4 or len(set(ids)) != 4:
        raise ValueError(f"Expected 4 distinct sentinel IDs, got {ids}")
    for tid in ids:
        if not (0 <= tid < vocab_size):
            raise ValueError(f"Sentinel token ID {tid} out of vocab bounds [0, {vocab_size})")
    if vocab_size >= 248320:
        for tid in ids:
            if not (248058 <= tid <= 248319):
                raise ValueError(
                    f"Qwen3.5 sentinel ID {tid} must reside in unused high range 248058..248319"
                )
    if tokenizer is not None:
        added = getattr(tokenizer, "added_tokens_decoder", None) or {}
        collisions = [tid for tid in ids if tid in added]
        if collisions:
            raise ValueError(
                f"Sentinel IDs {collisions} collide with existing added tokens: "
                f"{[str(added[c]) for c in collisions]}"
            )
    return ids


def resolve_sentinel_ids_for_vocab(vocab_size: int, tokenizer: Any = None) -> Tuple[int, ...]:
    """Return canonical Qwen3.5 sentinel IDs (`248300..248303`), or top-4 IDs for compact vocabularies."""
    if vocab_size >= 248320:
        return validate_sentinel_ids(vocab_size, tokenizer=tokenizer, sentinel_ids=SENTINEL_ID_LIST)
    if vocab_size < 16:
        raise ValueError(f"Vocab size {vocab_size} too small for 4 sentinel tokens")
    ids = tuple(vocab_size - 4 + i for i in range(4))
    return validate_sentinel_ids(vocab_size, tokenizer=tokenizer, sentinel_ids=ids)


@dataclass
class PackedPool:
    """Single packed multi-candidate sequence with candidate token & character spans."""

    input_ids: List[int]
    cand_token_spans: List[Tuple[int, int]]
    cand_char_spans: List[List[Tuple[int, int]]]
    cand_texts: List[str]
    tail_positions: Tuple[int, int, int, int]
    query_start: int
    perm: List[int]
    inv_perm: List[int]
    order_mode: str = "query_prefix_repeat"


def _tokenize_with_offsets(
    tokenizer: Any,
    text: str,
    max_tokens: Optional[int] = None,
) -> Tuple[List[int], List[Tuple[int, int]]]:
    """Tokenize `text` without special tokens, returning `(input_ids, char_spans)`."""
    try:
        enc = tokenizer(
            text,
            add_special_tokens=False,
            return_offsets_mapping=True,
            truncation=max_tokens is not None,
            max_length=max_tokens,
        )
        ids = [int(x) for x in enc["input_ids"]]
        offsets = [(int(s), int(e)) for s, e in enc["offset_mapping"]]
        if max_tokens is not None and len(ids) > max_tokens:
            ids = ids[:max_tokens]
            offsets = offsets[:max_tokens]
        return ids, offsets
    except (NotImplementedError, KeyError, TypeError):
        ids = [int(x) for x in tokenizer.encode(text, add_special_tokens=False)]
        if max_tokens is not None:
            ids = ids[:max_tokens]
        n = len(ids)
        if n == 0:
            return [], []
        step = max(1, len(text) // max(1, n))
        offsets = []
        pos = 0
        for i in range(n):
            end = len(text) if i == n - 1 else min(len(text), pos + step)
            offsets.append((pos, end))
            pos = end
        return ids, offsets


def _tokenize_batch_with_offsets(
    tokenizer: Any,
    texts: Sequence[str],
    max_tokens: Optional[int] = None,
) -> Tuple[List[List[int]], List[List[Tuple[int, int]]]]:
    """Batch-tokenize `texts` in one Rust FFI call when supported, falling back cleanly."""
    if not texts:
        return [], []
    if len(texts) == 1:
        ids, offs = _tokenize_with_offsets(tokenizer, texts[0], max_tokens=max_tokens)
        return [ids], [offs]
    try:
        enc = tokenizer(
            list(texts),
            add_special_tokens=False,
            return_offsets_mapping=True,
            truncation=max_tokens is not None,
            max_length=max_tokens,
        )
        raw_ids = enc["input_ids"]
        raw_offs = enc["offset_mapping"]
        if len(raw_ids) != len(texts):
            raise TypeError("Tokenizer batch output length mismatch")
        ids_out: List[List[int]] = []
        offs_out: List[List[Tuple[int, int]]] = []
        for ids_row, offs_row in zip(raw_ids, raw_offs):
            if max_tokens is not None and len(ids_row) > max_tokens:
                ids_row = ids_row[:max_tokens]
                offs_row = offs_row[:max_tokens]
            ids_out.append([int(x) for x in ids_row])
            offs_out.append([(int(s), int(e)) for s, e in offs_row])
        return ids_out, offs_out
    except (NotImplementedError, KeyError, TypeError, ValueError):
        ids_out, offs_out = [], []
        for t in texts:
            ids, offs = _tokenize_with_offsets(tokenizer, t, max_tokens=max_tokens)
            ids_out.append(ids)
            offs_out.append(offs)
        return ids_out, offs_out


def extract_candidate_text(cand: Any) -> str:
    """Extract canonical formatted candidate text from a string or mapping."""
    if isinstance(cand, str):
        return cand
    if isinstance(cand, dict):
        if "formatted" in cand and cand["formatted"] is not None:
            return str(cand["formatted"])
        title = str(cand.get("title", "") or "").strip()
        text = str(cand.get("text", "") or "").strip()
        return f"{title}: {text}" if title else text
    return str(cand)


class ScryInputPacker:
    """Packs candidate passages, query framing, and 4 `<read_*>` tail sentinels."""

    def __init__(
        self,
        tokenizer: Any,
        sentinel_ids: Sequence[int] = SENTINEL_ID_LIST,
        order_mode: str = "query_prefix_repeat",
        max_cand_tokens: int = 256,
        max_query_tokens: int = 128,
        sep_text: str = "\n\n---\n\n",
        q_sep_text: str = "\n\nQuestion: ",
        q_prefix_text: str = "Question: ",
    ) -> None:
        if order_mode not in VALID_ORDER_MODES:
            raise ValueError(
                f"Unsupported order_mode={order_mode!r}; expected one of {VALID_ORDER_MODES}"
            )
        self.tokenizer = tokenizer
        self.sentinel_ids = tuple(int(x) for x in sentinel_ids)
        if len(self.sentinel_ids) != 4:
            raise ValueError(f"Expected 4 sentinel IDs, got {self.sentinel_ids}")
        self.order_mode = order_mode
        self.max_cand_tokens = int(max_cand_tokens)
        self.max_query_tokens = int(max_query_tokens)
        self.sep_ids = [int(x) for x in tokenizer.encode(sep_text, add_special_tokens=False)]
        self.q_sep_ids = [int(x) for x in tokenizer.encode(q_sep_text, add_special_tokens=False)]
        self.q_prefix_ids = [int(x) for x in tokenizer.encode(q_prefix_text, add_special_tokens=False)]
        if not self.sep_ids:
            self.sep_ids = [int(getattr(tokenizer, "eos_token_id", 0) or 0)]
        if not self.q_sep_ids:
            self.q_sep_ids = list(self.sep_ids)

    def pack_inference(
        self,
        question: str,
        candidates: Sequence[Any],
        perm: Optional[Sequence[int]] = None,
    ) -> PackedPool:
        """Pack an inference pool (preserving candidate order unless `perm` is given)."""
        k_count = len(candidates)
        if perm is None:
            perm_list = list(range(k_count))
        else:
            perm_list = [int(i) for i in perm]
            if sorted(perm_list) != list(range(k_count)):
                raise ValueError(f"Invalid permutation {perm_list} for K={k_count}")
        inv_perm = [0] * k_count
        for new_idx, orig_idx in enumerate(perm_list):
            inv_perm[orig_idx] = new_idx

        q_ids, _ = _tokenize_with_offsets(self.tokenizer, question, max_tokens=self.max_query_tokens)

        input_ids: List[int] = []
        if self.order_mode in QUERY_PREFIX_ORDER_MODES:
            input_ids.extend(self.q_prefix_ids)
            input_ids.extend(q_ids)
            input_ids.extend(self.sep_ids)

        cand_texts: List[str] = [extract_candidate_text(candidates[orig_k]) for orig_k in perm_list]
        cand_ids_list, cand_char_spans = _tokenize_batch_with_offsets(
            self.tokenizer, cand_texts, max_tokens=self.max_cand_tokens
        )
        cand_token_spans: List[Tuple[int, int]] = []

        for new_k, c_ids in enumerate(cand_ids_list):
            if new_k > 0:
                input_ids.extend(self.sep_ids)
            start = len(input_ids)
            input_ids.extend(c_ids)
            end = len(input_ids)
            cand_token_spans.append((start, end))

        query_start = len(input_ids)
        input_ids.extend(self.q_sep_ids)
        input_ids.extend(q_ids)

        tail_start = len(input_ids)
        input_ids.extend(self.sentinel_ids)
        tail_positions = (
            tail_start + TAIL_IDX_RANK,
            tail_start + TAIL_IDX_HOP,
            tail_start + TAIL_IDX_SUFF,
            tail_start + TAIL_IDX_SPAN,
        )

        return PackedPool(
            input_ids=input_ids,
            cand_token_spans=cand_token_spans,
            cand_char_spans=cand_char_spans,
            cand_texts=cand_texts,
            tail_positions=tail_positions,
            query_start=query_start,
            perm=perm_list,
            inv_perm=inv_perm,
            order_mode=self.order_mode,
        )


def collate_packed_pools(
    pools: Sequence[PackedPool],
    pad_token_id: int,
) -> Dict[str, Any]:
    """Right-pad a batch of `PackedPool` objects into tensors ready for `ScryModel`."""
    bsz = len(pools)
    max_len = max(len(p.input_ids) for p in pools)
    max_k = max(len(p.cand_token_spans) for p in pools)

    input_ids = torch.full((bsz, max_len), int(pad_token_id), dtype=torch.long)
    attention_mask = torch.zeros((bsz, max_len), dtype=torch.long)
    cand_token_mask = torch.zeros((bsz, max_len), dtype=torch.bool)
    token_to_cand = torch.full((bsz, max_len), -1, dtype=torch.long)
    tail_positions = torch.zeros((bsz, 4), dtype=torch.long)
    query_starts = torch.zeros((bsz,), dtype=torch.long)
    cand_valid_mask = torch.zeros((bsz, max_k), dtype=torch.bool)
    cand_spans_batch: List[List[Tuple[int, int]]] = []

    for b, p in enumerate(pools):
        seq_len = len(p.input_ids)
        input_ids[b, :seq_len] = torch.tensor(p.input_ids, dtype=torch.long)
        attention_mask[b, :seq_len] = 1
        tail_positions[b] = torch.tensor(p.tail_positions, dtype=torch.long)
        query_starts[b] = int(p.query_start)

        for k_idx, (s, e) in enumerate(p.cand_token_spans):
            cand_valid_mask[b, k_idx] = True
            if e > s:
                cand_token_mask[b, s:e] = True
                token_to_cand[b, s:e] = k_idx
        cand_spans_batch.append(list(p.cand_token_spans))

    return {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "cand_token_mask": cand_token_mask,
        "token_to_cand": token_to_cand,
        "tail_positions": tail_positions,
        "query_starts": query_starts,
        "cand_spans": cand_spans_batch,
        "cand_valid_mask": cand_valid_mask,
        "order_mode": pools[0].order_mode if pools else "query_prefix_repeat",
    }
