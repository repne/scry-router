"""Exact O(L) tail-attention capture and v2 bidirectional FullAttn masks for Qwen3.5."""

from __future__ import annotations

import types
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
from transformers.models.qwen3_5 import modeling_qwen3_5 as _qwen35_mod
from transformers.models.qwen3_5.modeling_qwen3_5 import (
    Qwen3_5Attention,
    apply_rotary_pos_emb,
    eager_attention_forward,
)

_CPU_FALLBACK_INSTALLED = False


def ensure_qwen35_cpu_fallback() -> None:
    """Route Qwen3.5 GDN/Conv1d ops to reference PyTorch on CPU while preserving CUDA kernels on GPU."""
    global _CPU_FALLBACK_INSTALLED
    if _CPU_FALLBACK_INSTALLED:
        return
    for fn_name in (
        "causal_conv1d_fn",
        "causal_conv1d_update",
        "torch_chunk_gated_delta_rule",
        "torch_recurrent_gated_delta_rule",
    ):
        orig_fn = getattr(_qwen35_mod, fn_name, None)
        if orig_fn is None:
            continue
        ref_fn = orig_fn
        while hasattr(ref_fn, "__wrapped__"):
            ref_fn = ref_fn.__wrapped__
        if ref_fn is orig_fn:
            continue

        def _make_dispatch(
            cuda_fn: Callable[..., Any], cpu_fn: Callable[..., Any]
        ) -> Callable[..., Any]:
            def _dispatch(first_tensor: torch.Tensor, *args: Any, **kwargs: Any) -> Any:
                if isinstance(first_tensor, torch.Tensor) and not first_tensor.is_cuda:
                    return cpu_fn(first_tensor, *args, **kwargs)
                return cuda_fn(first_tensor, *args, **kwargs)

            return _dispatch

        setattr(_qwen35_mod, fn_name, _make_dispatch(orig_fn, ref_fn))
    _CPU_FALLBACK_INSTALLED = True


def get_qwen35_text_backbone(model: nn.Module) -> nn.Module:
    """Resolve the underlying `Qwen3_5TextModel` from CausalLM or ConditionalGeneration wrappers."""
    inner = getattr(model, "model", model)
    if hasattr(inner, "language_model"):
        inner = inner.language_model
    if not hasattr(inner, "layers"):
        raise ValueError(f"Could not locate transformer layers on {type(model).__name__}")
    return inner


def discover_qwen35_full_attn_layers(model: nn.Module) -> List[Tuple[int, Qwen3_5Attention]]:
    """Config-driven discovery of all FullAttn layers in a Qwen3.5 hybrid model (including truncated models)."""
    backbone = get_qwen35_text_backbone(model)
    full_layers: List[Tuple[int, Qwen3_5Attention]] = []
    for idx, layer in enumerate(backbone.layers):
        attn = getattr(layer, "self_attn", None)
        if isinstance(attn, Qwen3_5Attention):
            full_layers.append((idx, attn))
    if not full_layers:
        raise ValueError(
            "No Qwen3_5Attention FullAttn layers found in model "
            "(if using num_layers truncation, ensure num_layers includes at least one FullAttn layer)"
        )
    return full_layers


def compute_tail_attention_from_qk(
    query_states: torch.Tensor,
    key_states: torch.Tensor,
    num_key_value_groups: int,
    scaling: float,
    tail_positions: torch.Tensor,
    attention_mask_2d: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Compute exact `O(L)` post-softmax tail attention `A_tail` in fp32 without KV copying."""
    bsz, h_q, seq_len, head_dim = query_states.shape
    r_len = int(tail_positions.shape[1])

    gather_idx = tail_positions.view(bsz, 1, r_len, 1).expand(bsz, h_q, r_len, head_dim)
    q_tail = torch.gather(query_states, dim=2, index=gather_idx)

    if num_key_value_groups > 1:
        h_kv = int(key_states.shape[1])
        q_grp = q_tail.float().view(bsz, h_kv, int(num_key_value_groups), r_len, head_dim)
        k_grp = key_states.float().unsqueeze(2)
        logits = torch.matmul(q_grp, k_grp.transpose(-2, -1)).reshape(bsz, h_q, r_len, seq_len)
        logits = logits * float(scaling)
    else:
        logits = torch.matmul(q_tail.float(), key_states.float().transpose(-2, -1)) * float(scaling)

    k_abs = torch.arange(seq_len, device=logits.device, dtype=tail_positions.dtype).view(
        1, 1, 1, seq_len
    )
    q_abs = tail_positions.view(bsz, 1, r_len, 1)
    disallowed = k_abs > q_abs

    if attention_mask_2d is not None:
        pad_mask = (attention_mask_2d == 0).view(bsz, 1, 1, seq_len)
        disallowed = disallowed | pad_mask

    logits = logits.masked_fill(disallowed, float("-inf"))
    return F.softmax(logits, dim=-1, dtype=torch.float32)


def renormalize_tail_attention(
    attn_tail_layers: Sequence[torch.Tensor],
    cand_token_mask: torch.Tensor,
    eps: float = 1e-8,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Candidate-span renormalization `r_{m, t}` strictly over candidate tokens `t in I_C`."""
    attn_all = torch.cat(list(attn_tail_layers), dim=1)
    a_qmax_full = attn_all.max(dim=2).values
    mask = cand_token_mask.unsqueeze(1).to(dtype=a_qmax_full.dtype)
    a_cand = a_qmax_full * mask
    denom = a_cand.sum(dim=-1, keepdim=True) + float(eps)
    r = a_cand / denom
    return r, a_cand


def build_cand_bi_4d_mask(
    token_to_cand: torch.Tensor,
    query_starts: torch.Tensor,
    attention_mask_2d: Optional[torch.Tensor] = None,
    as_bool: bool = True,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Scry v2 contiguous 3-zone `M_bi` FullAttn mask `[B, 1, L, L]`.

    Zones per batch row (`q_pre_end` = first candidate token, `query_start` = trailing query start):
      - `[0, q_pre_end)` (query prefix): causal `k <= q`.
      - `[q_pre_end, query_start)` (candidates + inter-candidate separators): bidirectional `k < query_start`.
      - `[query_start, L_valid)` (trailing query + tail sentinels): causal `k <= q`.
    """
    bsz, seq_len = token_to_cand.shape
    device = token_to_cand.device
    pos = torch.arange(seq_len, device=device)
    q_idx = pos.view(1, seq_len, 1)
    k_idx = pos.view(1, 1, seq_len)

    is_cand = token_to_cand >= 0
    has_cand = is_cand.any(dim=1)
    first_cand = torch.argmax(is_cand.to(torch.int64), dim=1)
    q_pre_end = torch.where(has_cand, first_cand, query_starts.to(first_cand.dtype))
    qpe = q_pre_end.view(bsz, 1, 1)
    qst = query_starts.view(bsz, 1, 1).to(qpe.dtype)

    causal = k_idx <= q_idx
    in_cand_zone = (q_idx >= qpe) & (q_idx < qst)
    allowed = torch.where(in_cand_zone, k_idx < qst, causal)

    if attention_mask_2d is not None:
        valid = attention_mask_2d > 0
        vq = valid.view(bsz, seq_len, 1)
        vk = valid.view(bsz, 1, seq_len)
        eye = q_idx == k_idx
        allowed = (allowed & vq & vk) | ((~vq) & eye)

    allowed = allowed.unsqueeze(1)
    if as_bool:
        return allowed
    min_val = torch.finfo(dtype).min
    out = torch.zeros((bsz, 1, seq_len, seq_len), device=device, dtype=dtype)
    return out.masked_fill(~allowed, min_val)


_LEAF_COMPILED_FLEX_ATTN: Optional[Callable[..., Any]] = None


def _get_leaf_compiled_flex_attention() -> Optional[Callable[..., Any]]:
    """Return leaf-only `torch.compile(flex_attention, dynamic=True)` (never compiling GDN layers)."""
    global _LEAF_COMPILED_FLEX_ATTN
    if _LEAF_COMPILED_FLEX_ATTN is not None:
        return _LEAF_COMPILED_FLEX_ATTN
    try:
        from torch.nn.attention.flex_attention import flex_attention

        _LEAF_COMPILED_FLEX_ATTN = torch.compile(flex_attention, dynamic=True)
        return _LEAF_COMPILED_FLEX_ATTN
    except Exception:
        return None


def build_cand_bi_attention_mapping(
    token_to_cand: torch.Tensor,
    query_starts: torch.Tensor,
    attention_mask_2d: Optional[torch.Tensor],
    dtype: torch.dtype,
    attn_implementation: str = "sdpa",
    use_flex: bool = False,
) -> Dict[str, Any]:
    """Construct `{"full_attention": M_bi, "linear_attention": 2D mask}` for Scry v2 `cand_bi_fullattn`."""
    full_mask: Any = None
    seq_len = int(token_to_cand.shape[1])
    if (
        use_flex
        and token_to_cand.is_cuda
        and seq_len >= 128
        and _get_leaf_compiled_flex_attention() is not None
    ):
        try:
            from torch.nn.attention.flex_attention import create_block_mask

            bsz = int(token_to_cand.shape[0])
            is_cand = token_to_cand >= 0
            has_cand = is_cand.any(dim=1)
            first_cand = torch.argmax(is_cand.to(torch.int64), dim=1)
            q_pre_end = torch.where(has_cand, first_cand, query_starts.to(first_cand.dtype))
            qst = query_starts.to(q_pre_end.dtype)
            am2d = attention_mask_2d

            def _bi_mask_mod(
                b: torch.Tensor, h: torch.Tensor, q_idx: torch.Tensor, kv_idx: torch.Tensor
            ):
                qpe_b = q_pre_end[b]
                qst_b = qst[b]
                in_cand = (q_idx >= qpe_b) & (q_idx < qst_b)
                raw = torch.where(in_cand, kv_idx < qst_b, kv_idx <= q_idx)
                if am2d is not None:
                    vq = am2d[b, q_idx] > 0
                    vk = am2d[b, kv_idx] > 0
                    return (raw & vq & vk) | ((~vq) & (q_idx == kv_idx))
                return raw

            full_mask = create_block_mask(
                _bi_mask_mod,
                B=bsz,
                H=None,
                Q_LEN=seq_len,
                KV_LEN=seq_len,
                device=token_to_cand.device,
            )
        except Exception:
            full_mask = None

    if full_mask is None:
        use_bool = str(attn_implementation) == "sdpa"
        full_mask = build_cand_bi_4d_mask(
            token_to_cand=token_to_cand,
            query_starts=query_starts,
            attention_mask_2d=attention_mask_2d,
            as_bool=use_bool,
            dtype=dtype,
        )

    lin_mask = (
        attention_mask_2d
        if (attention_mask_2d is not None and bool((attention_mask_2d == 0).any()))
        else None
    )
    return {"full_attention": full_mask, "linear_attention": lin_mask}


@dataclass
class TailAttentionCollector:
    """Installs `O(L)` tail-attention capture across all Qwen3.5 FullAttn layers.

    Also captures post-norm/post-RoPE `(Q, K)` on selected FullAttn slots for Scry v2 `LinkSetHead`.
    """

    full_layer_indices: List[int]
    num_attention_heads: int
    head_dim: int
    num_key_value_groups: int = 1
    scaling: float = 0.0625
    active: bool = False
    tail_positions: Optional[torch.Tensor] = None
    attention_mask_2d: Optional[torch.Tensor] = None
    captured: List[Optional[torch.Tensor]] = field(default_factory=list)
    capture_qk_slots: Tuple[int, ...] = ()
    captured_qk: Dict[int, Tuple[torch.Tensor, torch.Tensor]] = field(default_factory=dict)
    _orig_forwards: Dict[int, Callable[..., Any]] = field(default_factory=dict, repr=False)
    _modules: Dict[int, Qwen3_5Attention] = field(default_factory=dict, repr=False)

    @property
    def num_full_layers(self) -> int:
        return len(self.full_layer_indices)

    @property
    def total_heads(self) -> int:
        return len(self.full_layer_indices) * self.num_attention_heads

    @classmethod
    def attach(cls, model: nn.Module) -> "TailAttentionCollector":
        full_layers = discover_qwen35_full_attn_layers(model)
        first_attn = full_layers[0][1]
        collector = cls(
            full_layer_indices=[idx for idx, _ in full_layers],
            num_attention_heads=int(first_attn.config.num_attention_heads),
            head_dim=int(first_attn.head_dim),
            num_key_value_groups=int(first_attn.num_key_value_groups),
            scaling=float(first_attn.scaling),
            captured=[None] * len(full_layers),
        )

        for slot_idx, (layer_idx, attn_mod) in enumerate(full_layers):
            collector._modules[layer_idx] = attn_mod
            collector._orig_forwards[layer_idx] = attn_mod.forward
            attn_mod.forward = types.MethodType(
                cls._make_wrapped_forward(collector, slot_idx),
                attn_mod,
            )
        return collector

    @staticmethod
    def _make_wrapped_forward(
        collector: "TailAttentionCollector", slot_idx: int
    ) -> Callable[..., Any]:
        def _wrapped_forward(
            self_attn: Qwen3_5Attention,
            hidden_states: torch.Tensor,
            position_embeddings: Tuple[torch.Tensor, torch.Tensor],
            attention_mask: Optional[torch.Tensor],
            cache: Any = None,
            **kwargs: Any,
        ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
            input_shape = hidden_states.shape[:-1]
            hidden_shape = (*input_shape, -1, self_attn.head_dim)

            query_states, gate = torch.chunk(
                self_attn.q_proj(hidden_states).view(*input_shape, -1, self_attn.head_dim * 2),
                2,
                dim=-1,
            )
            gate = gate.reshape(*input_shape, -1)

            query_states = self_attn.q_norm(query_states.view(hidden_shape)).transpose(1, 2)
            key_states = self_attn.k_norm(
                self_attn.k_proj(hidden_states).view(hidden_shape)
            ).transpose(1, 2)
            value_states = self_attn.v_proj(hidden_states).view(hidden_shape).transpose(1, 2)

            cos, sin = position_embeddings
            query_states, key_states = apply_rotary_pos_emb(query_states, key_states, cos, sin)

            if cache is None and "past_key_values" in kwargs:
                cache = kwargs.pop("past_key_values")
            if cache is not None:
                key_states, value_states = cache.update(
                    key_states, value_states, self_attn.layer_idx, kwargs=kwargs
                )

            if collector.active and collector.tail_positions is not None:
                collector.captured[slot_idx] = compute_tail_attention_from_qk(
                    query_states=query_states,
                    key_states=key_states,
                    num_key_value_groups=self_attn.num_key_value_groups,
                    scaling=self_attn.scaling,
                    tail_positions=collector.tail_positions,
                    attention_mask_2d=collector.attention_mask_2d,
                )
                if slot_idx in collector.capture_qk_slots:
                    collector.captured_qk[slot_idx] = (query_states, key_states)

            if type(attention_mask).__name__ == "BlockMask":
                flex_fn = _get_leaf_compiled_flex_attention()
                if flex_fn is None:
                    raise RuntimeError(
                        "BlockMask passed to FullAttn but torch.nn.attention.flex_attention is unavailable"
                    )
                attn_out_4d = flex_fn(
                    query_states,
                    key_states,
                    value_states,
                    block_mask=attention_mask,
                    scale=self_attn.scaling,
                    enable_gqa=(self_attn.num_key_value_groups > 1),
                )
                attn_output = attn_out_4d.transpose(1, 2)
                attn_weights = None
            else:
                attention_interface: Callable[..., Any] = ALL_ATTENTION_FUNCTIONS.get_interface(
                    self_attn.config._attn_implementation, eager_attention_forward
                )
                attn_output, attn_weights = attention_interface(
                    self_attn,
                    query_states,
                    key_states,
                    value_states,
                    attention_mask,
                    dropout=0.0,
                    scaling=self_attn.scaling,
                    **kwargs,
                )

            attn_output = attn_output.reshape(*input_shape, -1).contiguous()
            attn_output = attn_output * torch.sigmoid(gate)
            attn_output = self_attn.o_proj(attn_output)
            return attn_output, attn_weights

        return _wrapped_forward

    def begin(
        self,
        tail_positions: torch.Tensor,
        attention_mask_2d: Optional[torch.Tensor] = None,
    ) -> None:
        self.tail_positions = tail_positions
        self.attention_mask_2d = attention_mask_2d
        self.captured = [None] * len(self.full_layer_indices)
        self.captured_qk = {}
        self.active = True

    def pop_captured_qk(self) -> List[Tuple[torch.Tensor, torch.Tensor]]:
        out: List[Tuple[torch.Tensor, torch.Tensor]] = []
        for slot in self.capture_qk_slots:
            if slot not in self.captured_qk:
                raise RuntimeError(
                    f"FullAttn slot {slot} did not record (Q, K) for Head-1B link features"
                )
            out.append(self.captured_qk[slot])
        self.captured_qk = {}
        return out

    def finish(self) -> List[torch.Tensor]:
        self.active = False
        self.tail_positions = None
        self.attention_mask_2d = None
        out: List[torch.Tensor] = []
        for idx, t in zip(self.full_layer_indices, self.captured):
            if t is None:
                raise RuntimeError(f"FullAttn layer {idx} did not record tail attention")
            out.append(t)
        self.captured = [None] * len(self.full_layer_indices)
        return out

    def detach(self) -> None:
        self.active = False
        for layer_idx, orig_fn in self._orig_forwards.items():
            self._modules[layer_idx].forward = orig_fn
        self._orig_forwards.clear()
        self._modules.clear()
