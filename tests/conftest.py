"""Shared CPU test fixtures: tiny exact-architecture Qwen3.5 hybrid models and synthetic pools."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
from safetensors.torch import save_file
from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5TextConfig
from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5ForCausalLM

from scry_router.config import ScryConfig
from scry_router.model import ScryModel
from scry_router.quantization import (
    QUANT_FORMAT_VERSION,
    PackedInt4Embedding,
    PackedInt4Linear,
    PackedInt8Linear,
)
from scry_router.tokens import resolve_sentinel_ids_for_vocab


class MockOffsetTokenizer:
    """Fast deterministic word-level tokenizer with `offset_mapping` for CPU tests."""

    def __init__(self, vocab_size: int = 256) -> None:
        self.vocab_size = int(vocab_size)
        self.pad_token_id = 0
        self.eos_token_id = 1
        self.added_tokens_decoder: Dict[int, str] = {}
        self._word_to_id: Dict[str, int] = {}

    def _tok_id(self, word: str) -> int:
        low = word.lower()
        if low not in self._word_to_id:
            h = sum((i + 1) * ord(ch) for i, ch in enumerate(low))
            self._word_to_id[low] = 2 + (h % (self.vocab_size - 10))
        return self._word_to_id[low]

    def encode(self, text: str, add_special_tokens: bool = False) -> List[int]:
        del add_special_tokens
        return [self._tok_id(m.group(0)) for m in re.finditer(r"\S+", text)]

    def __call__(
        self,
        text: str,
        add_special_tokens: bool = False,
        return_offsets_mapping: bool = False,
        truncation: bool = False,
        max_length: Optional[int] = None,
    ) -> Dict[str, Any]:
        del add_special_tokens
        ids: List[int] = []
        offsets: List[Tuple[int, int]] = []
        for m in re.finditer(r"\S+", text):
            ids.append(self._tok_id(m.group(0)))
            offsets.append((m.start(), m.end()))
        if truncation and max_length is not None:
            ids = ids[:max_length]
            offsets = offsets[:max_length]
        out: Dict[str, Any] = {"input_ids": ids}
        if return_offsets_mapping:
            out["offset_mapping"] = offsets
        return out


def make_tiny_qwen35_lm(
    num_hidden_layers: int = 12,
    full_attn_every: int = 4,
    hidden_size: int = 32,
    intermediate_size: int = 64,
    num_attention_heads: int = 4,
    num_key_value_heads: int = 2,
    head_dim: int = 16,
    vocab_size: int = 256,
    attn_implementation: str = "sdpa",
    seed: int = 7,
) -> Qwen3_5ForCausalLM:
    """Build a small exact-architecture `Qwen3_5ForCausalLM` (GDN + FullAttn hybrid)."""
    torch.manual_seed(seed)
    layer_types = [
        "full_attention" if ((i + 1) % full_attn_every == 0) else "linear_attention"
        for i in range(num_hidden_layers)
    ]
    cfg = Qwen3_5TextConfig(
        vocab_size=vocab_size,
        hidden_size=hidden_size,
        intermediate_size=intermediate_size,
        num_hidden_layers=num_hidden_layers,
        num_attention_heads=num_attention_heads,
        num_key_value_heads=num_key_value_heads,
        head_dim=head_dim,
        linear_conv_kernel_dim=4,
        linear_key_head_dim=8,
        linear_value_head_dim=8,
        linear_num_key_heads=2,
        linear_num_value_heads=4,
        layer_types=layer_types,
        tie_word_embeddings=True,
        attn_output_gate=True,
        rope_parameters={
            "mrope_interleaved": True,
            "mrope_section": [1, 1, 0],
            "rope_type": "default",
            "rope_theta": 10000.0,
            "partial_rotary_factor": 0.25,
        },
    )
    cfg._attn_implementation = attn_implementation
    lm = Qwen3_5ForCausalLM(cfg)
    lm.eval()
    return lm


def make_tiny_scry_model(
    version: str = "v2",
    *,
    num_hidden_layers: int = 12,
    hidden_size: int = 32,
    intermediate_size: int = 64,
    vocab_size: int = 256,
    seed: int = 13,
) -> ScryModel:
    """Build a tiny Scry v1 or v2 `ScryModel` for fast CPU tests."""
    tok = MockOffsetTokenizer(vocab_size=vocab_size)
    lm = make_tiny_qwen35_lm(
        num_hidden_layers=num_hidden_layers,
        full_attn_every=4,
        hidden_size=hidden_size,
        intermediate_size=intermediate_size,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        vocab_size=vocab_size,
        attn_implementation="sdpa",
        seed=seed,
    )
    sids = resolve_sentinel_ids_for_vocab(vocab_size)
    if version == "v1":
        cfg = ScryConfig.v1(
            model_id="tiny-qwen35-v1",
            order_mode="query_prefix_repeat",
            sentinel_ids=sids,
        )
    elif version == "v2":
        cfg = ScryConfig.v2(
            model_id="tiny-qwen35-v2",
            sentinel_ids=sids,
            set_d_model=32,
            set_n_heads=4,
            set_n_layers=2,
        )
    else:
        raise ValueError(f"Unknown version={version!r}")
    return ScryModel(lm, tok, cfg)


def write_test_bf16_checkpoint(model: ScryModel, save_dir: Path) -> Path:
    """Test-only helper persisting a tiny BF16/FP32 Scry checkpoint to disk."""
    save_dir.mkdir(parents=True, exist_ok=True)
    (save_dir / "scry_config.json").write_text(
        json.dumps(model.config.to_dict(), indent=2), encoding="utf-8"
    )
    model.lm.save_pretrained(save_dir / "backbone")
    torch.save(model.heads.state_dict(), save_dir / "scry_heads.pt")
    if model.set_head is not None:
        torch.save(model.set_head.state_dict(), save_dir / "scry_set_head.pt")
    return save_dir


def write_test_packed_checkpoint(model: ScryModel, save_dir: Path, group_size: int = 16) -> Path:
    """Test-only helper persisting a tiny `scry_int4_asym_v1` packed checkpoint to disk."""
    save_dir.mkdir(parents=True, exist_ok=True)
    (save_dir / "backbone_config").mkdir(parents=True, exist_ok=True)
    model.lm.config.save_pretrained(save_dir / "backbone_config")
    (save_dir / "scry_config.json").write_text(
        json.dumps(model.config.to_dict(), indent=2), encoding="utf-8"
    )
    torch.save(model.heads.state_dict(), save_dir / "scry_heads.pt")
    if model.set_head is not None:
        torch.save(model.set_head.state_dict(), save_dir / "scry_set_head.pt")

    # Pack a subset of layers into PackedInt4Linear, PackedInt8Linear, and PackedInt4Embedding.
    backbone = model.backbone
    bb_state: Dict[str, torch.Tensor] = {}
    module_specs: Dict[str, Dict[str, Any]] = {}

    def _pack_u4(w: torch.Tensor, g: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        o, i = w.shape
        ng = i // g
        wg = w.float().view(o, ng, g)
        lo = wg.amin(dim=-1)
        hi = wg.amax(dim=-1)
        sc = ((hi - lo) / 15.0).clamp(min=1e-8).to(torch.bfloat16)
        zr = lo.to(torch.bfloat16)
        q = torch.round((wg - zr.float().unsqueeze(-1)) / sc.float().clamp(min=1e-8).unsqueeze(-1)).clamp(0, 15).to(torch.uint8)
        qw = q[:, :, : g // 2] | (q[:, :, g // 2 :] << 4)
        return qw, sc, zr

    skip_prefixes: List[str] = []
    # Pack embed_tokens
    emb: nn.Embedding = backbone.embed_tokens
    qw_e, sc_e, zr_e = _pack_u4(emb.weight.data, group_size)
    sids = list(model.config.sentinel_ids)
    bb_state["embed_tokens.qweight"] = qw_e.cpu().contiguous()
    bb_state["embed_tokens.scales"] = sc_e.cpu().contiguous()
    bb_state["embed_tokens.zeros"] = zr_e.cpu().contiguous()
    bb_state["embed_tokens.sentinel_ids"] = torch.tensor(sids, dtype=torch.long)
    bb_state["embed_tokens.sentinel_weights"] = emb.weight.data[sids].to(torch.bfloat16).cpu().contiguous()
    module_specs["embed_tokens"] = {
        "type": "PackedInt4Embedding",
        "num_embeddings": int(emb.num_embeddings),
        "embedding_dim": int(emb.embedding_dim),
        "group_size": int(group_size),
        "padding_idx": emb.padding_idx,
        "sentinel_ids": sids,
    }
    skip_prefixes.append("embed_tokens.")

    for mname, mod in backbone.named_modules():
        if not isinstance(mod, nn.Linear):
            continue
        if "mlp.gate_proj" in mname or "mlp.up_proj" in mname or "mlp.down_proj" in mname:
            qw, sc, zr = _pack_u4(mod.weight.data, group_size)
            bb_state[f"{mname}.qweight"] = qw.cpu().contiguous()
            bb_state[f"{mname}.scales"] = sc.cpu().contiguous()
            bb_state[f"{mname}.zeros"] = zr.cpu().contiguous()
            module_specs[mname] = {
                "type": "PackedInt4Linear",
                "in_features": int(mod.in_features),
                "out_features": int(mod.out_features),
                "group_size": int(group_size),
                "has_bias": False,
            }
            skip_prefixes.append(f"{mname}.")
        elif "self_attn.v_proj" in mname or "self_attn.o_proj" in mname:
            w = mod.weight.data.float()
            sc8 = (w.abs().amax(dim=-1) / 127.0).clamp(min=1e-8).to(torch.bfloat16)
            qw8 = torch.round(w / sc8.float().clamp(min=1e-8).unsqueeze(-1)).clamp(-127, 127).to(torch.int8)
            bb_state[f"{mname}.qweight"] = qw8.cpu().contiguous()
            bb_state[f"{mname}.scales"] = sc8.cpu().contiguous()
            module_specs[mname] = {
                "type": "PackedInt8Linear",
                "in_features": int(mod.in_features),
                "out_features": int(mod.out_features),
                "has_bias": False,
            }
            skip_prefixes.append(f"{mname}.")

    for k, v in backbone.state_dict().items():
        if any(k.startswith(p) for p in skip_prefixes):
            continue
        if v.is_floating_point() and "A_log" not in k and "inv_freq" not in k:
            bb_state[k] = v.detach().to(torch.bfloat16).cpu().contiguous()
        else:
            bb_state[k] = v.detach().cpu().contiguous()

    weights_path = save_dir / "quantized_backbone.safetensors"
    save_file(bb_state, str(weights_path))
    qcfg = {
        "format": QUANT_FORMAT_VERSION,
        "weights_file": weights_path.name,
        "weights_mb": round(weights_path.stat().st_size / (1024.0 * 1024.0), 3),
        "module_specs": module_specs,
    }
    (save_dir / "quant_config.json").write_text(json.dumps(qcfg, indent=2), encoding="utf-8")
    return save_dir


def make_sample_candidates(k: int = 10) -> List[str]:
    passages = [
        "Doc0: The film Inception was directed by Christopher Nolan in 2010.",
        "Doc1: Christopher Nolan was born in Westminster, London, England.",
        "Doc2: Westminster is a central borough in Greater London along the River Thames.",
    ]
    for i in range(3, k):
        passages.append(f"Doc{i}: Unrelated distractor paragraph {i} discussing astronomy and botany.")
    return passages[:k]
