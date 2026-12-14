"""Dependency-free Packed INT4 / Mixed W4W8 runtime loader for Scry v2 & v2.1 (`scry_int4_asym_v1`)."""

from __future__ import annotations

import json
import math
import re
from pathlib import Path
from typing import Any, Dict, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from scry_router.config import ScryConfig

QUANT_FORMAT_VERSION = "scry_int4_asym_v1"
DEFAULT_INT4_GROUP_SIZE = 32
DEFAULT_EMBED_GROUP_SIZE = 64

_TRITON_AVAILABLE = False
try:
    import triton
    import triton.language as tl

    @triton.jit
    def _unpack_int4_asym_kernel(
        qweight_ptr,
        scales_ptr,
        zeros_ptr,
        out_ptr,
        n_groups,
        half_g: tl.constexpr,
        BLOCK_GROUPS: tl.constexpr,
    ):
        pid = tl.program_id(0)
        g_offsets = pid * BLOCK_GROUPS + tl.arange(0, BLOCK_GROUPS)
        g_mask = g_offsets < n_groups

        sc = tl.load(scales_ptr + g_offsets, mask=g_mask, other=0.0).to(tl.float32)
        zr = tl.load(zeros_ptr + g_offsets, mask=g_mask, other=0.0).to(tl.float32)

        k_offsets = tl.arange(0, half_g)
        qw_idx = g_offsets[:, None] * half_g + k_offsets[None, :]
        packed = tl.load(qweight_ptr + qw_idx, mask=g_mask[:, None], other=0).to(tl.uint8)

        lo = (packed & 0x0F).to(tl.float32) * sc[:, None] + zr[:, None]
        hi = ((packed >> 4) & 0x0F).to(tl.float32) * sc[:, None] + zr[:, None]

        out_base = g_offsets[:, None] * (2 * half_g)
        tl.store(out_ptr + out_base + k_offsets[None, :], lo.to(tl.bfloat16), mask=g_mask[:, None])
        tl.store(
            out_ptr + out_base + half_g + k_offsets[None, :],
            hi.to(tl.bfloat16),
            mask=g_mask[:, None],
        )

    _TRITON_AVAILABLE = True
except Exception:
    _TRITON_AVAILABLE = False


def _choose_effective_group_size(in_features: int, requested_group_size: int) -> int:
    g = int(requested_group_size)
    if g < 2 or g % 2 != 0:
        raise ValueError(f"group_size must be an even integer >= 2, got {requested_group_size}")
    if in_features % g == 0:
        return g
    gcd_val = math.gcd(int(in_features), g)
    if gcd_val >= 2 and gcd_val % 2 == 0:
        return gcd_val
    if in_features >= 2 and in_features % 2 == 0:
        return int(in_features)
    raise ValueError(
        f"in_features={in_features} must be even for packed INT4 (requested group_size={g})"
    )


def dequantize_int4_asym(
    qweight: torch.Tensor,
    scales: torch.Tensor,
    zeros: torch.Tensor,
    out_dtype: torch.dtype = torch.bfloat16,
    use_triton: bool = True,
) -> torch.Tensor:
    """Dequantize packed `uint8 [O, G, g//2]` + `scales/zeros [O, G]` -> `[O, G * g]`."""
    out_features, n_groups, half_g = (
        int(qweight.shape[0]),
        int(qweight.shape[1]),
        int(qweight.shape[2]),
    )
    in_features = n_groups * (2 * half_g)

    if (
        use_triton
        and _TRITON_AVAILABLE
        and qweight.is_cuda
        and out_dtype == torch.bfloat16
        and half_g in (8, 16, 32, 64, 128)
        and qweight.is_contiguous()
        and scales.is_contiguous()
        and zeros.is_contiguous()
    ):
        total_groups = out_features * n_groups
        out = torch.empty((out_features, in_features), dtype=torch.bfloat16, device=qweight.device)
        block_groups = 128
        grid = ((total_groups + block_groups - 1) // block_groups,)
        with torch.cuda.device(qweight.device):
            _unpack_int4_asym_kernel[grid](
                qweight,
                scales,
                zeros,
                out,
                total_groups,
                half_g=half_g,
                BLOCK_GROUPS=block_groups,
            )
        return out

    lo = (qweight & 0x0F).to(out_dtype)
    hi = ((qweight >> 4) & 0x0F).to(out_dtype)
    sc = scales.to(out_dtype).unsqueeze(-1)
    zr = zeros.to(out_dtype).unsqueeze(-1)
    return (torch.cat([lo, hi], dim=-1) * sc + zr).reshape(out_features, in_features)


class PackedInt4Linear(nn.Module):
    """Drop-in replacement for `nn.Linear` storing packed asymmetric INT4 weights."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        group_size: int = DEFAULT_INT4_GROUP_SIZE,
        has_bias: bool = False,
    ) -> None:
        super().__init__()
        self.in_features = int(in_features)
        self.out_features = int(out_features)
        self.group_size = _choose_effective_group_size(self.in_features, int(group_size))
        self.n_groups = self.in_features // self.group_size
        self.half_g = self.group_size // 2

        self.register_buffer(
            "qweight",
            torch.zeros((self.out_features, self.n_groups, self.half_g), dtype=torch.uint8),
        )
        self.register_buffer(
            "scales",
            torch.ones((self.out_features, self.n_groups), dtype=torch.bfloat16),
        )
        self.register_buffer(
            "zeros",
            torch.zeros((self.out_features, self.n_groups), dtype=torch.bfloat16),
        )
        if has_bias:
            self.register_buffer("bias", torch.zeros((self.out_features,), dtype=torch.bfloat16))
        else:
            self.register_buffer("bias", None)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = dequantize_int4_asym(self.qweight, self.scales, self.zeros, out_dtype=x.dtype)
        b = self.bias.to(dtype=x.dtype) if self.bias is not None else None
        return F.linear(x, w, b)


class PackedInt8Linear(nn.Module):
    """Per-output-channel symmetric INT8 (`[-127, 127]`) linear layer."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        has_bias: bool = False,
    ) -> None:
        super().__init__()
        self.in_features = int(in_features)
        self.out_features = int(out_features)
        self.register_buffer(
            "qweight",
            torch.zeros((self.out_features, self.in_features), dtype=torch.int8),
        )
        self.register_buffer(
            "scales",
            torch.ones((self.out_features,), dtype=torch.bfloat16),
        )
        if has_bias:
            self.register_buffer("bias", torch.zeros((self.out_features,), dtype=torch.bfloat16))
        else:
            self.register_buffer("bias", None)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = self.qweight.to(dtype=x.dtype) * self.scales.to(dtype=x.dtype).unsqueeze(-1)
        b = self.bias.to(dtype=x.dtype) if self.bias is not None else None
        return F.linear(x, w, b)


class PackedInt4Embedding(nn.Module):
    """Row-wise packed INT4 `nn.Embedding` with bit-exact BF16 overrides for sentinel read tokens."""

    def __init__(
        self,
        num_embeddings: int,
        embedding_dim: int,
        group_size: int = DEFAULT_EMBED_GROUP_SIZE,
        padding_idx: Optional[int] = None,
        sentinel_ids: Sequence[int] = (),
    ) -> None:
        super().__init__()
        self.num_embeddings = int(num_embeddings)
        self.embedding_dim = int(embedding_dim)
        self.padding_idx = padding_idx
        self.group_size = _choose_effective_group_size(self.embedding_dim, int(group_size))
        self.n_groups = self.embedding_dim // self.group_size
        self.half_g = self.group_size // 2

        self.register_buffer(
            "qweight",
            torch.zeros((self.num_embeddings, self.n_groups, self.half_g), dtype=torch.uint8),
        )
        self.register_buffer(
            "scales",
            torch.ones((self.num_embeddings, self.n_groups), dtype=torch.bfloat16),
        )
        self.register_buffer(
            "zeros",
            torch.zeros((self.num_embeddings, self.n_groups), dtype=torch.bfloat16),
        )
        s_ids = [int(i) for i in sentinel_ids]
        self.register_buffer("sentinel_ids", torch.tensor(s_ids, dtype=torch.long))
        self.register_buffer(
            "sentinel_weights",
            torch.zeros((len(s_ids), self.embedding_dim), dtype=torch.bfloat16),
        )

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        orig_shape = input_ids.shape
        flat = input_ids.reshape(-1)
        if flat.numel() == 0:
            return self.scales.new_empty((*orig_shape, self.embedding_dim))
        qw_sel = self.qweight.index_select(0, flat)
        sc_sel = self.scales.index_select(0, flat)
        zr_sel = self.zeros.index_select(0, flat)
        out = dequantize_int4_asym(
            qw_sel, sc_sel, zr_sel, out_dtype=self.scales.dtype, use_triton=False
        )
        if self.sentinel_ids.numel() > 0:
            eq = flat.unsqueeze(-1) == self.sentinel_ids.unsqueeze(0)
            hit = eq.any(dim=-1)
            s_idx = eq.to(torch.int64).argmax(dim=-1)
            s_emb = self.sentinel_weights.index_select(0, s_idx).to(dtype=out.dtype)
            out = torch.where(hit.unsqueeze(-1), s_emb, out)
        return out.view(*orig_shape, self.embedding_dim)


def _set_submodule(root: nn.Module, dotted_name: str, new_module: nn.Module) -> None:
    parts = dotted_name.split(".")
    parent = root
    for p in parts[:-1]:
        parent = getattr(parent, p)
    setattr(parent, parts[-1], new_module)


def _layer_idx_from_key(key: str) -> Optional[int]:
    m = re.match(r"layers\.(\d+)\.", key)
    return int(m.group(1)) if m is not None else None


def compute_module_storage_bytes(module: nn.Module) -> Dict[str, Any]:
    """Measure deduplicated byte footprint of all parameters and buffers in `module`."""
    seen_ptrs: set[Tuple[int, int]] = set()
    param_bytes = 0
    buffer_bytes = 0
    quant_bytes = 0
    unquant_bytes = 0

    for _name, p in module.named_parameters():
        key = (p.data_ptr(), p.numel() * p.element_size())
        if key in seen_ptrs:
            continue
        seen_ptrs.add(key)
        nbytes = int(p.numel() * p.element_size())
        param_bytes += nbytes
        unquant_bytes += nbytes

    for name, b in module.named_buffers():
        if b is None:
            continue
        key = (b.data_ptr(), b.numel() * b.element_size())
        if key in seen_ptrs:
            continue
        seen_ptrs.add(key)
        nbytes = int(b.numel() * b.element_size())
        buffer_bytes += nbytes
        if name.endswith((".qweight", ".scales", ".zeros")):
            quant_bytes += nbytes
        else:
            unquant_bytes += nbytes

    total = param_bytes + buffer_bytes
    return {
        "total_bytes": total,
        "total_mb": round(total / (1024.0 * 1024.0), 3),
        "param_bytes": param_bytes,
        "buffer_bytes": buffer_bytes,
        "quant_buffer_mb": round(quant_bytes / (1024.0 * 1024.0), 3),
        "unquant_mb": round(unquant_bytes / (1024.0 * 1024.0), 3),
    }


def is_quantized_checkpoint_dir(ckpt_dir: str | Path) -> bool:
    """Return True if `ckpt_dir` contains a packed `quant_config.json` and its weights file."""
    cdir = Path(ckpt_dir)
    qcfg_path = cdir / "quant_config.json"
    if not qcfg_path.is_file():
        return False
    try:
        qcfg = json.loads(qcfg_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return False
    weights_file = str(qcfg.get("weights_file") or "quantized_backbone.safetensors")
    return (cdir / weights_file).is_file()


def _truncate_hf_text_config(hf_cfg: Any, num_layers: int) -> None:
    """Truncate `num_hidden_layers` and `layer_types` on a Qwen3.5 HF config before instantiation."""
    tcfg = getattr(hf_cfg, "text_config", None) or hf_cfg
    orig_n = int(tcfg.num_hidden_layers)
    n_l = int(num_layers)
    if not (1 <= n_l <= orig_n):
        raise ValueError(f"num_layers={n_l} out of valid range [1, {orig_n}]")
    tcfg.num_hidden_layers = n_l
    if getattr(tcfg, "layer_types", None) is not None:
        tcfg.layer_types = list(tcfg.layer_types)[:n_l]


def load_quantized_checkpoint(
    ckpt_dir: str | Path,
    device: Optional[torch.device | str] = None,
    dtype: Optional[torch.dtype] = None,
    tokenizer: Optional[Any] = None,
    local_files_only: bool = True,
    num_layers: Optional[int] = None,
    use_set_head: Optional[bool] = None,
) -> Any:
    """Load a packed INT4 / Mixed W4W8 `ScryModel` (v2, v2.1, or layer-truncated) via zero-BF16 `meta` skeleton."""
    from safetensors.torch import load_file
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

    from scry_router.attention import get_qwen35_text_backbone
    from scry_router.heads import load_scry_heads_state
    from scry_router.model import ScryModel
    from scry_router.set_head import load_set_head_state

    cdir = Path(ckpt_dir)
    qcfg = json.loads((cdir / "quant_config.json").read_text(encoding="utf-8"))
    if qcfg.get("format") != QUANT_FORMAT_VERSION:
        raise ValueError(
            f"Unsupported INT4 format {qcfg.get('format')!r} in {cdir} "
            f"(expected {QUANT_FORMAT_VERSION!r})"
        )

    raw_cfg = json.loads((cdir / "scry_config.json").read_text(encoding="utf-8"))
    cfg = ScryConfig.from_dict(raw_cfg)
    if use_set_head is not None:
        cfg.use_set_head = bool(use_set_head)

    if tokenizer is None:
        tok_path = cdir / "tokenizer" if (cdir / "tokenizer").is_dir() else cfg.model_id
        tokenizer = AutoTokenizer.from_pretrained(
            str(tok_path), trust_remote_code=True, local_files_only=local_files_only
        )
        if tokenizer.pad_token_id is None:
            tokenizer.pad_token = tokenizer.eos_token

    hf_cfg = AutoConfig.from_pretrained(
        str(cdir / "backbone_config"), trust_remote_code=True, local_files_only=True
    )
    if num_layers is not None:
        _truncate_hf_text_config(hf_cfg, int(num_layers))

    attn_impl = cfg.attn_implementation
    if cfg.order_mode == "cand_bi_fullattn" and attn_impl == "flash_attention_2":
        attn_impl = "sdpa"
    hf_cfg._attn_implementation = attn_impl
    if hasattr(hf_cfg, "text_config") and hf_cfg.text_config is not None:
        hf_cfg.text_config._attn_implementation = attn_impl

    with torch.device("meta"):
        lm = AutoModelForCausalLM.from_config(hf_cfg, trust_remote_code=True)
    if hasattr(lm, "lm_head"):
        lm.lm_head = nn.Identity()

    backbone = get_qwen35_text_backbone(lm)
    n_active_layers = len(backbone.layers)
    module_specs: Dict[str, Dict[str, Any]] = qcfg["module_specs"]
    for mod_name, spec in module_specs.items():
        l_idx = _layer_idx_from_key(mod_name)
        if l_idx is not None and l_idx >= n_active_layers:
            continue
        if spec["type"] == "PackedInt4Linear":
            q_mod: nn.Module = PackedInt4Linear(
                in_features=int(spec["in_features"]),
                out_features=int(spec["out_features"]),
                group_size=int(spec["group_size"]),
                has_bias=bool(spec["has_bias"]),
            )
        elif spec["type"] == "PackedInt8Linear":
            q_mod = PackedInt8Linear(
                in_features=int(spec["in_features"]),
                out_features=int(spec["out_features"]),
                has_bias=bool(spec["has_bias"]),
            )
        elif spec["type"] == "PackedInt4Embedding":
            q_mod = PackedInt4Embedding(
                num_embeddings=int(spec["num_embeddings"]),
                embedding_dim=int(spec["embedding_dim"]),
                group_size=int(spec["group_size"]),
                padding_idx=spec.get("padding_idx"),
                sentinel_ids=spec.get("sentinel_ids") or (),
            )
        else:
            raise ValueError(f"Unknown quantized module type {spec['type']!r} for {mod_name}")
        _set_submodule(backbone, mod_name, q_mod)

    lm.to_empty(device="cpu")

    state_dict = load_file(str(cdir / qcfg["weights_file"]), device="cpu")
    if num_layers is not None:
        state_dict = {
            k: v
            for k, v in state_dict.items()
            if (_layer_idx_from_key(k) is None or _layer_idx_from_key(k) < n_active_layers)
        }
    missing, unexpected = backbone.load_state_dict(state_dict, strict=False, assign=True)
    real_missing = [k for k in missing if "inv_freq" not in k]
    if real_missing or unexpected:
        raise RuntimeError(
            f"INT4 state_dict mismatch loading {cdir}: missing={real_missing}, unexpected={unexpected}"
        )

    is_cuda_dev = device is not None and torch.device(str(device)).type == "cuda"
    eff_dtype = dtype if dtype is not None else (torch.bfloat16 if is_cuda_dev else torch.float32)
    if eff_dtype != torch.bfloat16:
        lm = lm.to(dtype=eff_dtype)

    # Re-initialize non-persistent fp32 RoPE buffers after any dtype cast so float16 never
    # downcasts `inv_freq` / `original_inv_freq`.
    for mod in backbone.modules():
        if hasattr(mod, "inv_freq") and hasattr(mod, "config"):
            fresh_rope = type(mod)(mod.config)
            mod.register_buffer("inv_freq", fresh_rope.inv_freq.detach().clone(), persistent=False)
            if hasattr(mod, "original_inv_freq") and hasattr(fresh_rope, "original_inv_freq"):
                mod.register_buffer(
                    "original_inv_freq",
                    fresh_rope.original_inv_freq.detach().clone(),
                    persistent=False,
                )
            if hasattr(mod, "attention_scaling") and hasattr(fresh_rope, "attention_scaling"):
                mod.attention_scaling = fresh_rope.attention_scaling

    model = ScryModel(lm, tokenizer, cfg)
    heads_state = torch.load(cdir / "scry_heads.pt", map_location="cpu", weights_only=True)
    load_scry_heads_state(model.heads, heads_state, source_desc=str(cdir))

    set_head_p = cdir / "scry_set_head.pt"
    if model.set_head is not None:
        if not set_head_p.is_file():
            raise FileNotFoundError(
                f"Checkpoint {cdir} has use_set_head=True but 'scry_set_head.pt' is missing. "
                "Pass use_set_head=False to load in Head-1A-only mode."
            )
        sh_state = torch.load(set_head_p, map_location="cpu", weights_only=True)
        load_set_head_state(model.set_head, sh_state, source_desc=str(cdir))

    model.calibration_profiles = ScryModel._load_calibration_profiles_json(cdir)

    if device is not None:
        model = model.to(torch.device(str(device)))
    model.eval()
    return model
