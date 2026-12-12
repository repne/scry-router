"""Configuration dataclasses and runtime constants for Scry v1 & v2."""

from __future__ import annotations

from dataclasses import asdict, dataclass, fields
import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

# 4 unused high vocab IDs strictly inside 248058..248319 (above Qwen3.5's
# highest existing added token 248076 '<|audio_pad|>') on both 0.8B and 4B.
SENTINEL_NAMES: Tuple[str, ...] = (
    "<read_rank>",
    "<read_hop>",
    "<read_suff>",
    "<read_span>",
)
SENTINEL_IDS: Dict[str, int] = {
    "<read_rank>": 248300,
    "<read_hop>": 248301,
    "<read_suff>": 248302,
    "<read_span>": 248303,
}
SENTINEL_ID_LIST: Tuple[int, ...] = tuple(SENTINEL_IDS[name] for name in SENTINEL_NAMES)

# Index of each sentinel within the 4-token tail window.
TAIL_IDX_RANK = 0
TAIL_IDX_HOP = 1
TAIL_IDX_SUFF = 2
TAIL_IDX_SPAN = 3

VALID_ORDER_MODES: Tuple[str, ...] = (
    "standard",
    "query_prefix_repeat",
    "cand_bi_fullattn",
)
QUERY_PREFIX_ORDER_MODES: Tuple[str, ...] = ("query_prefix_repeat", "cand_bi_fullattn")
VALID_BRIDGE_ANCHOR_MODES: Tuple[str, ...] = ("dynamic", "top4")

VALID_ROUTER_MODES: Tuple[str, ...] = ("fast", "order_invariant")
VALID_QUANTIZATIONS: Tuple[str, ...] = ("auto", "none", "int4")
VALID_OPERATING_POINTS: Tuple[str, ...] = ("id_tau_stop", "bayes_prior_pi025", "always_escalate")
VALID_SELECTION_POLICIES: Tuple[str, ...] = (
    "auto",
    "head1a_dynamic",
    "head1b_f1",
    "head1b_f2",
    "head1b_map",
    "head1b_fixed_k",
    "top_k",
)
VALID_CALIBRATION_PROFILES: Tuple[str, ...] = (
    "default",
    "mixed_1hop",
    "single_hop",
)

# Temporary runtime workaround floors for Head-1B `set_card_bias[0]` (|S|=1).
# Shipped v2 checkpoints were calibrated strictly on multi-hop `musique_dev_tune`
# (0 1-hop examples), clamping `set_card_bias[0]` to -6.0.
MIXED_1HOP_SINGLETON_BIAS_FLOOR: float = -0.92901
SINGLE_HOP_SINGLETON_BIAS_FLOOR: float = 0.0

SET_TOP_M = 8
SET_MAX_SIZE = 4


def resolve_calibration_overrides(
    base_card_bias: Sequence[float],
    *,
    calibration_profile: str = "default",
    set_card_bias: Optional[Sequence[float]] = None,
    default_min_dynamic_k: int = 2,
    max_size: int = SET_MAX_SIZE,
) -> Tuple[Optional[List[float]], int]:
    """Resolve runtime `(card_bias_override, min_dynamic_k)` without mutating model weights.

    Profiles:
      - `"default"`: Use the checkpoint's locked `set_card_bias` and `min_dynamic_k` unchanged.
      - `"mixed_1hop"`: Lift `set_card_bias[0]` from the multi-hop `-6.0` floor up to the
        training prior debias (`-0.92901`) while preserving `{2,3,4}`-hop biases, and allow
        `min_dynamic_k=1`.
      - `"single_hop"`: Lift `set_card_bias[0]` to a neutral `0.0` floor (matching the `|S|=2`
        gauge pin) while preserving `{2,3,4}`-hop biases, and allow `min_dynamic_k=1`.
    """
    prof = str(calibration_profile)
    if prof not in VALID_CALIBRATION_PROFILES:
        raise ValueError(
            f"Unknown calibration_profile={prof!r}; expected one of {VALID_CALIBRATION_PROFILES}"
        )

    eff_min_k = 1 if prof in ("mixed_1hop", "single_hop") else int(default_min_dynamic_k)

    if set_card_bias is not None:
        vals = [float(x) for x in set_card_bias]
        if len(vals) != int(max_size):
            raise ValueError(
                f"set_card_bias must have length {max_size}, got {len(vals)}: {vals!r}"
            )
        if not all(math.isfinite(x) for x in vals):
            raise ValueError(f"set_card_bias values must be finite, got {vals!r}")
        return vals, eff_min_k

    if prof == "default":
        return None, eff_min_k

    base = [float(x) for x in base_card_bias]
    if len(base) != int(max_size):
        base = (base + [0.0] * int(max_size))[: int(max_size)]

    floor = (
        MIXED_1HOP_SINGLETON_BIAS_FLOOR
        if prof == "mixed_1hop"
        else SINGLE_HOP_SINGLETON_BIAS_FLOOR
    )
    adjusted = list(base)
    adjusted[0] = max(adjusted[0], floor)
    return adjusted, eff_min_k


@dataclass
class ScryConfig:
    """Unified inference configuration for Scry v1 and v2 checkpoints (0.8B / 4B / truncated)."""

    model_id: str = "Qwen/Qwen3.5-0.8B"
    order_mode: str = "query_prefix_repeat"
    top_m: int = 8
    pool_tau: float = 1.0
    suff_hidden_dim: int = 256
    suff_dropout: float = 0.1
    max_cand_tokens: int = 256
    max_query_tokens: int = 128
    attn_implementation: str = "sdpa"
    sentinel_ids: Tuple[int, ...] = SENTINEL_ID_LIST
    min_dynamic_k: int = 2
    max_dynamic_k: int = 4
    # Scry v2 extensions (default OFF for v1 compatibility).
    use_set_head: bool = False
    set_top_m: int = SET_TOP_M
    set_max_size: int = SET_MAX_SIZE
    set_link_tokens: int = 8
    set_d_model: int = 256
    set_n_heads: int = 4
    set_n_layers: int = 2
    cand_bi_use_flex: bool = False
    bridge_anchor_mode: str = "dynamic"

    def __post_init__(self) -> None:
        if self.order_mode not in VALID_ORDER_MODES:
            raise ValueError(
                f"Invalid order_mode={self.order_mode!r}; expected one of {VALID_ORDER_MODES}"
            )
        if self.bridge_anchor_mode not in VALID_BRIDGE_ANCHOR_MODES:
            raise ValueError(
                f"Invalid bridge_anchor_mode={self.bridge_anchor_mode!r}; "
                f"expected one of {VALID_BRIDGE_ANCHOR_MODES}"
            )
        self.sentinel_ids = tuple(int(x) for x in self.sentinel_ids)

    @property
    def scry_version(self) -> str:
        """Return `'v2'` if v2 bidirectional attention or LinkSetHead is enabled, else `'v1'`."""
        if self.use_set_head or self.order_mode == "cand_bi_fullattn":
            return "v2"
        return "v1"

    @classmethod
    def v1(
        cls,
        model_id: str = "Qwen/Qwen3.5-0.8B",
        order_mode: str = "query_prefix_repeat",
        **kwargs: Any,
    ) -> "ScryConfig":
        """Create a canonical Scry v1 configuration."""
        defaults: Dict[str, Any] = {
            "model_id": model_id,
            "order_mode": order_mode,
            "use_set_head": False,
            "bridge_anchor_mode": "dynamic",
        }
        defaults.update(kwargs)
        return cls(**defaults)

    @classmethod
    def v2(
        cls,
        model_id: str = "Qwen/Qwen3.5-0.8B",
        **kwargs: Any,
    ) -> "ScryConfig":
        """Create a canonical Scry v2 configuration (bidirectional FullAttn + Top-8 LinkSetHead)."""
        defaults: Dict[str, Any] = {
            "model_id": model_id,
            "order_mode": "cand_bi_fullattn",
            "use_set_head": True,
            "bridge_anchor_mode": "top4",
        }
        defaults.update(kwargs)
        return cls(**defaults)

    @classmethod
    def from_dict(cls, raw: Dict[str, Any]) -> "ScryConfig":
        """Construct `ScryConfig` from a serialized JSON dict, ignoring unknown legacy/metadata keys."""
        known_names = {f.name for f in fields(cls)}
        filtered = {k: v for k, v in raw.items() if k in known_names}
        if "sentinel_ids" in filtered and filtered["sentinel_ids"] is not None:
            filtered["sentinel_ids"] = tuple(int(x) for x in filtered["sentinel_ids"])
        return cls(**filtered)

    def to_dict(self) -> Dict[str, Any]:
        """Serialize configuration to a JSON-compatible dictionary."""
        d = asdict(self)
        d["sentinel_ids"] = list(self.sentinel_ids)
        return d
