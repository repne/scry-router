"""Configuration dataclasses and runtime constants for Scry v2.1."""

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

VALID_ORDER_MODES: Tuple[str, ...] = ("cand_bi_fullattn",)
QUERY_PREFIX_ORDER_MODES: Tuple[str, ...] = ("cand_bi_fullattn",)
VALID_BRIDGE_ANCHOR_MODES: Tuple[str, ...] = ("dynamic", "top4")

VALID_ROUTER_MODES: Tuple[str, ...] = ("fast",)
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
VALID_SET_DECODE_UTILITIES: Tuple[str, ...] = (
    "bayes_f1",
    "u_1_4",
    "u14",
    "u_lambda_beta",
)
VALID_RETRIEVAL_PRESETS: Tuple[str, ...] = (
    "v21_recall_rr",
    "paper_v21_repro",
)
VALID_POOL_MERGE_STRATEGIES: Tuple[str, ...] = (
    "anchor_rr",
    "legacy",
)

DEFAULT_UTILITY_LAMBDA: float = 0.25
DEFAULT_UTILITY_BETA: float = 1.50
DEFAULT_MAX_PINNED_ANCHORS: int = 6

# Fallback floors for Head-1B `set_card_bias[0]` (|S|=1) when a custom/synthetic
# checkpoint does not bundle `calibration_profiles.json`.
MIXED_1HOP_SINGLETON_BIAS_FLOOR: float = -0.92901
SINGLE_HOP_SINGLETON_BIAS_FLOOR: float = 0.0

SET_TOP_M = 8
SET_MAX_SIZE = 4

CALIBRATION_PROFILES_SCHEMA_VERSION = "scry_v21_calibration_profiles_v1"


@dataclass(frozen=True)
class ResolvedCalibrationProfile:
    """Resolved non-mutating runtime calibration overrides across Heads 1A, 1B, and 2."""

    profile: str = "default"
    source: str = "checkpoint_default"
    set_temperature: Optional[float] = None
    set_card_bias: Optional[Tuple[float, ...]] = None
    set_decode_utility: str = "bayes_f1"
    tau_sel: Optional[float] = None
    min_dynamic_k: int = 2
    max_dynamic_k: int = 4
    suff_temperature: Optional[float] = None
    suff_bias: Optional[float] = None
    tau_stop: Optional[float] = None


def _validate_set_decode_utility(value: Any) -> str:
    if value is None:
        return "bayes_f1"
    util = str(value)
    if util not in VALID_SET_DECODE_UTILITIES:
        raise ValueError(
            f"Unknown set_decode_utility={util!r}; expected one of {VALID_SET_DECODE_UTILITIES}"
        )
    if util == "u14":
        return "u_1_4"
    return util


def _validate_card_bias(values: Sequence[float], max_size: int) -> Tuple[float, ...]:
    vals = tuple(float(x) for x in values)
    if len(vals) != int(max_size):
        raise ValueError(
            f"set_card_bias must have length {max_size}, got {len(vals)}: {list(vals)!r}"
        )
    if not all(math.isfinite(x) for x in vals):
        raise ValueError(f"set_card_bias values must be finite, got {list(vals)!r}")
    return vals


def _validate_finite_scalar(
    value: Any, name: str, *, strictly_positive: bool = False
) -> Optional[float]:
    if value is None:
        return None
    fval = float(value)
    if not math.isfinite(fval):
        raise ValueError(f"{name} must be finite, got {value!r}")
    if strictly_positive and fval <= 0.0:
        raise ValueError(f"{name} must be > 0, got {value!r}")
    return fval


def _validate_dynamic_k_bounds(min_k: int, max_k: int) -> Tuple[int, int]:
    lo = int(min_k)
    hi = int(max_k)
    if lo < 1 or hi < lo:
        raise ValueError(
            f"Invalid dynamic_k bounds: require 1 <= min_dynamic_k <= max_dynamic_k, got ({lo}, {hi})"
        )
    return lo, hi


def _first_non_none(mapping: Dict[str, Any], *keys: str) -> Any:
    for k in keys:
        if k in mapping and mapping[k] is not None:
            return mapping[k]
    return None


def resolve_calibration_profile(
    base_card_bias: Sequence[float],
    *,
    calibration_profile: str = "default",
    set_card_bias: Optional[Sequence[float]] = None,
    checkpoint_profiles: Optional[Dict[str, Any]] = None,
    default_min_dynamic_k: int = 2,
    default_max_dynamic_k: int = 4,
    max_size: int = SET_MAX_SIZE,
) -> ResolvedCalibrationProfile:
    """Resolve full multi-head calibration overrides without mutating checkpoint weights.

    Priority:
      0. `"default"` (with `set_card_bias=None`): exact checkpoint native buffers (`None` overrides,
         `"bayes_f1"`).
      1. Checkpoint-local `calibration_profiles.json` entry (bundled in all Scry v2.1 checkpoints,
         providing calibrated Heads 1A, 1B + `u_1_4`, and Head 2 OOF Clopper-Pearson halting).
      2. Scalar singleton floor fallback (`MIXED_1HOP_SINGLETON_BIAS_FLOOR` /
         `SINGLE_HOP_SINGLETON_BIAS_FLOOR`) for custom/synthetic checkpoints without
         `calibration_profiles.json`.

    If `set_card_bias` is explicitly provided, it overrides the resolved profile's `set_card_bias`
    while preserving all other active profile fields.
    """
    prof = str(calibration_profile)
    if prof not in VALID_CALIBRATION_PROFILES:
        raise ValueError(
            f"Unknown calibration_profile={prof!r}; expected one of {VALID_CALIBRATION_PROFILES}"
        )

    explicit_bias = _validate_card_bias(set_card_bias, max_size) if set_card_bias is not None else None
    def_min_k, def_max_k = _validate_dynamic_k_bounds(default_min_dynamic_k, default_max_dynamic_k)

    if prof == "default":
        if explicit_bias is None:
            return ResolvedCalibrationProfile(
                profile="default",
                source="checkpoint_default",
                min_dynamic_k=def_min_k,
                max_dynamic_k=def_max_k,
            )
        return ResolvedCalibrationProfile(
            profile="default",
            source="explicit_set_card_bias",
            set_card_bias=explicit_bias,
            min_dynamic_k=def_min_k,
            max_dynamic_k=def_max_k,
        )

    # Tier 1: checkpoint-local `calibration_profiles.json`.
    if isinstance(checkpoint_profiles, dict) and isinstance(checkpoint_profiles.get(prof), dict):
        entry = checkpoint_profiles[prof]
        raw_t_set = _first_non_none(entry, "set_temperature", "t_set")
        raw_bias = entry.get("set_card_bias")
        raw_util = entry.get("set_decode_utility")
        raw_tau_sel = _first_non_none(entry, "tau_sel", "tau_f1_1_4")
        raw_suff_t = entry.get("suff_temperature")
        raw_suff_b = entry.get("suff_bias")
        raw_tau_stop = entry.get("tau_stop")
        entry_bias = (
            _validate_card_bias(raw_bias, max_size)
            if (raw_bias is not None and explicit_bias is None)
            else explicit_bias
        )
        raw_min_k = entry.get("min_dynamic_k")
        raw_max_k = entry.get("max_dynamic_k")
        min_k, max_k = _validate_dynamic_k_bounds(
            1 if raw_min_k is None else int(raw_min_k),
            (1 if prof == "single_hop" else def_max_k) if raw_max_k is None else int(raw_max_k),
        )
        return ResolvedCalibrationProfile(
            profile=prof,
            source=f"checkpoint_profiles:{entry.get('source', prof)}",
            set_temperature=_validate_finite_scalar(
                raw_t_set, "set_temperature", strictly_positive=True
            ),
            set_card_bias=entry_bias,
            set_decode_utility=_validate_set_decode_utility(raw_util),
            tau_sel=_validate_finite_scalar(raw_tau_sel, "tau_sel"),
            min_dynamic_k=min_k,
            max_dynamic_k=max_k,
            suff_temperature=_validate_finite_scalar(
                raw_suff_t, "suff_temperature", strictly_positive=True
            ),
            suff_bias=_validate_finite_scalar(raw_suff_b, "suff_bias"),
            tau_stop=_validate_finite_scalar(raw_tau_stop, "tau_stop"),
        )

    # Tier 2: scalar floor fallback (custom/truncated/synthetic models without calibration_profiles.json).
    eff_min_k = 1
    eff_max_k = 1 if prof == "single_hop" else def_max_k
    if explicit_bias is not None:
        return ResolvedCalibrationProfile(
            profile=prof,
            source="legacy_floor_fallback",
            set_card_bias=explicit_bias,
            min_dynamic_k=eff_min_k,
            max_dynamic_k=eff_max_k,
        )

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
    return ResolvedCalibrationProfile(
        profile=prof,
        source="legacy_floor_fallback",
        set_card_bias=tuple(adjusted),
        min_dynamic_k=eff_min_k,
        max_dynamic_k=eff_max_k,
    )


def resolve_calibration_overrides(
    base_card_bias: Sequence[float],
    *,
    calibration_profile: str = "default",
    set_card_bias: Optional[Sequence[float]] = None,
    default_min_dynamic_k: int = 2,
    max_size: int = SET_MAX_SIZE,
) -> Tuple[Optional[List[float]], int]:
    """Backward-compatible wrapper returning `(card_bias_override, min_dynamic_k)`."""
    resolved = resolve_calibration_profile(
        base_card_bias=base_card_bias,
        calibration_profile=calibration_profile,
        set_card_bias=set_card_bias,
        default_min_dynamic_k=default_min_dynamic_k,
        max_size=max_size,
    )
    return (
        list(resolved.set_card_bias) if resolved.set_card_bias is not None else None,
        int(resolved.min_dynamic_k),
    )


@dataclass
class ScryConfig:
    """Unified inference configuration for Scry v2.1 checkpoints (0.8B / 4B / truncated / quantized)."""

    model_id: str = "Qwen/Qwen3.5-0.8B"
    order_mode: str = "cand_bi_fullattn"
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
    use_set_head: bool = True
    set_top_m: int = SET_TOP_M
    set_max_size: int = SET_MAX_SIZE
    set_link_tokens: int = 8
    set_d_model: int = 256
    set_n_heads: int = 4
    set_n_layers: int = 2
    cand_bi_use_flex: bool = False
    bridge_anchor_mode: str = "top4"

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
        """Return `'v2.1'` (unified bidirectional + LinkSetHead + u_1_4 architecture)."""
        return "v2.1"

    @classmethod
    def v21(
        cls,
        model_id: str = "Qwen/Qwen3.5-0.8B",
        **kwargs: Any,
    ) -> "ScryConfig":
        """Create a canonical Scry v2.1 configuration (bidirectional FullAttn + Top-8 LinkSetHead)."""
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
