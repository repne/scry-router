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
VALID_SET_DECODE_UTILITIES: Tuple[str, ...] = (
    "bayes_f1",
    "u_1_4",
)

# Legacy fallback floors for Head-1B `set_card_bias[0]` (|S|=1) when neither
# checkpoint-local `calibration_profiles.json` nor a built-in validated v2.1 preset applies.
MIXED_1HOP_SINGLETON_BIAS_FLOOR: float = -0.92901
SINGLE_HOP_SINGLETON_BIAS_FLOOR: float = 0.0

SET_TOP_M = 8
SET_MAX_SIZE = 4

CALIBRATION_PROFILES_SCHEMA_VERSION = "scry_v21_calibration_profiles_v1"

# Built-in validated Scry v2.1 Seed-42 calibration profiles for published checkpoints
# (`repne/Scry2-4B`, `repne/Scry2-4B-W4W8`, and `repne/Scry2-0.8B`).
# Head 1B (`set_temperature`, `set_card_bias`) and Head 1A (`tau_sel`, `min/max_dynamic_k`)
# come from `v21_cal_fit_val_80_20`; Head 2 (`suff_temperature`, `suff_bias`, `tau_stop`)
# comes from 5-fold OOF Platt cross-fitting on all N=2,408 `v21_cal_tune` items
# (1,204 suff=1 + 1,204 suff=0, zero dev/sealed items) with 1-sided 90% Clopper-Pearson
# lower bound >= 0.90 on suff=0 escalation recall.
BUILTIN_V21_CALIBRATION_PROFILES: Dict[str, Dict[str, Dict[str, Any]]] = {
    "scry_v2_4b": {
        "mixed_1hop": {
            "source": "builtin_v21:scry_v2_4b_seed42_oof_cp90",
            "set_temperature": 2.6785476038599323,
            "set_card_bias": (
                5.450255691165469,
                0.0,
                0.3364437145745325,
                5.437678577583476,
            ),
            "tau_sel": 0.24,
            "min_dynamic_k": 1,
            "max_dynamic_k": 4,
            "suff_temperature": 4.286676410000162,
            "suff_bias": 0.5688039071628767,
            "tau_stop": 0.7407819097894468,
        },
        "single_hop": {
            "source": "builtin_v21:scry_v2_4b_seed42_single_hop_oof_cp90",
            "set_temperature": 2.6785476038599323,
            "set_card_bias": (
                16.7682735443279,
                0.0,
                0.30524799547865333,
                6.013009018686553,
            ),
            "tau_sel": 0.24,
            "min_dynamic_k": 1,
            "max_dynamic_k": 1,
            "suff_temperature": 4.286676410000162,
            "suff_bias": 0.5688039071628767,
            "tau_stop": 0.7407819097894468,
        },
    },
    "scry_v2_08b": {
        "mixed_1hop": {
            "source": "builtin_v21:scry_v2_08b_seed42_oof_cp90",
            "set_temperature": 2.431427985281884,
            "set_card_bias": (
                2.5975298156610522,
                0.0,
                -0.6233323009173651,
                2.7128690559585356,
            ),
            "tau_sel": 0.65,
            "min_dynamic_k": 1,
            "max_dynamic_k": 4,
            "suff_temperature": 3.9665889725375454,
            "suff_bias": 0.8958100302498674,
            "tau_stop": 0.7043723903382828,
        },
        "single_hop": {
            "source": "builtin_v21:scry_v2_08b_seed42_single_hop_oof_cp90",
            "set_temperature": 2.431427985281884,
            "set_card_bias": (
                12.871360792733416,
                0.0,
                -0.6516499400444088,
                3.235120194324244,
            ),
            "tau_sel": 0.65,
            "min_dynamic_k": 1,
            "max_dynamic_k": 1,
            "suff_temperature": 3.9665889725375454,
            "suff_bias": 0.8958100302498674,
            "tau_stop": 0.7043723903382828,
        },
    },
}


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


def _match_builtin_v21_preset_key(
    *,
    base_card_bias: Sequence[float],
    has_set_head: bool,
    num_layers: Optional[int],
    hidden_size: Optional[int],
    order_mode: Optional[str] = None,
) -> Optional[str]:
    if has_set_head:
        if not base_card_bias or abs(float(base_card_bias[0]) - (-6.0)) >= 1e-3:
            return None
    elif order_mode != "cand_bi_fullattn":
        return None
    if num_layers == 32 and hidden_size == 2560:
        return "scry_v2_4b"
    if num_layers == 24 and hidden_size == 1024:
        return "scry_v2_08b"
    return None


def resolve_calibration_profile(
    base_card_bias: Sequence[float],
    *,
    calibration_profile: str = "default",
    set_card_bias: Optional[Sequence[float]] = None,
    checkpoint_profiles: Optional[Dict[str, Any]] = None,
    has_set_head: bool = True,
    num_layers: Optional[int] = None,
    hidden_size: Optional[int] = None,
    order_mode: Optional[str] = None,
    default_min_dynamic_k: int = 2,
    default_max_dynamic_k: int = 4,
    max_size: int = SET_MAX_SIZE,
) -> ResolvedCalibrationProfile:
    """Resolve full multi-head calibration overrides in strict 3-tier priority order.

    Priority:
      0. `"default"` (with `set_card_bias=None`): exact checkpoint native buffers (`None` overrides).
      1. Checkpoint-local `calibration_profiles.json` entry (when loaded onto `ScryModel`).
      2. Built-in validated v2.1 Seed-42 presets for published `Scry2-4B` / `Scry2-0.8B`
         (full un-truncated v2 checkpoints with `-6.0` multi-hop singleton floor, or head-chopped
         `cand_bi_fullattn` v2 checkpoints for Head 1A + Head 2).
      3. Legacy floor fallback (`MIXED_1HOP_SINGLETON_BIAS_FLOOR` / `SINGLE_HOP_SINGLETON_BIAS_FLOOR`).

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

    # Tier 2: built-in validated v2.1 Seed-42 preset for published Scry2-4B / Scry2-0.8B.
    preset_key = _match_builtin_v21_preset_key(
        base_card_bias=base_card_bias,
        has_set_head=has_set_head,
        num_layers=num_layers,
        hidden_size=hidden_size,
        order_mode=order_mode,
    )
    if preset_key is not None and prof in BUILTIN_V21_CALIBRATION_PROFILES[preset_key]:
        preset = BUILTIN_V21_CALIBRATION_PROFILES[preset_key][prof]
        preset_bias = (
            explicit_bias
            if explicit_bias is not None
            else (
                _validate_card_bias(preset["set_card_bias"], max_size)
                if has_set_head
                else None
            )
        )
        return ResolvedCalibrationProfile(
            profile=prof,
            source=str(preset["source"]),
            set_temperature=float(preset["set_temperature"]) if has_set_head else None,
            set_card_bias=preset_bias,
            tau_sel=float(preset["tau_sel"]),
            min_dynamic_k=int(preset["min_dynamic_k"]),
            max_dynamic_k=int(preset["max_dynamic_k"]),
            suff_temperature=float(preset["suff_temperature"]),
            suff_bias=float(preset["suff_bias"]),
            tau_stop=float(preset["tau_stop"]),
        )

    # Tier 3: legacy floor fallback (custom/truncated/synthetic models or v1 checkpoints).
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
        has_set_head=False,
        default_min_dynamic_k=default_min_dynamic_k,
        max_size=max_size,
    )
    return (
        list(resolved.set_card_bias) if resolved.set_card_bias is not None else None,
        int(resolved.min_dynamic_k),
    )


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
