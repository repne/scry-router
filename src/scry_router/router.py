"""Production `ScryRouter` SDK for Scry v2.1 (BF16, packed W4/W8, and layer-truncated checkpoints)."""

from __future__ import annotations

import json
import math
from collections.abc import Iterator, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch

from scry_router.config import (
    VALID_CALIBRATION_PROFILES,
    VALID_OPERATING_POINTS,
    VALID_QUANTIZATIONS,
    VALID_ROUTER_MODES,
    VALID_SELECTION_POLICIES,
    ResolvedCalibrationProfile,
)
from scry_router.model import ScryModel
from scry_router.quantization import (
    compute_module_storage_bytes,
    is_quantized_checkpoint_dir,
    load_quantized_checkpoint,
)
from scry_router.registry import (
    ModelSpec,
    download_model,
    get_model_spec,
    is_offline_env,
    list_models,
    resolve_checkpoint_path,
)
from scry_router.set_head import resolve_utility_params
from scry_router.tokens import extract_candidate_text


def compute_bayes_prior_prob(
    p_cal: float,
    pi_live: float = 0.25,
    pi_cal: float = 0.50,
) -> float:
    """Closed-form Bayes base-rate prior adjustment: `logit(p_bayes) = logit(p_cal) + log_odds_shift`."""
    pi_l = float(pi_live)
    pi_c = float(pi_cal)
    if not (0.0 < pi_l < 1.0):
        raise ValueError(f"pi_live must be strictly in (0, 1), got {pi_live!r}")
    if not (0.0 < pi_c < 1.0):
        raise ValueError(f"pi_cal must be strictly in (0, 1), got {pi_cal!r}")
    p = min(max(float(p_cal), 1e-6), 1.0 - 1e-6)
    lo_live = math.log(pi_l / (1.0 - pi_l))
    lo_cal = math.log(pi_c / (1.0 - pi_c))
    logit_bayes = math.log(p / (1.0 - p)) + (lo_live - lo_cal)
    if logit_bayes >= 0.0:
        return float(1.0 / (1.0 + math.exp(-logit_bayes)))
    z = math.exp(logit_bayes)
    return float(z / (1.0 + z))


def _compute_operating_decision(
    p_suff: float,
    tau_stop_id: float,
    operating_point: str = "id_tau_stop",
    pi_live: float = 0.25,
    pi_cal: float = 0.50,
) -> Tuple[bool, float]:
    op = str(operating_point)
    if op not in VALID_OPERATING_POINTS:
        raise ValueError(
            f"Unknown operating_point={op!r}; expected one of {VALID_OPERATING_POINTS}"
        )
    if op == "always_escalate":
        return False, float(p_suff)
    if op == "id_tau_stop":
        return bool(float(p_suff) >= float(tau_stop_id)), float(p_suff)
    p_bayes = compute_bayes_prior_prob(p_suff, pi_live=pi_live, pi_cal=pi_cal)
    return bool(p_bayes >= float(tau_stop_id)), p_bayes


@dataclass
class RouteResult(Mapping[str, Any]):
    """Typed routing result with full dict-like (`Mapping`) access."""

    selected_indices: List[int]
    selected_texts: List[str]
    scores: List[float]
    probs: List[float]
    p_sufficient: float
    p_sufficient_operating: float
    suff_logit: float
    stop_search: bool
    operating_point: str
    selection_policy: str
    version: str
    mode: str
    quantization: str
    bridge_terms: List[Tuple[str, float]]
    spans: List[Dict[str, Any]]
    extras: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        """Convert to a plain JSON-serializable dictionary."""
        base: Dict[str, Any] = {
            "selected_indices": list(self.selected_indices),
            "selected_texts": list(self.selected_texts),
            "scores": list(self.scores),
            "probs": list(self.probs),
            "p_sufficient": float(self.p_sufficient),
            "p_sufficient_operating": float(self.p_sufficient_operating),
            "suff_logit": float(self.suff_logit),
            "stop_search": bool(self.stop_search),
            "operating_point": str(self.operating_point),
            "selection_policy": str(self.selection_policy),
            "version": str(self.version),
            "mode": str(self.mode),
            "quantization": str(self.quantization),
            "bridge_terms": list(self.bridge_terms),
            "spans": list(self.spans),
        }
        base.update(self.extras)
        return base

    def __getitem__(self, key: str) -> Any:
        if key in self.extras:
            return self.extras[key]
        if key != "extras" and hasattr(self, key):
            return getattr(self, key)
        raise KeyError(key)

    def __iter__(self) -> Iterator[str]:
        return iter(self.to_dict())

    def __len__(self) -> int:
        return len(self.to_dict())

    def __contains__(self, key: object) -> bool:
        if not isinstance(key, str):
            return False
        if key in self.extras:
            return True
        return key != "extras" and hasattr(self, key)


def _resolve_selected_indices(
    raw: Dict[str, Any],
    *,
    policy: str,
    has_set_head: bool,
    top_k: Optional[int] = None,
) -> Tuple[List[int], str]:
    eff_policy = str(policy)
    if eff_policy not in VALID_SELECTION_POLICIES:
        raise ValueError(
            f"Unknown selection_policy={eff_policy!r}; expected one of {VALID_SELECTION_POLICIES}"
        )

    if top_k is not None and int(top_k) < 1:
        raise ValueError(f"top_k must be >= 1, got {top_k!r}")

    if eff_policy == "auto":
        eff_policy = "head1b_f1" if (has_set_head and "set_selected_f1" in raw) else "head1a_dynamic"

    scores = raw["scores"]
    k_total = len(scores)
    if k_total == 0:
        return [], eff_policy

    if eff_policy == "head1a_dynamic":
        return [int(i) for i in raw["selected_dynamic"]], eff_policy

    if eff_policy == "top_k":
        k_eff = min(k_total, max(1, int(top_k if top_k is not None else 4)))
        ranked = sorted(range(k_total), key=lambda i: (-float(scores[i]), i))
        return ranked[:k_eff], eff_policy

    if not has_set_head or "set_selected_f1" not in raw:
        raise ValueError(
            f"selection_policy={eff_policy!r} requires a Scry v2.1 checkpoint with LinkSetHead "
            "(use 'auto', 'head1a_dynamic', or 'top_k' for head-chopped use_set_head=False checkpoints)."
        )

    if eff_policy == "head1b_f1":
        return [int(i) for i in raw["set_selected_f1"]], eff_policy
    if eff_policy == "head1b_f2":
        return [int(i) for i in raw["set_selected_f2"]], eff_policy
    if eff_policy == "head1b_map":
        return [int(i) for i in raw["set_selected_map"]], eff_policy
    if eff_policy == "head1b_fixed_k":
        k_req = max(1, min(4, int(top_k if top_k is not None else 2)))
        by_k = raw.get("set_selected_by_k") or {}
        if k_req in by_k:
            return [int(i) for i in by_k[k_req]], eff_policy
        best_avail = max(by_k.keys())
        return [int(i) for i in by_k[best_avail]], eff_policy

    return [int(i) for i in raw["selected_dynamic"]], eff_policy


class ScryRouter:
    """Production zero-decode prefill router for Scry v2.1 (BF16, packed W4/W8, & truncated models).

    Quickstart:
        >>> from scry_router import ScryRouter
        >>> router = ScryRouter.from_pretrained("v2.1-4b-w4w8", device="cuda")    # 4B W4/W8 (~2.48 GiB)
        >>> router = ScryRouter.from_pretrained("v2.1-4b", device="cuda")         # 4B BF16 (~7.85 GiB)
        >>> router = ScryRouter.from_pretrained("v2.1-0.8b-w4w8", device="cuda")  # 0.8B W4/W8 (~0.50 GiB)
        >>> router = ScryRouter.from_pretrained("v2.1-0.8b", device="cuda")       # 0.8B BF16 (~1.5 GiB)
        >>> router = ScryRouter.from_pretrained("v2.1-4b", num_layers=24, device="cuda")  # truncated 24L
        >>> out = router.route(question="...", candidates=passages)
    """

    def __init__(
        self,
        model: ScryModel,
        quantization: str = "none",
        mode: str = "fast",
        selection_policy: str = "auto",
        calibration_profile: str = "default",
        set_card_bias: Optional[Sequence[float]] = None,
        decode_mode: Optional[str] = None,
        utility_lambda: Optional[float] = None,
        utility_beta: Optional[float] = None,
        quant_meta: Optional[Dict[str, Any]] = None,
        source_dir: Optional[str | Path] = None,
    ) -> None:
        if mode not in VALID_ROUTER_MODES:
            raise ValueError(f"Unknown mode={mode!r}; expected one of {VALID_ROUTER_MODES}")
        if quantization not in ("none", "int4"):
            raise ValueError(f"quantization must be 'none' or 'int4', got {quantization!r}")
        if selection_policy not in VALID_SELECTION_POLICIES:
            raise ValueError(
                f"Unknown selection_policy={selection_policy!r}; expected one of {VALID_SELECTION_POLICIES}"
            )
        if calibration_profile not in VALID_CALIBRATION_PROFILES:
            raise ValueError(
                f"Unknown calibration_profile={calibration_profile!r}; "
                f"expected one of {VALID_CALIBRATION_PROFILES}"
            )
        # Validate overrides early so invalid length/NaN/utility fails at construction time.
        cal_init = model.resolve_calibration_profile(
            calibration_profile=calibration_profile,
            set_card_bias=set_card_bias,
        )
        if decode_mode is not None or utility_lambda is not None or utility_beta is not None:
            resolve_utility_params(
                utility=cal_init.set_decode_utility if decode_mode is None else decode_mode,
                utility_lambda=utility_lambda,
                utility_beta=utility_beta,
            )

        self.model: ScryModel = model
        self.model.eval()
        self.quantization: str = str(quantization)
        self.mode: str = str(mode)
        self.selection_policy: str = str(selection_policy)
        self.calibration_profile: str = str(calibration_profile)
        self.set_card_bias_override: Optional[List[float]] = (
            [float(x) for x in set_card_bias] if set_card_bias is not None else None
        )
        self.decode_mode: Optional[str] = str(decode_mode) if decode_mode is not None else None
        self.utility_lambda: Optional[float] = (
            float(utility_lambda) if utility_lambda is not None else None
        )
        self.utility_beta: Optional[float] = (
            float(utility_beta) if utility_beta is not None else None
        )
        self.quant_meta: Dict[str, Any] = dict(quant_meta or {})
        self.source_dir: Optional[str] = str(source_dir) if source_dir is not None else None

        q_tag = "int4" if self.quantization == "int4" else "bf16"
        self.name: str = f"scry_{self.version}_router_{q_tag}_bs1"

    @staticmethod
    def available_models(version: Optional[str] = None) -> List[ModelSpec]:
        """List registered Scry v2.1 HuggingFace Hub model presets."""
        return list_models(version=version)

    @staticmethod
    def download(
        model_or_repo: str,
        *,
        revision: Optional[str] = None,
        cache_dir: Optional[str | Path] = None,
        local_dir: Optional[str | Path] = None,
        token: Optional[str | bool] = None,
        local_files_only: Optional[bool] = None,
    ) -> Path:
        """Download a Scry v2.1 checkpoint by preset alias or HuggingFace repo ID."""
        return download_model(
            model_or_repo,
            revision=revision,
            cache_dir=cache_dir,
            local_dir=local_dir,
            token=token,
            local_files_only=local_files_only,
        )

    @classmethod
    def from_model(
        cls,
        model: ScryModel,
        mode: str = "fast",
        selection_policy: str = "auto",
        calibration_profile: str = "default",
        set_card_bias: Optional[Sequence[float]] = None,
        decode_mode: Optional[str] = None,
        utility_lambda: Optional[float] = None,
        utility_beta: Optional[float] = None,
    ) -> "ScryRouter":
        """Wrap an existing in-memory `ScryModel`."""
        return cls(
            model=model,
            quantization="none",
            mode=mode,
            selection_policy=selection_policy,
            calibration_profile=calibration_profile,
            set_card_bias=set_card_bias,
            decode_mode=decode_mode,
            utility_lambda=utility_lambda,
            utility_beta=utility_beta,
        )

    @classmethod
    def from_pretrained(
        cls,
        path_or_model: str | Path,
        *,
        quantization: str = "auto",
        mode: str = "fast",
        selection_policy: str = "auto",
        calibration_profile: Optional[str] = None,
        set_card_bias: Optional[Sequence[float]] = None,
        decode_mode: Optional[str] = None,
        utility_lambda: Optional[float] = None,
        utility_beta: Optional[float] = None,
        device: Optional[torch.device | str] = None,
        dtype: Optional[torch.dtype] = None,
        revision: Optional[str] = None,
        cache_dir: Optional[str | Path] = None,
        token: Optional[str | bool] = None,
        local_files_only: Optional[bool] = None,
        tokenizer: Optional[Any] = None,
        num_layers: Optional[int] = None,
        use_set_head: Optional[bool] = None,
    ) -> "ScryRouter":
        """Load a Scry v2.1, quantized, or layer-truncated router from a directory, preset alias, or HF repo ID.

        Args:
            path_or_model: Preset alias (`"v2.1-4b"`, `"v2.1-4b-w4w8"`, `"v2.1-0.8b"`,
                `"v2.1-0.8b-w4w8"`, `"4b"`, `"4b-w4w8"`, `"0.8b"`, `"0.8b-w4w8"`), HF repo ID,
                or local directory (BF16 or packed W4/W8).
            calibration_profile: Runtime multi-head calibration profile (`"default"`,
                `"mixed_1hop"`, or `"single_hop"`). When `None`, uses the registered preset's
                `default_calibration_profile` (`"mixed_1hop"` for `v2.1-*` presets; `"default"`
                for local directories). Under `"mixed_1hop"` / `"single_hop"`, resolves overrides
                across Heads 1A, 1B (including `set_decode_utility`), and 2 from the checkpoint's
                `calibration_profiles.json` without mutating checkpoint weights.
            set_card_bias: Optional explicit 4-float override for Head-1B `set_card_bias`.
            num_layers: Optional top-layer truncation (e.g. `24` or `28` on a 32-layer 4B checkpoint)
                to drop upper transformer layers before moving weights to GPU.
            use_set_head: Optional override (`False` chops Head 1B and routes with Head 1A only).
        """
        if quantization not in VALID_QUANTIZATIONS:
            raise ValueError(
                f"Unknown quantization={quantization!r}; expected one of {VALID_QUANTIZATIONS}"
            )
        if mode not in VALID_ROUTER_MODES:
            raise ValueError(f"Unknown mode={mode!r}; expected one of {VALID_ROUTER_MODES}")
        if selection_policy not in VALID_SELECTION_POLICIES:
            raise ValueError(
                f"Unknown selection_policy={selection_policy!r}; expected one of {VALID_SELECTION_POLICIES}"
            )

        if calibration_profile is None:
            spec = get_model_spec(str(path_or_model))
            eff_cal_profile = (
                spec.default_calibration_profile if spec is not None else "default"
            )
        else:
            eff_cal_profile = str(calibration_profile)

        if eff_cal_profile not in VALID_CALIBRATION_PROFILES:
            raise ValueError(
                f"Unknown calibration_profile={eff_cal_profile!r}; "
                f"expected one of {VALID_CALIBRATION_PROFILES}"
            )

        cdir = resolve_checkpoint_path(
            path_or_model,
            revision=revision,
            cache_dir=cache_dir,
            token=token,
            local_files_only=local_files_only,
        )
        offline = is_offline_env() if local_files_only is None else bool(local_files_only)

        is_packed_int4_dir = is_quantized_checkpoint_dir(cdir)

        eff_quant = quantization
        if eff_quant == "auto":
            eff_quant = "int4" if is_packed_int4_dir else "none"

        if is_packed_int4_dir:
            if eff_quant == "none":
                raise ValueError(
                    f"{cdir} is a packed W4/W8 checkpoint (no BF16 safetensors); "
                    "pass quantization='int4' or quantization='auto'."
                )
            qmeta = json.loads((cdir / "quant_config.json").read_text(encoding="utf-8"))
            model = load_quantized_checkpoint(
                cdir,
                device=device,
                dtype=dtype,
                tokenizer=tokenizer,
                local_files_only=offline,
                num_layers=num_layers,
                use_set_head=use_set_head,
            )
            return cls(
                model=model,
                quantization="int4",
                mode=mode,
                selection_policy=selection_policy,
                calibration_profile=eff_cal_profile,
                set_card_bias=set_card_bias,
                decode_mode=decode_mode,
                utility_lambda=utility_lambda,
                utility_beta=utility_beta,
                quant_meta=qmeta,
                source_dir=cdir,
            )

        if eff_quant == "int4":
            raise ValueError(
                f"{cdir} is a BF16 checkpoint (no packed W4/W8 weights found); "
                "load a published W4/W8 checkpoint (e.g. 'v2.1-4b-w4w8' or 'v2.1-0.8b-w4w8') or pass quantization='auto'."
            )

        model = ScryModel.from_checkpoint(
            cdir,
            dtype=dtype,
            device=device,
            local_files_only=offline,
            tokenizer=tokenizer,
            num_layers=num_layers,
            use_set_head=use_set_head,
        )
        return cls(
            model=model,
            quantization="none",
            mode=mode,
            selection_policy=selection_policy,
            calibration_profile=eff_cal_profile,
            set_card_bias=set_card_bias,
            decode_mode=decode_mode,
            utility_lambda=utility_lambda,
            utility_beta=utility_beta,
            source_dir=cdir,
        )

    @property
    def version(self) -> str:
        return self.model.version

    @property
    def num_layers(self) -> int:
        return self.model.num_layers

    @property
    def has_set_head(self) -> bool:
        return self.model.set_head is not None

    @property
    def device(self) -> torch.device:
        return self.model.device

    @property
    def config(self) -> Any:
        return self.model.config

    @property
    def heads(self) -> Any:
        return self.model.heads

    def resolved_calibration_profile(
        self,
        calibration_profile: Optional[str] = None,
        set_card_bias: Optional[Sequence[float]] = None,
    ) -> ResolvedCalibrationProfile:
        """Return the resolved multi-head calibration profile for this router (or an override)."""
        eff_prof = self.calibration_profile if calibration_profile is None else str(calibration_profile)
        eff_bias = (
            self.set_card_bias_override
            if (set_card_bias is None and calibration_profile is None)
            else set_card_bias
        )
        return self.model.resolve_calibration_profile(
            calibration_profile=eff_prof,
            set_card_bias=eff_bias,
        )

    @property
    def tau_sel(self) -> float:
        cal = self.resolved_calibration_profile()
        return float(cal.tau_sel) if cal.tau_sel is not None else self.model.tau_sel

    @property
    def tau_stop(self) -> float:
        cal = self.resolved_calibration_profile()
        return float(cal.tau_stop) if cal.tau_stop is not None else self.model.tau_stop

    @property
    def set_temperature(self) -> float:
        cal = self.resolved_calibration_profile()
        return (
            float(cal.set_temperature)
            if cal.set_temperature is not None
            else self.model.set_temperature
        )

    @property
    def set_card_bias(self) -> List[float]:
        """Effective Head-1B `set_card_bias` accounting for the active `calibration_profile` / override."""
        cal = self.resolved_calibration_profile()
        return list(cal.set_card_bias) if cal.set_card_bias is not None else self.model.set_card_bias

    @property
    def set_decode_utility(self) -> str:
        """Effective Head-1B set decode utility (`"bayes_f1"`, `"u_1_4"`, or `"u_lambda_beta"`)."""
        cal = self.resolved_calibration_profile()
        eff_u, _, _ = resolve_utility_params(
            utility=cal.set_decode_utility if self.decode_mode is None else self.decode_mode,
            utility_lambda=self.utility_lambda,
            utility_beta=self.utility_beta,
        )
        return eff_u

    def set_calibration_profile(
        self,
        calibration_profile: str = "default",
        set_card_bias: Optional[Sequence[float]] = None,
    ) -> "ScryRouter":
        """Configure the default runtime calibration profile / `set_card_bias` override (thread-safe)."""
        self.model.resolve_calibration_profile(
            calibration_profile=calibration_profile,
            set_card_bias=set_card_bias,
        )
        lock = getattr(self.model, "_forward_lock", None)
        bias_list = [float(x) for x in set_card_bias] if set_card_bias is not None else None
        if lock is not None:
            with lock:
                self.calibration_profile = str(calibration_profile)
                self.set_card_bias_override = bias_list
        else:
            self.calibration_profile = str(calibration_profile)
            self.set_card_bias_override = bias_list
        return self

    def memory_footprint_mb(self) -> Dict[str, Any]:
        """Return deduplicated in-memory parameter + buffer footprint (MB)."""
        return compute_module_storage_bytes(self.model)

    def set_mode(self, mode: str) -> "ScryRouter":
        if mode not in VALID_ROUTER_MODES:
            raise ValueError(f"Unknown mode={mode!r}; expected one of {VALID_ROUTER_MODES}")
        lock = getattr(self.model, "_forward_lock", None)
        if lock is not None:
            with lock:
                self.mode = str(mode)
        else:
            self.mode = str(mode)
        q_tag = "int4" if self.quantization == "int4" else "bf16"
        self.name = f"scry_{self.version}_router_{q_tag}_bs1"
        return self

    def _build_route_result(
        self,
        raw: Dict[str, Any],
        cand_texts: Sequence[str],
        *,
        operating_point: str,
        eff_mode: str,
        selection_policy: str,
        top_k: Optional[int],
        pi_live: float,
        pi_cal: float,
    ) -> RouteResult:
        selected_indices, eff_policy = _resolve_selected_indices(
            raw,
            policy=selection_policy,
            has_set_head=self.has_set_head,
            top_k=top_k,
        )
        selected_texts = [cand_texts[i] for i in selected_indices]
        p_suff = float(raw["p_sufficient"])
        eff_tau_stop = float(raw.get("effective_tau_stop", self.tau_stop))
        stop_search, p_suff_op = _compute_operating_decision(
            p_suff=p_suff,
            tau_stop_id=eff_tau_stop,
            operating_point=operating_point,
            pi_live=pi_live,
            pi_cal=pi_cal,
        )

        extras: Dict[str, Any] = {}
        for key in (
            "top8_indices",
            "set_selected_by_k",
            "set_selected_f1",
            "set_selected_f2",
            "set_selected_map",
            "set_top_subsets",
            "set_decode_utility",
            "utility_lambda",
            "utility_beta",
            "per_cand_token_scores",
        ):
            if key in raw:
                extras[key] = raw[key]

        return RouteResult(
            selected_indices=selected_indices,
            selected_texts=selected_texts,
            scores=list(raw["scores"]),
            probs=list(raw["probs"]),
            p_sufficient=p_suff,
            p_sufficient_operating=p_suff_op,
            suff_logit=float(raw["suff_logit"]),
            stop_search=stop_search,
            operating_point=str(operating_point),
            selection_policy=eff_policy,
            version=self.version,
            mode=eff_mode,
            quantization=self.quantization,
            bridge_terms=list(raw["bridge_terms"]),
            spans=list(raw["spans"]),
            extras=extras,
        )

    @torch.inference_mode()
    def route(
        self,
        question: str,
        candidates: Sequence[Any],
        *,
        bm25: Optional[Any] = None,
        operating_point: str = "id_tau_stop",
        mode: Optional[str] = None,
        selection_policy: Optional[str] = None,
        calibration_profile: Optional[str] = None,
        set_card_bias: Optional[Sequence[float]] = None,
        decode_mode: Optional[str] = None,
        utility_lambda: Optional[float] = None,
        utility_beta: Optional[float] = None,
        top_k: Optional[int] = None,
        ada_cfg: Optional[Dict[str, Any]] = None,
        glr_cfg: Optional[Dict[str, Any]] = None,
        cand_bi_use_flex: Optional[bool] = None,
        decode_spans: bool = True,
        bridge_anchor_mode: Optional[str] = None,
        return_token_scores: bool = False,
        pi_live: float = 0.25,
        pi_cal: float = 0.50,
    ) -> RouteResult:
        """Run a single zero-decode prefill pass returning selected passages, stopping flag & bridge terms."""
        eff_mode = self.mode if mode is None else str(mode)
        if eff_mode not in VALID_ROUTER_MODES:
            raise ValueError(f"Unknown mode={eff_mode!r}; expected one of {VALID_ROUTER_MODES}")
        eff_policy = self.selection_policy if selection_policy is None else str(selection_policy)
        eff_cal_profile = (
            self.calibration_profile if calibration_profile is None else str(calibration_profile)
        )
        eff_card_bias = (
            self.set_card_bias_override
            if (set_card_bias is None and calibration_profile is None)
            else set_card_bias
        )
        inherit_util = decode_mode is None and calibration_profile is None
        eff_decode_mode = self.decode_mode if inherit_util else decode_mode
        eff_lam = (
            self.utility_lambda
            if (utility_lambda is None and inherit_util)
            else utility_lambda
        )
        eff_beta = (
            self.utility_beta
            if (utility_beta is None and inherit_util)
            else utility_beta
        )
        cand_texts = [extract_candidate_text(c) for c in candidates]
        raw = self.model.predict_pool(
            question=question,
            candidates=cand_texts,
            bm25=bm25,
            ada_cfg=ada_cfg,
            glr_cfg=glr_cfg,
            cand_bi_use_flex=cand_bi_use_flex,
            decode_spans=decode_spans,
            bridge_anchor_mode=bridge_anchor_mode,
            return_token_scores=return_token_scores,
            calibration_profile=eff_cal_profile,
            set_card_bias=eff_card_bias,
            decode_mode=eff_decode_mode,
            utility_lambda=eff_lam,
            utility_beta=eff_beta,
        )
        return self._build_route_result(
            raw,
            cand_texts,
            operating_point=operating_point,
            eff_mode=eff_mode,
            selection_policy=eff_policy,
            top_k=top_k,
            pi_live=pi_live,
            pi_cal=pi_cal,
        )

    @torch.inference_mode()
    def route_batch(
        self,
        questions: Sequence[str],
        candidates_list: Sequence[Sequence[Any]],
        *,
        bm25: Optional[Any] = None,
        operating_point: str = "id_tau_stop",
        mode: Optional[str] = None,
        selection_policy: Optional[str] = None,
        calibration_profile: Optional[str] = None,
        set_card_bias: Optional[Sequence[float]] = None,
        decode_mode: Optional[str] = None,
        utility_lambda: Optional[float] = None,
        utility_beta: Optional[float] = None,
        top_k: Optional[int] = None,
        batch_size: int = 16,
        ada_cfg: Optional[Dict[str, Any]] = None,
        glr_cfg: Optional[Dict[str, Any]] = None,
        cand_bi_use_flex: Optional[bool] = None,
        decode_spans: bool = True,
        bridge_anchor_mode: Optional[str] = None,
        return_token_scores: bool = False,
        pi_live: float = 0.25,
        pi_cal: float = 0.50,
    ) -> List[RouteResult]:
        """Run length-sorted batched zero-decode routing over multiple `(question, candidates)` pools."""
        eff_mode = self.mode if mode is None else str(mode)
        if eff_mode not in VALID_ROUTER_MODES:
            raise ValueError(f"Unknown mode={eff_mode!r}; expected one of {VALID_ROUTER_MODES}")
        eff_policy = self.selection_policy if selection_policy is None else str(selection_policy)
        eff_cal_profile = (
            self.calibration_profile if calibration_profile is None else str(calibration_profile)
        )
        eff_card_bias = (
            self.set_card_bias_override
            if (set_card_bias is None and calibration_profile is None)
            else set_card_bias
        )
        inherit_util = decode_mode is None and calibration_profile is None
        eff_decode_mode = self.decode_mode if inherit_util else decode_mode
        eff_lam = (
            self.utility_lambda
            if (utility_lambda is None and inherit_util)
            else utility_lambda
        )
        eff_beta = (
            self.utility_beta
            if (utility_beta is None and inherit_util)
            else utility_beta
        )

        if len(questions) != len(candidates_list):
            raise ValueError(
                f"questions ({len(questions)}) and candidates_list ({len(candidates_list)}) length mismatch"
            )
        if not questions:
            return []

        cand_texts_list = [[extract_candidate_text(c) for c in cands] for cands in candidates_list]
        raw_list = self.model.predict_pool_batch(
            questions=questions,
            candidates_list=cand_texts_list,
            bm25=bm25,
            cand_bi_use_flex=cand_bi_use_flex,
            batch_size=batch_size,
            decode_spans=decode_spans,
            ada_cfg=ada_cfg,
            glr_cfg=glr_cfg,
            bridge_anchor_mode=bridge_anchor_mode,
            return_token_scores=return_token_scores,
            calibration_profile=eff_cal_profile,
            set_card_bias=eff_card_bias,
            decode_mode=eff_decode_mode,
            utility_lambda=eff_lam,
            utility_beta=eff_beta,
        )
        return [
            self._build_route_result(
                raw,
                cand_texts,
                operating_point=operating_point,
                eff_mode=eff_mode,
                selection_policy=eff_policy,
                top_k=top_k,
                pi_live=pi_live,
                pi_cal=pi_cal,
            )
            for raw, cand_texts in zip(raw_list, cand_texts_list)
        ]
