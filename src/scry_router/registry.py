"""Model registry and HuggingFace Hub download helpers for Scry v1 & v2 checkpoints."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional

from huggingface_hub import snapshot_download


@dataclass(frozen=True)
class ModelSpec:
    """Metadata describing a pretrained Scry checkpoint on HuggingFace Hub."""

    alias: str
    repo_id: str
    version: str  # "v1" or "v2"
    size: str  # "0.8B" or "4B"
    quantization: str  # "none" (BF16) or "int4" (packed W4/W8 GPTQ)
    revision: Optional[str] = None
    description: str = ""
    default_calibration_profile: str = "default"


MODEL_REGISTRY: Dict[str, ModelSpec] = {
    "v1-0.8b": ModelSpec(
        alias="v1-0.8b",
        repo_id="repne/scry-0.8b-omni",
        version="v1",
        size="0.8B",
        quantization="none",
        revision="v1.0.0",
        description="Scry v1 0.8B Omni (BF16, ~1.44 GiB, ~19 ms/pass)",
    ),
    "v1-0.8b-w4w8": ModelSpec(
        alias="v1-0.8b-w4w8",
        repo_id="repne/scry-0.8b-omni-w4w8",
        version="v1",
        size="0.8B",
        quantization="int4",
        revision="v1.0.0",
        description="Scry v1 0.8B Omni (Mixed W4/W8 GPTQ, ~533 MiB, ~21 ms/pass)",
    ),
    "v2-0.8b": ModelSpec(
        alias="v2-0.8b",
        repo_id="repne/Scry2-0.8B",
        version="v2",
        size="0.8B",
        quantization="none",
        revision=None,
        description="Scry v2 0.8B (Bidirectional FullAttn + Top-8 LinkSetHead, BF16, ~1.5 GiB, ~25 ms/pass)",
    ),
    "v2-4b": ModelSpec(
        alias="v2-4b",
        repo_id="repne/Scry2-4B",
        version="v2",
        size="4B",
        quantization="none",
        revision=None,
        description="Scry v2 4B (Bidirectional FullAttn + Top-8 LinkSetHead, 128 FullAttn heads, BF16, ~7.85 GiB, ~79 ms/pass)",
    ),
    "v2-4b-w4w8": ModelSpec(
        alias="v2-4b-w4w8",
        repo_id="repne/Scry2-4B-W4W8",
        version="v2",
        size="4B",
        quantization="int4",
        revision=None,
        description="Scry v2 4B (Mixed W4/W8 GPTQ, ~2.48 GiB VRAM / 2.41 GiB disk, <=0.17 pp BF16 parity, ~82 ms/pass)",
    ),
    "v2.1-0.8b": ModelSpec(
        alias="v2.1-0.8b",
        repo_id="repne/Scry2.1-0.8B",
        version="v2",
        size="0.8B",
        quantization="none",
        revision=None,
        description="Scry v2.1 0.8B Unified 1–4 Hop Router (Bidirectional FullAttn + LinkSetHead + u_1_4, BF16, ~1.5 GiB, ~25 ms/pass @ d=20)",
        default_calibration_profile="mixed_1hop",
    ),
    "v2.1-4b": ModelSpec(
        alias="v2.1-4b",
        repo_id="repne/Scry2.1-4B",
        version="v2",
        size="4B",
        quantization="none",
        revision=None,
        description="Scry v2.1 4B Unified 1–4 Hop Router (Bidirectional FullAttn + LinkSetHead + u_1_4, BF16, ~7.85 GiB, ~79 ms/pass @ d=20)",
        default_calibration_profile="mixed_1hop",
    ),
}

# Friendly shorthand aliases mapping to canonical registry keys.
_ALIAS_MAP: Dict[str, str] = {
    "v1": "v1-0.8b-w4w8",
    "scry-v1": "v1-0.8b-w4w8",
    "scry-v1-0.8b": "v1-0.8b",
    "scry-v1-0.8b-w4w8": "v1-0.8b-w4w8",
    "v2": "v2-0.8b",
    "v2-w4w8": "v2-4b-w4w8",
    "v2-4b-int4": "v2-4b-w4w8",
    "scry2": "v2-0.8b",
    "scry-v2": "v2-0.8b",
    "scry2-0.8b": "v2-0.8b",
    "scry-v2-0.8b": "v2-0.8b",
    "scry2-4b": "v2-4b",
    "scry-v2-4b": "v2-4b",
    "scry2-4b-w4w8": "v2-4b-w4w8",
    "scry-v2-4b-w4w8": "v2-4b-w4w8",
    "v2.1": "v2.1-0.8b",
    "scry2.1": "v2.1-0.8b",
    "scry-v2.1": "v2.1-0.8b",
    "scry2.1-0.8b": "v2.1-0.8b",
    "scry-v2.1-0.8b": "v2.1-0.8b",
    "scry2.1-4b": "v2.1-4b",
    "scry-v2.1-4b": "v2.1-4b",
}


def is_offline_env() -> bool:
    return os.environ.get("HF_HUB_OFFLINE", "").strip() in ("1", "true", "True") or (
        os.environ.get("TRANSFORMERS_OFFLINE", "").strip() in ("1", "true", "True")
    )


def register_model(spec: ModelSpec) -> None:
    """Register or override a named model alias in `MODEL_REGISTRY`."""
    MODEL_REGISTRY[spec.alias] = spec


def list_models(version: Optional[str] = None) -> List[ModelSpec]:
    """List registered pretrained Scry v1/v2 model presets (optionally filtered by `'v1'` or `'v2'`)."""
    specs = list(MODEL_REGISTRY.values())
    if version is not None:
        v = str(version).lower()
        specs = [s for s in specs if s.version == v]
    return specs


def get_model_spec(name_or_alias: str) -> Optional[ModelSpec]:
    """Look up a registered `ModelSpec` by canonical alias, shorthand, or exact HF repo ID."""
    raw = str(name_or_alias).strip()
    if raw in MODEL_REGISTRY:
        return MODEL_REGISTRY[raw]
    key = raw.lower()
    if key in MODEL_REGISTRY:
        return MODEL_REGISTRY[key]
    for reg_key, spec in MODEL_REGISTRY.items():
        if reg_key.lower() == key:
            return spec
    mapped = _ALIAS_MAP.get(key)
    if mapped is not None:
        return MODEL_REGISTRY.get(mapped)
    for spec in MODEL_REGISTRY.values():
        if spec.repo_id.lower() == key:
            return spec
    return None


def _find_scry_config_dir(path: Path) -> Optional[Path]:
    if (path / "scry_config.json").is_file():
        return path
    if (path / "final" / "scry_config.json").is_file():
        return path / "final"
    return None


def download_model(
    model_or_repo: str,
    *,
    revision: Optional[str] = None,
    cache_dir: Optional[str | Path] = None,
    local_dir: Optional[str | Path] = None,
    token: Optional[str | bool] = None,
    local_files_only: Optional[bool] = None,
) -> Path:
    """Download a Scry v1 or v2 checkpoint from HuggingFace Hub by preset alias or repo ID.

    Passing a HuggingFace `token` (or setting `HF_TOKEN`) enables higher Hub download rate limits.

    Examples:
        >>> ckpt = download_model("v1-0.8b-w4w8")
        >>> ckpt = download_model("v2-0.8b")
        >>> ckpt = download_model("v2-4b")
        >>> ckpt = download_model("v2-4b-w4w8")
        >>> ckpt = download_model("repne/Scry2-4B-W4W8", token="hf_...")
    """
    spec = get_model_spec(model_or_repo)
    repo_id = spec.repo_id if spec is not None else str(model_or_repo)
    eff_revision = (
        revision if revision is not None else (spec.revision if spec is not None else None)
    )
    offline = is_offline_env() if local_files_only is None else bool(local_files_only)

    downloaded = Path(
        snapshot_download(
            repo_id=repo_id,
            revision=eff_revision,
            cache_dir=str(cache_dir) if cache_dir is not None else None,
            local_dir=str(local_dir) if local_dir is not None else None,
            token=token,
            local_files_only=offline,
        )
    )
    resolved = _find_scry_config_dir(downloaded)
    return resolved if resolved is not None else downloaded


def resolve_checkpoint_path(
    path_or_model: str | Path,
    *,
    revision: Optional[str] = None,
    cache_dir: Optional[str | Path] = None,
    token: Optional[str | bool] = None,
    local_files_only: Optional[bool] = None,
) -> Path:
    """Resolve a local directory (including `snapshot_download(...)` output), preset alias, or HF repo ID.

    Resolution order:
      1. Existing local directory containing `scry_config.json` (or `final/scry_config.json`).
      2. Registered preset alias (`"v1-0.8b"`, `"v1-0.8b-w4w8"`, `"v2-0.8b"`, `"v2-4b"`, `"v2-4b-w4w8"`).
      3. HuggingFace Hub repo ID (e.g. `"repne/Scry2-4B-W4W8"`, `"repne/Scry2-4B"`, `"repne/scry-0.8b-omni-w4w8"`).
    """
    p = Path(path_or_model).expanduser()
    if p.exists():
        if not p.is_dir():
            raise FileNotFoundError(f"Expected a Scry checkpoint directory, got file: {p}")
        resolved = _find_scry_config_dir(p)
        if resolved is None:
            raise FileNotFoundError(
                f"Directory {p} does not contain 'scry_config.json' (or 'final/scry_config.json')."
            )
        return resolved

    name_str = str(path_or_model).strip()
    spec = get_model_spec(name_str)
    if spec is not None or ("/" in name_str and not name_str.startswith((".", "/", "~"))):
        ckpt_dir = download_model(
            name_str,
            revision=revision,
            cache_dir=cache_dir,
            token=token,
            local_files_only=local_files_only,
        )
        resolved = _find_scry_config_dir(ckpt_dir)
        if resolved is None:
            raise FileNotFoundError(
                f"Downloaded repository {name_str!r} to {ckpt_dir}, but no 'scry_config.json' was found."
            )
        return resolved

    raise FileNotFoundError(
        f"Checkpoint path or model identifier {path_or_model!r} not found locally and is not a "
        f"registered alias ({', '.join(MODEL_REGISTRY.keys())}) or HuggingFace repo ID ('org/repo')."
    )
