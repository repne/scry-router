"""Production CLI entrypoint (`scry-router`) for listing, downloading, inspecting, and routing."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, Optional, Sequence

import torch

from scry_router.config import (
    VALID_CALIBRATION_PROFILES,
    VALID_OPERATING_POINTS,
    VALID_QUANTIZATIONS,
    VALID_ROUTER_MODES,
    VALID_SELECTION_POLICIES,
    VALID_SET_DECODE_UTILITIES,
    ScryConfig,
)
from scry_router.quantization import is_quantized_checkpoint_dir
from scry_router.registry import download_model, list_models, resolve_checkpoint_path
from scry_router.router import ScryRouter


def _cmd_models(args: argparse.Namespace) -> int:
    specs = list_models(version=args.version)
    if args.json:
        print(
            json.dumps(
                [
                    {
                        "alias": s.alias,
                        "repo_id": s.repo_id,
                        "version": s.version,
                        "size": s.size,
                        "quantization": s.quantization,
                        "revision": s.revision,
                        "default_calibration_profile": s.default_calibration_profile,
                        "description": s.description,
                    }
                    for s in specs
                ],
                indent=2,
            )
        )
        return 0
    for s in specs:
        rev = f"@{s.revision}" if s.revision else ""
        print(f"{s.alias:14s}  [{s.version:4s} {s.size:4s}]  {s.repo_id}{rev}")
        if s.description:
            print(f"                {s.description}")
    return 0


def _cmd_download(args: argparse.Namespace) -> int:
    path = download_model(
        args.model,
        revision=args.revision,
        cache_dir=args.cache_dir,
        local_dir=args.local_dir,
        token=args.token,
        local_files_only=args.local_files_only,
    )
    print(str(path))
    return 0


def _cmd_info(args: argparse.Namespace) -> int:
    cdir = resolve_checkpoint_path(
        args.checkpoint,
        revision=args.revision,
        token=args.token,
        local_files_only=args.local_files_only,
    )
    raw_cfg = json.loads((cdir / "scry_config.json").read_text(encoding="utf-8"))
    cfg = ScryConfig.from_dict(raw_cfg)
    is_quant = is_quantized_checkpoint_dir(cdir)

    info: Dict[str, Any] = {
        "checkpoint_dir": str(cdir),
        "scry_version": cfg.scry_version,
        "model_id": cfg.model_id,
        "order_mode": cfg.order_mode,
        "use_set_head": cfg.use_set_head,
        "quantization": "int4" if is_quant else "bf16",
        "has_scry_heads": (cdir / "scry_heads.pt").is_file(),
        "has_scry_set_head": (cdir / "scry_set_head.pt").is_file(),
        "has_calibration_profiles": (cdir / "calibration_profiles.json").is_file(),
    }
    if info["has_calibration_profiles"]:
        cp = json.loads((cdir / "calibration_profiles.json").read_text(encoding="utf-8"))
        if isinstance(cp, dict):
            avail_profiles = [
                k for k in VALID_CALIBRATION_PROFILES if isinstance(cp.get(k), dict)
            ]
            info["calibration_profiles"] = avail_profiles
            info["calibration_profile_utilities"] = {
                k: str(cp[k].get("set_decode_utility") or "bayes_f1")
                for k in avail_profiles
            }
            if "schema_version" in cp:
                info["calibration_profiles_schema"] = cp["schema_version"]
    bb_cfg_path = (
        cdir / "backbone_config" / "config.json" if is_quant else cdir / "backbone" / "config.json"
    )
    if bb_cfg_path.is_file():
        bb_cfg = json.loads(bb_cfg_path.read_text(encoding="utf-8"))
        tcfg = bb_cfg.get("text_config") or bb_cfg
        if "num_hidden_layers" in tcfg:
            info["num_layers"] = int(tcfg["num_hidden_layers"])
    if is_quant:
        qcfg = json.loads((cdir / "quant_config.json").read_text(encoding="utf-8"))
        info["quant_format"] = qcfg.get("format")
        info["weights_mb"] = qcfg.get("weights_mb")
    if (cdir / "scry_heads.pt").is_file():
        hs = torch.load(cdir / "scry_heads.pt", map_location="cpu", weights_only=True)
        info["tau_sel"] = round(float(hs["tau_sel"].item()), 6) if "tau_sel" in hs else None
        info["tau_stop"] = round(float(hs["tau_stop"].item()), 6) if "tau_stop" in hs else None
        info["suff_temperature"] = (
            round(float(hs["suff_temperature"].item()), 6) if "suff_temperature" in hs else None
        )
        info["suff_bias"] = round(float(hs["suff_bias"].item()), 6) if "suff_bias" in hs else 0.0
    if (cdir / "scry_set_head.pt").is_file():
        sh = torch.load(cdir / "scry_set_head.pt", map_location="cpu", weights_only=True)
        if "set_temperature" in sh:
            info["set_temperature"] = round(float(sh["set_temperature"].item()), 6)
        if "set_card_bias" in sh:
            info["set_card_bias"] = [round(float(x), 6) for x in sh["set_card_bias"].tolist()]

    print(json.dumps(info, indent=2))
    return 0


def _cmd_route(args: argparse.Namespace) -> int:
    if args.candidates_file:
        payload = json.loads(Path(args.candidates_file).read_text(encoding="utf-8"))
    else:
        payload = json.loads(sys.stdin.read())

    if isinstance(payload, dict) and "candidates" in payload:
        candidates = payload["candidates"]
        question = args.question or payload.get("question", "")
    elif isinstance(payload, list):
        candidates = payload
        question = args.question or ""
    else:
        raise ValueError("Input JSON must be a list of passages or an object with 'candidates'")

    if not question:
        raise ValueError("A non-empty --question (or 'question' key in input JSON) is required.")

    parsed_card_bias = None
    if args.set_card_bias is not None:
        parsed_card_bias = [float(x.strip()) for x in str(args.set_card_bias).split(",") if x.strip()]

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    router = ScryRouter.from_pretrained(
        args.checkpoint,
        quantization=args.quantization,
        mode=args.mode,
        selection_policy=args.selection_policy,
        calibration_profile=args.calibration_profile,
        set_card_bias=parsed_card_bias,
        decode_mode=args.decode_mode,
        utility_lambda=args.utility_lambda,
        utility_beta=args.utility_beta,
        device=device,
        revision=args.revision,
        token=args.token,
        local_files_only=args.local_files_only,
        num_layers=args.num_layers,
        use_set_head=(False if args.no_set_head else None),
    )
    out = router.route(
        question=question,
        candidates=candidates,
        operating_point=args.operating_point,
        top_k=args.top_k,
        cand_bi_use_flex=args.use_flex,
    )
    res_dict = out.to_dict()
    res_dict.pop("per_cand_token_scores", None)
    print(json.dumps(res_dict, indent=2))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="scry-router",
        description="Production zero-decode prefill router CLI for Scry v2.1.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_models = sub.add_parser("models", help="List registered Scry v2.1 HuggingFace presets.")
    p_models.add_argument("--version", choices=("v2.1",), default=None)
    p_models.add_argument("--json", action="store_true")
    p_models.set_defaults(func=_cmd_models)

    p_dl = sub.add_parser("download", help="Download a Scry v2.1 checkpoint from HuggingFace Hub.")
    p_dl.add_argument("model", help="Preset alias (e.g. v2.1-4b-w4w8, v2.1-4b, v2.1-0.8b-w4w8, v2.1-0.8b) or HF repo ID.")
    p_dl.add_argument("--revision", default=None)
    p_dl.add_argument("--cache-dir", default=None)
    p_dl.add_argument("--local-dir", default=None)
    p_dl.add_argument("--token", default=None, help="HuggingFace token (or set HF_TOKEN).")
    p_dl.add_argument("--local-files-only", action="store_true", default=None)
    p_dl.set_defaults(func=_cmd_download)

    p_info = sub.add_parser("info", help="Inspect a Scry v2.1 checkpoint.")
    p_info.add_argument("checkpoint", help="Local checkpoint directory, preset alias, or HF repo ID.")
    p_info.add_argument("--revision", default=None)
    p_info.add_argument("--token", default=None, help="HuggingFace token (or set HF_TOKEN).")
    p_info.add_argument("--local-files-only", action="store_true", default=None)
    p_info.set_defaults(func=_cmd_info)

    p_route = sub.add_parser("route", help="Route a question over candidate passages and emit JSON.")
    p_route.add_argument("checkpoint", help="Local checkpoint directory, preset alias, or HF repo ID.")
    p_route.add_argument("--question", default=None)
    p_route.add_argument("--candidates-file", default=None, help="JSON file of passages (or read stdin).")
    p_route.add_argument("--quantization", choices=VALID_QUANTIZATIONS, default="auto")
    p_route.add_argument("--mode", choices=VALID_ROUTER_MODES, default="fast")
    p_route.add_argument("--selection-policy", choices=VALID_SELECTION_POLICIES, default="auto")
    p_route.add_argument(
        "--calibration-profile",
        choices=VALID_CALIBRATION_PROFILES,
        default=None,
        help="Runtime multi-head calibration profile ('default', 'mixed_1hop', or 'single_hop'; defaults to preset's default_calibration_profile).",
    )
    p_route.add_argument(
        "--set-card-bias",
        default=None,
        help="Optional comma-separated 4-float override for Head-1B set_card_bias (e.g. '-0.93,0.0,0.76,6.0').",
    )
    p_route.add_argument(
        "--decode-mode",
        choices=VALID_SET_DECODE_UTILITIES,
        default=None,
        help="Optional Head-1B set decode utility ('bayes_f1', 'u14'/'u_1_4', or 'u_lambda_beta').",
    )
    p_route.add_argument(
        "--utility-lambda",
        type=float,
        default=None,
        help="Exact-match weight lambda in [0, 1] for U_{lambda, beta} (default 0.25).",
    )
    p_route.add_argument(
        "--utility-beta",
        type=float,
        default=None,
        help="Recall weight beta > 0 for U_{lambda, beta} (1.0 = u14, 1.50 = recall-weighted).",
    )
    p_route.add_argument("--operating-point", choices=VALID_OPERATING_POINTS, default="id_tau_stop")
    p_route.add_argument("--top-k", type=int, default=None)
    p_route.add_argument("--num-layers", type=int, default=None, help="Truncate top backbone layers (e.g. 24 or 28).")
    p_route.add_argument("--no-set-head", action="store_true", help="Disable Head 1B (route with Head 1A only).")
    p_route.add_argument("--device", default=None)
    p_route.add_argument("--revision", default=None)
    p_route.add_argument("--token", default=None, help="HuggingFace token (or set HF_TOKEN).")
    p_route.add_argument("--local-files-only", action="store_true", default=None)
    p_route.add_argument("--use-flex", action="store_true", default=None)
    p_route.set_defaults(func=_cmd_route)

    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
