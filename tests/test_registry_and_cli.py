"""Tests for model registry (Scry v2.1 HF repos), config compatibility, and CLI."""

from __future__ import annotations

import io
import json
from pathlib import Path

import pytest

from scry_router import (
    MODEL_REGISTRY,
    ModelSpec,
    ScryConfig,
    cli,
    get_model_spec,
    list_models,
    register_model,
    resolve_checkpoint_path,
)
from tests.conftest import make_sample_candidates, make_tiny_scry_model, write_test_bf16_checkpoint


def test_registry_has_scry_v21_checkpoints_only() -> None:
    all_specs = list_models()
    repos = {s.repo_id for s in all_specs}
    assert repos == {
        "repne/Scry2.1-0.8B",
        "repne/Scry2.1-0.8B-W4W8",
        "repne/Scry2.1-4B",
        "repne/Scry2.1-4B-W4W8",
    }

    # Removed v1 & v2 presets are not registered
    for old_alias in ("v1", "v1-0.8b", "v1-0.8b-w4w8", "v2", "v2-0.8b", "v2-4b", "v2-4b-w4w8"):
        assert get_model_spec(old_alias) is None

    # Scry v2.1 presets, aliases, and default_calibration_profile == "mixed_1hop"
    spec_21_08 = get_model_spec("v2.1-0.8b")
    spec_21_08_q = get_model_spec("v2.1-0.8b-w4w8")
    spec_21_4b = get_model_spec("v2.1-4b")
    spec_21_4b_q = get_model_spec("v2.1-4b-w4w8")
    assert spec_21_08.repo_id == "repne/Scry2.1-0.8B"
    assert spec_21_08.version == "v2.1"
    assert spec_21_08.size == "0.8B"
    assert spec_21_08.quantization == "none"
    assert spec_21_08.default_calibration_profile == "mixed_1hop"
    assert spec_21_08_q.repo_id == "repne/Scry2.1-0.8B-W4W8"
    assert spec_21_08_q.version == "v2.1"
    assert spec_21_08_q.size == "0.8B"
    assert spec_21_08_q.quantization == "int4"
    assert spec_21_08_q.default_calibration_profile == "mixed_1hop"
    assert spec_21_4b.repo_id == "repne/Scry2.1-4B"
    assert spec_21_4b.version == "v2.1"
    assert spec_21_4b.size == "4B"
    assert spec_21_4b.quantization == "none"
    assert spec_21_4b.default_calibration_profile == "mixed_1hop"
    assert spec_21_4b_q.repo_id == "repne/Scry2.1-4B-W4W8"
    assert spec_21_4b_q.version == "v2.1"
    assert spec_21_4b_q.size == "4B"
    assert spec_21_4b_q.quantization == "int4"
    assert spec_21_4b_q.default_calibration_profile == "mixed_1hop"
    for alias in (
        "0.8b",
        "v2.1",
        "scry2.1",
        "scry-v2.1",
        "scry2.1-0.8b",
        "scry-v2.1-0.8b",
        "repne/Scry2.1-0.8B",
    ):
        assert get_model_spec(alias) == spec_21_08
    for alias in (
        "0.8b-w4w8",
        "0.8b-int4",
        "v2.1-w4w8",
        "v2.1-0.8b-int4",
        "scry2.1-0.8b-w4w8",
        "scry-v2.1-0.8b-w4w8",
        "Scry2.1-0.8B-W4W8",
        "repne/Scry2.1-0.8B-W4W8",
    ):
        assert get_model_spec(alias) == spec_21_08_q
    for alias in (
        "4b",
        "scry2.1-4b",
        "scry-v2.1-4b",
        "Scry2.1-4B",
        "repne/Scry2.1-4B",
    ):
        assert get_model_spec(alias) == spec_21_4b
    for alias in (
        "4b-w4w8",
        "4b-int4",
        "v2.1-4b-int4",
        "scry2.1-4b-w4w8",
        "scry-v2.1-4b-w4w8",
        "Scry2.1-4B-W4W8",
        "repne/Scry2.1-4B-W4W8",
    ):
        assert get_model_spec(alias) == spec_21_4b_q

    assert len(list_models(version="v2.1")) == 4
    assert set(MODEL_REGISTRY.keys()) == {
        "v2.1-0.8b",
        "v2.1-0.8b-w4w8",
        "v2.1-4b",
        "v2.1-4b-w4w8",
    }


def test_resolve_checkpoint_downloads_via_hub_and_handles_final_subdir(
    tmp_path: Path, monkeypatch
) -> None:
    model = make_tiny_scry_model(use_set_head=True, seed=88)
    parent_dir = tmp_path / "hub_snapshot"
    write_test_bf16_checkpoint(model, parent_dir / "final")

    resolved_local = resolve_checkpoint_path(parent_dir)
    assert resolved_local == parent_dir / "final"

    calls = []

    def _fake_snapshot_download(**kwargs):
        calls.append(kwargs)
        return str(parent_dir)

    import scry_router.registry as reg_mod

    monkeypatch.setattr(reg_mod, "snapshot_download", _fake_snapshot_download)
    resolved_21_4b = resolve_checkpoint_path("v2.1-4b", token="hf_test_token")
    assert resolved_21_4b == parent_dir / "final"
    assert calls[-1]["repo_id"] == "repne/Scry2.1-4B"
    assert calls[-1]["token"] == "hf_test_token"

    resolved_21_08 = resolve_checkpoint_path("v2.1", token="hf_test_token")
    assert resolved_21_08 == parent_dir / "final"
    assert calls[-1]["repo_id"] == "repne/Scry2.1-0.8B"

    resolved_21_08_q = resolve_checkpoint_path("v2.1-0.8b-w4w8", token="hf_test_token")
    assert resolved_21_08_q == parent_dir / "final"
    assert calls[-1]["repo_id"] == "repne/Scry2.1-0.8B-W4W8"

    resolved_21_4b_q = resolve_checkpoint_path("v2.1-4b-w4w8", token="hf_test_token")
    assert resolved_21_4b_q == parent_dir / "final"
    assert calls[-1]["repo_id"] == "repne/Scry2.1-4B-W4W8"

    resolved_repo = resolve_checkpoint_path("repne/Scry2.1-0.8B", revision="main")
    assert resolved_repo == parent_dir / "final"
    assert calls[-1]["repo_id"] == "repne/Scry2.1-0.8B"
    assert calls[-1]["revision"] == "main"


def test_v21_config_json_compatibility_and_legacy_modes_rejected() -> None:
    raw = {
        "model_id": "Qwen/Qwen3.5-4B",
        "order_mode": "cand_bi_fullattn",
        "use_set_head": True,
        "use_rank_emb": False,
        "selective_gdn_mlp_ckpt": True,
        "sentinel_ids": [248300, 248301, 248302, 248303],
        "extra_meta": {"scry_version": "v2.1"},
    }
    cfg = ScryConfig.from_dict(raw)
    assert cfg.scry_version == "v2.1"
    assert cfg.use_set_head is True
    assert cfg.order_mode == "cand_bi_fullattn"

    with pytest.raises(ValueError, match="order_mode"):
        ScryConfig.from_dict({"order_mode": "query_prefix_repeat"})


def test_cli_models_and_info(tmp_path: Path, capsys) -> None:
    rc = cli.main(["models", "--json"])
    assert rc == 0
    out = json.loads(capsys.readouterr().out)
    assert len(out) == 4
    assert {row["repo_id"] for row in out} == {
        "repne/Scry2.1-0.8B",
        "repne/Scry2.1-0.8B-W4W8",
        "repne/Scry2.1-4B",
        "repne/Scry2.1-4B-W4W8",
    }
    by_alias = {row["alias"]: row for row in out}
    assert by_alias["v2.1-4b"]["default_calibration_profile"] == "mixed_1hop"
    assert by_alias["v2.1-4b-w4w8"]["default_calibration_profile"] == "mixed_1hop"
    assert by_alias["v2.1-4b-w4w8"]["quantization"] == "int4"
    assert by_alias["v2.1-0.8b"]["default_calibration_profile"] == "mixed_1hop"
    assert by_alias["v2.1-0.8b-w4w8"]["default_calibration_profile"] == "mixed_1hop"
    assert by_alias["v2.1-0.8b-w4w8"]["quantization"] == "int4"

    model = make_tiny_scry_model(use_set_head=True, num_hidden_layers=12, seed=91)
    ckpt_dir = write_test_bf16_checkpoint(model, tmp_path / "cli_v21_ckpt")

    rc2 = cli.main(["info", str(ckpt_dir)])
    assert rc2 == 0
    info = json.loads(capsys.readouterr().out)
    assert info["scry_version"] == "v2.1"
    assert info["num_layers"] == 12
    assert info["use_set_head"] is True
    assert info["quantization"] == "bf16"
    assert info["has_scry_heads"] is True
    assert info["has_scry_set_head"] is True


def test_register_model_mixed_case_and_tilde_path_resolution(tmp_path: Path, monkeypatch) -> None:
    spec = ModelSpec(
        alias="Custom-MixedCase",
        repo_id="org/custom-scry",
        version="v2.1",
        size="0.8B",
        quantization="none",
    )
    monkeypatch.setitem(MODEL_REGISTRY, spec.alias, spec)
    register_model(spec)
    assert get_model_spec("Custom-MixedCase") == spec
    assert get_model_spec("custom-mixedcase") == spec

    model = make_tiny_scry_model(use_set_head=True, seed=93)
    ckpt_dir = write_test_bf16_checkpoint(model, tmp_path / "my_ckpt")
    monkeypatch.setenv("HOME", str(tmp_path))
    assert resolve_checkpoint_path("~/my_ckpt") == ckpt_dir


def test_cli_route_accepts_list_and_object_on_stdin(tmp_path: Path, monkeypatch, capsys) -> None:
    model = make_tiny_scry_model(use_set_head=False, num_hidden_layers=8, seed=97)
    ckpt_dir = write_test_bf16_checkpoint(model, tmp_path / "cli_route_ckpt")

    # Patch AutoTokenizer.from_pretrained so CLI uses our deterministic MockOffsetTokenizer
    import transformers

    monkeypatch.setattr(
        transformers.AutoTokenizer,
        "from_pretrained",
        staticmethod(lambda *a, **kw: model.tokenizer),
    )

    cands = make_sample_candidates(4)
    # 1. JSON list on stdin with --question
    monkeypatch.setattr(cli.sys, "stdin", io.StringIO(json.dumps(cands)))
    rc1 = cli.main(
        [
            "route",
            str(ckpt_dir),
            "--device",
            "cpu",
            "--local-files-only",
            "--question",
            "Where was Nolan born?",
        ]
    )
    assert rc1 == 0
    out1 = json.loads(capsys.readouterr().out)
    assert len(out1["scores"]) == 4
    assert len(out1["selected_indices"]) >= 1

    # 2. JSON object on stdin
    monkeypatch.setattr(
        cli.sys,
        "stdin",
        io.StringIO(json.dumps({"question": "Where was Nolan born?", "candidates": cands})),
    )
    rc2 = cli.main(["route", str(ckpt_dir), "--device", "cpu", "--local-files-only"])
    assert rc2 == 0
    out2 = json.loads(capsys.readouterr().out)
    assert out2["selected_indices"] == out1["selected_indices"]

    # 3. CLI calibration profile & explicit set-card-bias flags on v2 checkpoint
    model_v2 = make_tiny_scry_model(use_set_head=True, num_hidden_layers=8, seed=99)
    ckpt_v2 = write_test_bf16_checkpoint(model_v2, tmp_path / "cli_route_v2_ckpt")
    monkeypatch.setattr(
        transformers.AutoTokenizer,
        "from_pretrained",
        staticmethod(lambda *a, **kw: model_v2.tokenizer),
    )
    monkeypatch.setattr(
        cli.sys,
        "stdin",
        io.StringIO(json.dumps({"question": "Where was Nolan born?", "candidates": cands})),
    )
    rc3 = cli.main(
        [
            "route",
            str(ckpt_v2),
            "--device",
            "cpu",
            "--local-files-only",
            "--selection-policy",
            "head1b_map",
            "--calibration-profile",
            "mixed_1hop",
            "--set-card-bias",
            "20.0,0.0,0.0,0.0",
        ]
    )
    assert rc3 == 0
    out3 = json.loads(capsys.readouterr().out)
    assert len(out3["selected_indices"]) == 1
