"""Tests for packed W4/W8 runtime loader (Scry v2.1 and layer-truncated) & zero external repo imports."""

from __future__ import annotations

import ast
import re
from pathlib import Path

import pytest
import torch

from scry_router import (
    PackedInt4Embedding,
    PackedInt4Linear,
    PackedInt8Linear,
    ScryModel,
    ScryRouter,
)
from scry_router.quantization import dequantize_int4_asym
from tests.conftest import (
    make_sample_candidates,
    make_tiny_scry_model,
    write_test_packed_checkpoint,
)


def test_packed_int4_int8_and_embedding_forward_shapes() -> None:
    lin4 = PackedInt4Linear(in_features=64, out_features=32, group_size=32)
    x = torch.randn(4, 64, dtype=torch.bfloat16)
    assert lin4(x).shape == (4, 32)
    w = dequantize_int4_asym(lin4.qweight, lin4.scales, lin4.zeros, out_dtype=torch.float32, use_triton=False)
    assert w.shape == (32, 64)

    lin8 = PackedInt8Linear(in_features=64, out_features=32)
    assert lin8(x).shape == (4, 32)

    emb4 = PackedInt4Embedding(num_embeddings=64, embedding_dim=32, group_size=16, sentinel_ids=(60, 61, 62, 63))
    emb4.sentinel_weights.fill_(2.5)
    out = emb4(torch.tensor([[1, 60, 63]], dtype=torch.long))
    assert out.shape == (1, 3, 32)
    torch.testing.assert_close(out[0, 1], torch.full((32,), 2.5, dtype=torch.bfloat16))
    torch.testing.assert_close(out[0, 2], torch.full((32,), 2.5, dtype=torch.bfloat16))
    # Empty input_ids tensor returns cleanly shaped empty embedding tensor
    out_empty = emb4(torch.zeros((1, 0), dtype=torch.long))
    assert out_empty.shape == (1, 0, 32)


@pytest.mark.parametrize("use_set_head", [True, False])
def test_load_packed_w4w8_checkpoint_and_layer_truncation(use_set_head: bool, tmp_path: Path) -> None:
    model = make_tiny_scry_model(
        use_set_head=use_set_head,
        num_hidden_layers=12,
        hidden_size=32,
        intermediate_size=64,
        vocab_size=256,
        seed=77,
    )
    qdir = write_test_packed_checkpoint(model, tmp_path / f"packed_sh_{int(use_set_head)}", group_size=16)

    cands = make_sample_candidates(9)
    q = "Where was Christopher Nolan born?"

    loaded = ScryRouter.from_pretrained(
        qdir,
        quantization="auto",
        tokenizer=model.tokenizer,
        local_files_only=True,
    )
    assert loaded.version == "v2.1"
    assert loaded.quantization == "int4"
    assert loaded.num_layers == 12
    assert loaded.model.backbone.embed_tokens.qweight.dtype == torch.uint8
    assert loaded.model.backbone.embed_tokens.scales.dtype == torch.float32
    emb_out = loaded.model.backbone.embed_tokens(torch.tensor([[1, 2]], dtype=torch.long))
    assert emb_out.dtype == torch.float32
    res = loaded.route(q, cands)
    assert len(res.scores) == 9 and len(res.selected_indices) >= 1

    # Direct ScryModel.from_checkpoint auto-dispatches packed W4/W8 checkpoints too
    direct_model = ScryModel.from_checkpoint(
        qdir,
        tokenizer=model.tokenizer,
        local_files_only=True,
    )
    assert direct_model.version == "v2.1"
    direct_pred = direct_model.predict_pool(q, cands)
    torch.testing.assert_close(
        torch.tensor(direct_pred["scores"]), torch.tensor(res.scores), atol=1e-5, rtol=1e-5
    )

    # Dynamic top-layer truncation on packed W4/W8 checkpoint
    loaded_trunc = ScryRouter.from_pretrained(
        qdir,
        quantization="auto",
        tokenizer=model.tokenizer,
        local_files_only=True,
        num_layers=8,
    )
    assert loaded_trunc.num_layers == 8
    assert loaded_trunc.memory_footprint_mb()["total_bytes"] < loaded.memory_footprint_mb()["total_bytes"]
    res_t = loaded_trunc.route(q, cands)
    assert len(res_t.scores) == 9 and len(res_t.selected_indices) >= 1


def test_packed_checkpoint_float16_keeps_fp32_rope_and_missing_set_head_raises(tmp_path: Path) -> None:
    model_no_set = make_tiny_scry_model(
        use_set_head=False,
        num_hidden_layers=12,
        hidden_size=32,
        intermediate_size=64,
        vocab_size=256,
        seed=89,
    )
    qdir = write_test_packed_checkpoint(model_no_set, tmp_path / "packed_fp16", group_size=16)

    loaded_fp16 = ScryRouter.from_pretrained(
        qdir,
        quantization="auto",
        dtype=torch.float16,
        tokenizer=model_no_set.tokenizer,
        local_files_only=True,
    )
    rope = loaded_fp16.model.backbone.rotary_emb
    assert rope.inv_freq.dtype == torch.float32

    with pytest.raises(FileNotFoundError, match="scry_set_head.pt"):
        ScryRouter.from_pretrained(
            qdir,
            quantization="auto",
            tokenizer=model_no_set.tokenizer,
            local_files_only=True,
            use_set_head=True,
        )


def test_package_has_zero_dependencies_on_experiment_repos() -> None:
    """Verify no source file imports `scry` (experiment repo) or hardcodes home paths."""
    src_root = Path(__file__).resolve().parents[1] / "src" / "scry_router"
    py_files = sorted(src_root.rglob("*.py"))
    assert len(py_files) >= 10
    for pf in py_files:
        text = pf.read_text(encoding="utf-8")
        assert not re.search(r"/home/\w+", text), f"Hardcoded home path found in {pf}"
        tree = ast.parse(text, filename=str(pf))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert alias.name != "scry" and not alias.name.startswith("scry."), (
                        f"Forbidden import {alias.name!r} in {pf}"
                    )
            elif isinstance(node, ast.ImportFrom) and node.module:
                assert node.module != "scry" and not node.module.startswith("scry."), (
                    f"Forbidden import from {node.module!r} in {pf}"
                )
