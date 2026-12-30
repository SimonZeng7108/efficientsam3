"""Unit tests for cross-platform device utilities, model_builder MPS placement, and LiteText pos-embed alignment."""

from __future__ import annotations

import os
import sys

import pytest
import torch
from torch import nn

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "sam3"))

from sam3.backbones.mobile_clip import MobileCLIPTextTransformer
from sam3.device import (
    get_autocast_device_type,
    get_autocast_dtype,
    get_device,
    get_device_memory_stats,
    synchronize_device,
)


def _make_tiny_mobileclip_cfg(context_length: int = 77) -> dict:
    return {
        "context_length": context_length,
        "vocab_size": 128,
        "dim": 32,
        "ffn_multiplier_per_layer": 2.0,
        "n_heads_per_layer": 4,
        "n_transformer_layers": 1,
        "norm_layer": "layer_norm",
        "model_name": "base",
        "causal_masking": True,
        "no_pos_embedding": False,
        "no_scale_embedding": True,
        "embed_dropout": 0.0,
    }


def test_device_utilities_cpu_and_autocast():
    dev = get_device()
    assert dev.type in ("cuda", "mps", "cpu")
    assert get_autocast_device_type("cuda") == "cuda"
    assert get_autocast_device_type("mps") == "mps"
    assert get_autocast_device_type("cpu") == "cpu"
    assert get_autocast_device_type(torch.device("cpu")) == "cpu"

    assert get_autocast_dtype("mps") == torch.float16
    assert get_autocast_dtype("cuda") == torch.bfloat16
    assert get_autocast_dtype("cpu") == torch.bfloat16

    synchronize_device("cpu")
    stats = get_device_memory_stats("cpu")
    assert set(stats.keys()) == {"allocated_bytes", "reserved_bytes", "peak_allocated_bytes"}
    assert stats["allocated_bytes"] >= 0


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="Apple Silicon MPS not available")
def test_device_utilities_mps_live():
    dev = torch.device("mps")
    x = torch.randn(4, 4, device=dev)
    _ = x @ x
    synchronize_device(dev)
    stats = get_device_memory_stats(dev)
    assert stats["allocated_bytes"] >= 0
    assert stats["peak_allocated_bytes"] >= stats["allocated_bytes"]


def test_mobileclip_resize_pos_embed_shrink_and_expand():
    enc = MobileCLIPTextTransformer(cfg=_make_tiny_mobileclip_cfg(context_length=77), projection_dim=32)
    orig = enc.positional_embedding.pos_embed.pos_embed.detach().clone()
    assert orig.shape == (1, 1, 77, 32)

    # Shrink 77 -> 16
    enc.resize_pos_embed(16)
    shrunk = enc.positional_embedding.pos_embed.pos_embed
    assert shrunk.shape == (1, 1, 16, 32)
    assert enc.positional_embedding.pos_embed.num_embeddings == 16
    assert torch.allclose(shrunk, orig[:, :, :16, :])

    # Expand 16 -> 32 (preserves first 16 tokens, zero-pads remainder)
    enc.resize_pos_embed(32)
    expanded = enc.positional_embedding.pos_embed.pos_embed
    assert expanded.shape == (1, 1, 32, 32)
    assert enc.positional_embedding.pos_embed.num_embeddings == 32
    assert torch.allclose(expanded[:, :, :16, :], orig[:, :, :16, :])
    assert torch.allclose(expanded[:, :, 16:, :], torch.zeros(1, 1, 16, 32))


def test_align_student_text_pos_embed_fixes_issue_50():
    """Verify loading a ctx=16 LiteText checkpoint into a ctx=77 initialized model succeeds without RuntimeError."""
    from sam3.model_builder import _align_student_text_pos_embed

    class DummyLangBackbone(nn.Module):
        def __init__(self, ctx_len: int):
            super().__init__()
            self.context_length = ctx_len
            self.encoder = MobileCLIPTextTransformer(
                cfg=_make_tiny_mobileclip_cfg(context_length=ctx_len), projection_dim=32
            )

        def set_context_length(self, new_len: int):
            self.context_length = new_len
            self.encoder.resize_pos_embed(new_len)

    class DummyBackbone(nn.Module):
        def __init__(self, ctx_len: int):
            super().__init__()
            self.language_backbone = DummyLangBackbone(ctx_len)

    class DummyImageModel(nn.Module):
        def __init__(self, ctx_len: int):
            super().__init__()
            self.backbone = DummyBackbone(ctx_len)

    # Simulate ctx=16 saved checkpoint loaded into ctx=77 model (Issue #50 scenario)
    ckpt_model = DummyImageModel(ctx_len=16)
    ckpt_sd = ckpt_model.state_dict()

    target_model = DummyImageModel(ctx_len=77)
    _align_student_text_pos_embed(target_model, ckpt_sd)
    missing, unexpected = target_model.load_state_dict(ckpt_sd, strict=True)
    assert missing == []
    assert unexpected == []
    assert target_model.backbone.language_backbone.context_length == 16
    assert target_model.backbone.language_backbone.encoder.positional_embedding.pos_embed.pos_embed.shape == (
        1,
        1,
        16,
        32,
    )


def test_setup_device_and_mode_moves_model_to_requested_device():
    from sam3.model_builder import _setup_device_and_mode

    mod = nn.Linear(4, 4)
    mod.train()
    out = _setup_device_and_mode(mod, device="cpu", eval_mode=True)
    assert not out.training
    assert next(out.parameters()).device.type == "cpu"

    if torch.backends.mps.is_available():
        mod_mps = nn.Linear(4, 4)
        out_mps = _setup_device_and_mode(mod_mps, device="mps", eval_mode=True)
        assert not out_mps.training
        assert next(out_mps.parameters()).device.type == "mps"
