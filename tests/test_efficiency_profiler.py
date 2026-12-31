"""Unit tests for sam3.eval.efficiency_profiler and cross-platform io_utils device placement."""

from __future__ import annotations

import json
import os
import sys
from types import SimpleNamespace

import pytest
import torch
from torch import nn

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "sam3"))
sys.path.insert(0, os.path.join(ROOT, "eval"))

import benchmark_efficiency
from sam3.eval import efficiency_profiler
from sam3.eval.efficiency_profiler import (
    count_parameter_breakdown,
    format_benchmark_markdown,
    profile_callable,
    save_benchmark_json,
)


class _ToyVLModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.vision_backbone = nn.Conv2d(3, 8, kernel_size=3, padding=1)
        self.language_backbone = nn.Linear(16, 8)
        self.transformer = nn.Linear(8, 8)
        self.seg_head = nn.Linear(8, 1)

    def forward(self, x):
        return self.vision_backbone(x)


def test_parameter_breakdown_matches_exact_counts():
    model = _ToyVLModel()
    info = count_parameter_breakdown(model, baseline_params=1000)

    expected_vision = sum(p.numel() for p in model.vision_backbone.parameters())
    expected_text = sum(p.numel() for p in model.language_backbone.parameters())
    expected_decoder = sum(p.numel() for p in model.transformer.parameters())
    expected_other = sum(p.numel() for p in model.seg_head.parameters())

    assert info["vision_params"] == expected_vision
    assert info["text_params"] == expected_text
    assert info["decoder_params"] == expected_decoder
    assert info["other_params"] == expected_other
    assert info["total_params"] == expected_vision + expected_text + expected_decoder + expected_other
    assert info["trainable_params"] == info["total_params"]
    assert info["compression_vs_baseline_pct"] == pytest.approx(
        (1.0 - info["total_params"] / 1000.0) * 100.0
    )


def test_profile_callable_cpu_and_reporting(tmp_path):
    model = _ToyVLModel().eval()
    x = torch.randn(1, 3, 32, 32)
    res = profile_callable(
        fn=lambda: model(x),
        name="toy-cpu",
        device="cpu",
        dtype="float32",
        warmup_runs=2,
        timed_runs=6,
        model=model,
    )

    assert res.mean_ms > 0.0
    assert res.min_ms <= res.median_ms <= res.p95_ms <= res.max_ms
    assert res.fps == pytest.approx(1000.0 / res.mean_ms)
    assert res.total_params == sum(p.numel() for p in model.parameters())

    md = format_benchmark_markdown([res])
    assert "| Variant | Device |" in md
    assert "toy-cpu" in md

    out_json = tmp_path / "bench.json"
    save_benchmark_json([res], str(out_json))
    assert out_json.exists()
    data = json.loads(out_json.read_text(encoding="utf-8"))
    assert len(data["results"]) == 1
    assert data["results"][0]["name"] == "toy-cpu"
    assert "torch_version" in data["environment"]


def test_batched_benchmark_reports_images_per_second(monkeypatch, tmp_path):
    monkeypatch.setattr(benchmark_efficiency, "_build_backbone_variant", lambda *_: nn.Identity())
    # Two batches of four images, taking 125 and 375 ms. No wall-clock assumptions.
    ticks = iter([0.0, 0.125, 1.0, 1.375])
    monkeypatch.setattr(efficiency_profiler, "time", SimpleNamespace(perf_counter=lambda: next(ticks)))
    (result,) = benchmark_efficiency.run_benchmark(
        ["test:identity"], device_str="cpu", imgsz=8, batch_size=4, warmup_runs=0, timed_runs=2
    )

    assert result.mean_ms == 250.0
    assert result.fps == 16.0
    assert "| 16.00 |" in format_benchmark_markdown([result])
    output = tmp_path / "batched.json"
    save_benchmark_json([result], str(output))
    saved = json.loads(output.read_text())["results"][0]
    assert saved["extra"]["batch_size"] == 4
    assert saved["fps"] == 16.0


@pytest.mark.parametrize("batch_size", [0, -1])
def test_benchmark_rejects_invalid_batch_size(batch_size):
    with pytest.raises(ValueError, match="batch_size"):
        benchmark_efficiency.run_benchmark(["test:identity"], device_str="cpu", batch_size=batch_size)
    with pytest.raises(ValueError, match="batch_size"):
        profile_callable(lambda: None, device="cpu", batch_size=batch_size)


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="Apple Silicon MPS not available")
def test_profile_callable_mps_live():
    model = _ToyVLModel().to("mps").eval()
    x = torch.randn(1, 3, 64, 64, device="mps")
    res = profile_callable(
        fn=lambda: model(x),
        name="toy-mps",
        device="mps",
        dtype="float32",
        warmup_runs=2,
        timed_runs=5,
        model=model,
    )
    assert res.device == "mps"
    assert res.mean_ms > 0.0
    assert res.fps > 0.0
    assert res.peak_memory_mb >= 0.0


def test_io_utils_load_dummy_video_respects_cross_platform_device():
    from sam3.device import get_device
    from sam3.model.io_utils import load_dummy_video

    imgs_cpu, h, w = load_dummy_video(image_size=32, offload_video_to_cpu=True, num_frames=2)
    assert imgs_cpu.device.type == "cpu"
    assert imgs_cpu.shape == (2, 3, 32, 32)
    assert (h, w) == (480, 640)

    imgs_dev, _, _ = load_dummy_video(image_size=32, offload_video_to_cpu=False, num_frames=2)
    assert imgs_dev.device.type == get_device().type
