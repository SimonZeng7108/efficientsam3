"""Cross-platform latency, throughput, memory, and parameter-breakdown profiler for EfficientSAM3.

Supports CUDA, Apple Silicon MPS, and CPU with synchronized timing, warmup runs,
percentile latency statistics (p50/p90/p95/p99), peak memory reporting, and
reproducible JSON / Markdown benchmark outputs.
"""

from __future__ import annotations

import json
import os
import platform
import time
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
import torch
from torch import nn

from sam3.device import get_device, get_device_memory_stats, synchronize_device

# Reference parameter count for full ImageSAM3 (861.5M, matching README Model Zoo)
IMAGESAM3_BASELINE_PARAMS = 861_500_000


@dataclass
class ProfileResult:
    """Structured benchmark measurements for a profiled model or component."""

    name: str
    device: str
    dtype: str
    warmup_runs: int
    timed_runs: int
    mean_ms: float
    std_ms: float
    median_ms: float
    p90_ms: float
    p95_ms: float
    p99_ms: float
    min_ms: float
    max_ms: float
    fps: float
    peak_memory_mb: float
    total_params: int = 0
    trainable_params: int = 0
    compression_vs_sam3_pct: float = 0.0
    extra: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def count_parameter_breakdown(
    model: nn.Module,
    baseline_params: int = IMAGESAM3_BASELINE_PARAMS,
) -> dict[str, Any]:
    """Count parameters grouped by architectural component (Vision, Text, Decoder, Other).

    Matches the breakdown reported in the EfficientSAM3 Model Zoo table.
    """
    buckets = {"vision": 0, "text": 0, "decoder": 0, "other": 0}
    trainable = 0

    for name, param in model.named_parameters():
        numel = int(param.numel())
        if param.requires_grad:
            trainable += numel

        lower = name.lower()
        if "language_backbone" in lower or "text_encoder" in lower or ".text." in lower:
            buckets["text"] += numel
        elif "vision_backbone" in lower or ".visual." in lower or "image_encoder" in lower or "trunk" in lower:
            buckets["vision"] += numel
        elif "transformer" in lower or "decoder" in lower:
            buckets["decoder"] += numel
        else:
            buckets["other"] += numel

    total = sum(buckets.values())
    compression_pct = (1.0 - (total / float(baseline_params))) * 100.0 if baseline_params > 0 else 0.0

    return {
        "vision_params": buckets["vision"],
        "text_params": buckets["text"],
        "decoder_params": buckets["decoder"],
        "other_params": buckets["other"],
        "total_params": total,
        "trainable_params": trainable,
        "total_params_millions": total / 1e6,
        "compression_vs_baseline_pct": compression_pct,
    }


def profile_callable(
    fn: Callable[[], Any],
    name: str = "inference",
    device: str | torch.device | None = None,
    dtype: str = "float32",
    warmup_runs: int = 3,
    timed_runs: int = 20,
    model: nn.Module | None = None,
    extra: dict[str, Any] | None = None,
    *,
    batch_size: int = 1,
) -> ProfileResult:
    """Profile a zero-argument callable with device synchronization and memory tracking.

    Latencies measure one full call (a batch). FPS counts images processed per second.
    """
    if batch_size < 1:
        raise ValueError(f"batch_size must be >= 1, got {batch_size}")
    if warmup_runs < 0:
        raise ValueError(f"warmup_runs must be >= 0, got {warmup_runs}")
    if timed_runs < 1:
        raise ValueError(f"timed_runs must be >= 1, got {timed_runs}")

    target_device = get_device() if device is None else torch.device(device)
    device_type = target_device.type

    if device_type == "cuda" and torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats(target_device)

    # Warmup passes
    with torch.inference_mode():
        for _ in range(warmup_runs):
            fn()
        synchronize_device(target_device)

    latencies_ms: list[float] = []
    peak_bytes = 0

    with torch.inference_mode():
        for _ in range(timed_runs):
            synchronize_device(target_device)
            t0 = time.perf_counter()
            fn()
            synchronize_device(target_device)
            t1 = time.perf_counter()
            latencies_ms.append((t1 - t0) * 1000.0)
            mem = get_device_memory_stats(target_device)
            peak_bytes = max(peak_bytes, int(mem["peak_allocated_bytes"]))

    arr = np.asarray(latencies_ms, dtype=np.float64)
    mean_ms = float(np.mean(arr))
    fps = 1000.0 * batch_size / mean_ms if mean_ms > 0 else 0.0

    total_params = 0
    trainable_params = 0
    compression_pct = 0.0
    if model is not None:
        breakdown = count_parameter_breakdown(model)
        total_params = int(breakdown["total_params"])
        trainable_params = int(breakdown["trainable_params"])
        compression_pct = float(breakdown["compression_vs_baseline_pct"])

    return ProfileResult(
        name=name,
        device=str(target_device),
        dtype=dtype,
        warmup_runs=warmup_runs,
        timed_runs=timed_runs,
        mean_ms=mean_ms,
        std_ms=float(np.std(arr)),
        median_ms=float(np.median(arr)),
        p90_ms=float(np.percentile(arr, 90)),
        p95_ms=float(np.percentile(arr, 95)),
        p99_ms=float(np.percentile(arr, 99)),
        min_ms=float(np.min(arr)),
        max_ms=float(np.max(arr)),
        fps=fps,
        peak_memory_mb=peak_bytes / (1024.0 * 1024.0),
        total_params=total_params,
        trainable_params=trainable_params,
        compression_vs_sam3_pct=compression_pct,
        extra=extra,
    )


def format_benchmark_markdown(results: Sequence[ProfileResult]) -> str:
    """Format a sequence of ProfileResult entries as a publication-ready Markdown table."""
    lines = [
        "| Variant | Device | Dtype | Params (M) | Mean (ms/batch) | Median (ms/batch) | P95 (ms/batch) | FPS (images/s) | Peak Mem (MiB) |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for r in results:
        params_m = f"{r.total_params / 1e6:.2f}" if r.total_params > 0 else "-"
        lines.append(
            f"| {r.name} | {r.device} | {r.dtype} | {params_m} | "
            f"{r.mean_ms:.2f} | {r.median_ms:.2f} | {r.p95_ms:.2f} | {r.fps:.2f} | {r.peak_memory_mb:.1f} |"
        )
    return "\n".join(lines)


def save_benchmark_json(results: Sequence[ProfileResult], output_path: str) -> str:
    """Save profiling results with reproducible environment metadata to JSON."""
    parent = os.path.dirname(os.path.abspath(output_path))
    if parent:
        os.makedirs(parent, exist_ok=True)

    payload = {
        "environment": {
            "python_version": platform.python_version(),
            "platform": platform.platform(),
            "machine": platform.machine(),
            "torch_version": torch.__version__,
            "cuda_available": torch.cuda.is_available(),
            "mps_available": torch.backends.mps.is_available(),
        },
        "results": [r.to_dict() for r in results],
    }
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    return output_path
