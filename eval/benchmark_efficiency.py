"""Reproducible cross-platform (CUDA / Apple Silicon MPS / CPU) latency and memory benchmark CLI.

Examples:
    # Benchmark EfficientSAM3 student vision backbones on the best local device (CUDA/MPS/CPU)
    python eval/benchmark_efficiency.py --variants efficientvit:b0 repvit:m1.1 tinyvit:11m --imgsz 504 --runs 10

    # Save reproducible JSON and Markdown summary
    python eval/benchmark_efficiency.py --variants efficientvit:b0 --device mps --output-json bench_mps.json
"""

from __future__ import annotations

import argparse
import os
import sys

import torch

# Allow running directly from repository root
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "sam3"))

from sam3.device import get_device
from sam3.eval.efficiency_profiler import (
    ProfileResult,
    format_benchmark_markdown,
    profile_callable,
    save_benchmark_json,
)


def _build_backbone_variant(backbone_type: str, model_name: str):
    """Build a standalone student vision encoder backbone without requiring external checkpoints."""
    from sam3.model_builder import _create_student_vision_backbone

    return _create_student_vision_backbone(
        backbone_type=backbone_type,
        model_name=model_name,
        enable_inst_interactivity=False,
    )


def run_benchmark(
    variants: list[str],
    device_str: str | None = None,
    imgsz: int = 504,
    batch_size: int = 1,
    dtype_str: str = "float32",
    warmup_runs: int = 3,
    timed_runs: int = 10,
) -> list[ProfileResult]:
    """Run synchronized forward-pass latency and memory benchmarks across variants."""
    if batch_size < 1:
        raise ValueError(f"batch_size must be >= 1, got {batch_size}")
    target_device = get_device() if device_str is None else torch.device(device_str)
    dtype_map = {
        "float32": torch.float32,
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
    }
    if dtype_str not in dtype_map:
        raise ValueError(f"Unsupported dtype '{dtype_str}'. Choose from: {list(dtype_map)}")
    dtype = dtype_map[dtype_str]

    results: list[ProfileResult] = []
    for spec in variants:
        if ":" not in spec:
            raise ValueError(f"Variant must use '<backbone>:<model_name>' format, got '{spec}'")
        backbone_type, model_name = spec.split(":", 1)
        model = _build_backbone_variant(backbone_type, model_name).to(device=target_device, dtype=dtype).eval()
        dummy_input = torch.randn(batch_size, 3, imgsz, imgsz, device=target_device, dtype=dtype)

        res = profile_callable(
            fn=lambda m=model, x=dummy_input: m(x),
            name=f"{backbone_type}:{model_name} ({imgsz}px)",
            device=target_device,
            dtype=dtype_str,
            warmup_runs=warmup_runs,
            timed_runs=timed_runs,
            model=model,
            batch_size=batch_size,
            extra={"imgsz": imgsz, "batch_size": batch_size},
        )
        results.append(res)
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark EfficientSAM3 latency and memory across CUDA/MPS/CPU.")
    parser.add_argument(
        "--variants",
        nargs="+",
        default=["efficientvit:b0"],
        help="Backbone variants in '<backbone_type>:<model_name>' format (e.g., efficientvit:b0 repvit:m1.1 tinyvit:11m)",
    )
    parser.add_argument("--device", type=str, default=None, help="Target device ('cuda', 'mps', 'cpu'; default: auto)")
    parser.add_argument("--imgsz", type=int, default=504, help="Input image resolution (default: 504)")
    parser.add_argument("--batch-size", type=int, default=1, help="Batch size (default: 1)")
    parser.add_argument("--dtype", type=str, default="float32", choices=["float32", "float16", "bfloat16"])
    parser.add_argument("--warmup", type=int, default=3, help="Number of warmup iterations (default: 3)")
    parser.add_argument("--runs", type=int, default=10, help="Number of timed iterations (default: 10)")
    parser.add_argument("--output-json", type=str, default=None, help="Optional path to write JSON benchmark report")
    args = parser.parse_args()

    results = run_benchmark(
        variants=args.variants,
        device_str=args.device,
        imgsz=args.imgsz,
        batch_size=args.batch_size,
        dtype_str=args.dtype,
        warmup_runs=args.warmup,
        timed_runs=args.runs,
    )

    print("\n" + format_benchmark_markdown(results) + "\n")
    if args.output_json:
        out = save_benchmark_json(results, args.output_json)
        print(f"Saved JSON report to: {out}")


if __name__ == "__main__":
    main()
