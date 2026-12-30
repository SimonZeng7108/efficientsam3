"""Run locally: python -m demos.efficientsam3_gradio.app --checkpoint PATH."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from PIL import Image

from .core import (
    Segmenter,
    binary_reference,
    describe_instances,
    measure_union,
    overlay_image,
    prepare_image,
    union_mask,
)


def run_request(segmenter, image, prompt, threshold, opacity, reference=None):
    """Same callable for the UI, API and headless integration smoke test."""
    image = prepare_image(image)
    ref = binary_reference(reference, image.size) if reference is not None else None
    result = segmenter.predict(image, prompt, threshold)
    merged = union_mask(result)
    summary = {
        "model": "EfficientSAM3 TV-M",
        "device": str(segmenter.device),
        "prompt": prompt.strip(),
        "threshold": float(threshold),
        "image_width": image.width,
        "image_height": image.height,
        "instances": len(result.scores),
        "inference_seconds": round(result.seconds, 4),
        "union_foreground_pixels": int(merged.sum()),
    }
    if ref is not None:
        summary.update(measure_union(merged, ref))
    return (
        overlay_image(image, result, opacity),
        Image.fromarray(merged.astype(np.uint8) * 255),
        describe_instances(result),
        summary,
    )


def build_demo(segmenter):
    import gradio as gr

    def predict(image, prompt, threshold, opacity, reference):
        try:
            return run_request(segmenter, image, prompt, threshold, opacity, reference)
        except (ValueError, FileNotFoundError) as exc:
            raise gr.Error(str(exc)) from exc

    with gr.Blocks(title="EfficientSAM3 TV-M") as demo:
        gr.Markdown(
            "# EfficientSAM3 · concept segmentation\n"
            "Run the released TV-M checkpoint on a short text concept. "
            "Confidence is a model score, not a calibrated probability. "
            "This research demo is not a clinical decision tool."
        )
        with gr.Row():
            with gr.Column():
                image = gr.Image(
                    type="pil", label="Input image (≤2 megapixels)", sources=["upload"]
                )
                prompt = gr.Textbox(label="Concept", value="dog", max_lines=1)
                threshold = gr.Slider(
                    0, 1, value=0.5, step=0.01, label="Confidence threshold"
                )
                opacity = gr.Slider(
                    0, 1, value=0.45, step=0.05, label="Mask overlay opacity"
                )
                reference = gr.Image(
                    type="pil",
                    image_mode="RGB",
                    label="Optional binary reference mask",
                    sources=["upload"],
                )
                go = gr.Button("Segment concept", variant="primary")
            with gr.Column():
                overlay = gr.Image(label="Instance overlay", format="png")
                mask = gr.Image(label="Union mask (download PNG)", format="png")
                table = gr.Dataframe(
                    headers=[
                        "Instance",
                        "Confidence",
                        "Area (px)",
                        "x0",
                        "y0",
                        "x1",
                        "y1",
                    ],
                    datatype=["number"] * 7,
                    interactive=False,
                    label="Instances (boxes in original image coordinates)",
                )
                summary = gr.JSON(label="Results and optional union-mask agreement")
        go.click(
            predict,
            [image, prompt, threshold, opacity, reference],
            [overlay, mask, table, summary],
            api_name="segment",
            concurrency_limit=1,
        )
    return demo


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument(
        "--device", default="cpu", choices=["auto", "cpu", "cuda", "mps"]
    )
    parser.add_argument("--port", type=int, default=7860)
    args = parser.parse_args()
    segmenter = Segmenter(args.checkpoint, args.device)
    build_demo(segmenter).queue(default_concurrency_limit=1).launch(
        server_name="127.0.0.1",
        server_port=args.port,
        share=False,
        max_file_size="20mb",
        show_error=False,
    )


if __name__ == "__main__":
    main()
