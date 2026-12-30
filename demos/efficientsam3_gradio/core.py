"""Headless inference and presentation logic shared by the demo and smoke test."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from threading import Lock
from time import perf_counter

import numpy as np
from PIL import Image, ImageOps

MAX_PIXELS = 2_000_000
PALETTE = np.array(
    [
        (239, 68, 68),
        (34, 197, 94),
        (59, 130, 246),
        (245, 158, 11),
        (168, 85, 247),
        (6, 182, 212),
    ],
    dtype=np.float32,
)


@dataclass(frozen=True)
class Prediction:
    masks: np.ndarray  # N, H, W bool, descending score
    scores: np.ndarray  # N
    boxes: np.ndarray  # N, 4, original image pixels, xyxy
    seconds: float


def prepare_image(image: Image.Image) -> Image.Image:
    if image is None:
        raise ValueError("Upload an image first.")
    image = ImageOps.exif_transpose(image)
    if image.width * image.height > MAX_PIXELS:
        raise ValueError("Image exceeds 2 megapixels; resize it before uploading.")
    return image.convert("RGB")


def prediction_from_state(
    state: dict, size: tuple[int, int], seconds: float
) -> Prediction:
    """Normalize upstream (N,1,H,W) output, preserving score/mask/box association."""
    masks = state["masks"].detach().cpu().numpy()
    scores = state["scores"].detach().float().cpu().numpy()
    boxes = state["boxes"].detach().float().cpu().numpy()
    width, height = size
    if masks.ndim == 4 and masks.shape[1] == 1:
        masks = masks[:, 0]
    if masks.ndim != 3 or masks.shape[1:] != (height, width):
        raise ValueError(f"Unexpected mask shape: {masks.shape}")
    n = masks.shape[0]
    if scores.shape != (n,) or boxes.shape != (n, 4):
        raise ValueError("Mask, score and box counts do not agree.")
    if not np.isfinite(scores).all() or not np.isfinite(boxes).all():
        raise ValueError("Model produced non-finite scores or boxes.")
    if ((scores < 0) | (scores > 1)).any():
        raise ValueError("Model produced scores outside [0, 1].")
    if masks.dtype != np.bool_:
        raise ValueError("Expected binary masks from Sam3Processor.")
    order = np.argsort(-scores, kind="stable")
    return Prediction(masks[order], scores[order], boxes[order], float(seconds))


def union_mask(prediction: Prediction) -> np.ndarray:
    return prediction.masks.any(axis=0)


def overlay_image(
    image: Image.Image, prediction: Prediction, opacity: float = 0.45
) -> Image.Image:
    """Paint low-confidence masks first so the top instance remains visible."""
    if not 0 <= opacity <= 1:
        raise ValueError("Opacity must be between 0 and 1.")
    rgb = np.asarray(image.convert("RGB")).astype(np.float32)
    original = rgb.copy()
    for i in reversed(range(len(prediction.scores))):
        mask = prediction.masks[i]
        rgb[mask] = (1 - opacity) * original[mask] + opacity * PALETTE[i % len(PALETTE)]
    return Image.fromarray(np.rint(rgb).astype(np.uint8))


def binary_reference(image: Image.Image, size: tuple[int, int]) -> np.ndarray:
    """Require a genuine binary annotation, not an arbitrary grey/color image."""
    if image.size != size:
        raise ValueError(
            "Reference mask dimensions must match the input image exactly."
        )
    array = np.asarray(image.convert("RGB"))
    if not np.array_equal(array[..., 0], array[..., 1]) or not np.array_equal(
        array[..., 0], array[..., 2]
    ):
        raise ValueError("Reference mask must be black and white.")
    gray = array[..., 0]
    values = set(np.unique(gray).tolist())
    if not (values <= {0, 255} or values <= {0, 1}):
        raise ValueError("Reference mask must contain only 0/255 or 0/1 pixel values.")
    return gray != 0


def measure_union(pred: np.ndarray, ref: np.ndarray) -> dict[str, float]:
    # Reuse the existing repository metrics, not an alternative implementation.
    from sam3.eval.segmentation_metrics import compute_mask_dice, compute_mask_iou

    if pred.shape != ref.shape:
        raise ValueError("Prediction and reference dimensions differ.")
    return {
        "union_iou": compute_mask_iou(pred, ref),
        "union_dice": compute_mask_dice(pred, ref),
    }


def describe_instances(prediction: Prediction) -> list[list]:
    return [
        [
            i + 1,
            round(float(score), 6),
            int(mask.sum()),
            *[round(float(x), 2) for x in box],
        ]
        for i, (mask, score, box) in enumerate(
            zip(prediction.masks, prediction.scores, prediction.boxes)
        )
    ]


class Segmenter:
    """One preloaded model, independent request state, serialize inference."""

    def __init__(self, checkpoint: str | Path, device: str = "cpu"):
        import torch
        from sam3.device import get_device
        from sam3.model.sam3_image_processor import Sam3Processor
        from sam3.model_builder import build_efficientsam3_image_model

        checkpoint = Path(checkpoint).expanduser()
        if not checkpoint.is_file():
            raise FileNotFoundError(checkpoint)
        self.device = get_device() if device == "auto" else torch.device(device)
        if self.device.type == "cuda" and not torch.cuda.is_available():
            raise ValueError("CUDA requested but unavailable.")
        if self.device.type == "mps" and not torch.backends.mps.is_available():
            raise ValueError("MPS requested but unavailable.")
        # Official TV-M Stage-3 checkpoint, not the teacher SAM3 or LiteText-only model.
        self.model = build_efficientsam3_image_model(
            checkpoint_path=str(checkpoint),
            device=self.device,
            eval_mode=True,
            load_from_HF=False,
            enable_segmentation=True,
            enable_inst_interactivity=False,
            compile=False,
            backbone_type="tinyvit",
            model_name="11m",
            text_encoder_type="MobileCLIP-S0",
            text_encoder_context_length=16,
        )
        self._processor_cls = Sam3Processor
        self._lock = Lock()

    def predict(self, image: Image.Image, prompt: str, threshold: float) -> Prediction:
        import torch
        from sam3.device import (
            get_autocast_device_type,
            get_autocast_dtype,
            synchronize_device,
        )

        image = prepare_image(image)
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError("Enter a nonempty concept prompt.")
        if len(prompt) > 200:
            raise ValueError("Use a short concept prompt (at most 200 characters).")
        if not np.isfinite(threshold) or not 0 <= threshold <= 1:
            raise ValueError("Confidence threshold must be between 0 and 1.")
        # Do not silently truncate a concept at the encoder's 16-token limit.
        tokenizer = self.model.backbone.language_backbone.tokenizer
        token_count = len(tokenizer.encode(prompt.strip())) + 2  # start/end tokens
        if token_count > self.model.backbone.language_backbone.context_length:
            raise ValueError(
                "Prompt exceeds TV-M's 16-token context; shorten the concept."
            )
        with self._lock, torch.inference_mode():
            processor = self._processor_cls(
                self.model, device=self.device, confidence_threshold=float(threshold)
            )
            amp = (
                torch.autocast(
                    get_autocast_device_type(self.device),
                    dtype=get_autocast_dtype(self.device),
                )
                if self.device.type in ("cuda", "mps")
                else torch.no_grad()
            )
            synchronize_device(self.device)
            start = perf_counter()
            with amp:
                state = processor.set_image(image)
                state = processor.set_text_prompt(prompt.strip(), state)
            synchronize_device(self.device)
            return prediction_from_state(state, image.size, perf_counter() - start)
