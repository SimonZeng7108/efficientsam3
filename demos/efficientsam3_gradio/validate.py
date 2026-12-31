"""Reproducible functional smoke evaluation on the COCO8-seg val folder.

This small set derives from COCO train2017; it is not a held-out scientific
benchmark and does not establish model generalization.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image

from .app import run_request
from .core import Segmenter

# Explicit subset and prompt map from COCO8-seg's documented class taxonomy.
# Every annotated class in the four validation-folder images is evaluated.
CLASSES = {
    0: "person",
    16: "dog",
    17: "horse",
    20: "cow",
    25: "umbrella",
    58: "potted plant",
}
IMAGE_IDS = ("000000000036", "000000000042", "000000000049", "000000000061")


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def read_polygons(label_path, size):
    """Rasterize normalized YOLO polygons using COCO's mask rasterizer."""
    from pycocotools import mask as mask_utils

    width, height = size
    polygons = {}
    for line in label_path.read_text().splitlines():
        if not line.strip():
            continue
        fields = line.split()
        category = int(fields[0])
        coords = np.asarray([float(x) for x in fields[1:]], dtype=float)
        if len(coords) < 6 or len(coords) % 2 or not np.isfinite(coords).all():
            raise ValueError(f"Malformed polygon in {label_path}")
        if ((coords < 0) | (coords > 1)).any():
            raise ValueError(f"Out-of-range normalized polygon in {label_path}")
        coords = (coords.reshape(-1, 2) * [width, height]).ravel().tolist()
        polygons.setdefault(category, []).append(coords)
    merged = {}
    for cls, items in polygons.items():
        rles = mask_utils.frPyObjects(items, height, width)
        merged[cls] = mask_utils.decode(mask_utils.merge(rles)).astype(bool)
    return merged


def main():
    import torch

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument(
        "--dataset", required=True, type=Path, help="Extracted coco8-seg directory"
    )
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    if args.threads < 1:
        parser.error("--threads must be positive")
    torch.set_num_threads(args.threads)
    seg = Segmenter(args.checkpoint, args.device)
    results = []
    for image_id in IMAGE_IDS:
        path = args.dataset / "images" / "val" / (image_id + ".jpg")
        labels = args.dataset / "labels" / "val" / (image_id + ".txt")
        with Image.open(path) as loaded:
            img = loaded.convert("RGB")
        for cls, reference in sorted(read_polygons(labels, img.size).items()):
            gt = Image.fromarray(reference.astype(np.uint8) * 255)
            overlay, mask, rows, report = run_request(
                seg, img, CLASSES[cls], 0.5, 0.45, gt
            )
            # Independent pixel arithmetic on actual returned mask, not internal model tensors.
            binary = np.asarray(mask) > 0
            intersection = int((binary & reference).sum())
            combined = int((binary | reference).sum())
            denom = int(binary.sum() + reference.sum())
            assert np.isclose(
                report["union_iou"], intersection / combined if combined else 1.0
            )
            assert np.isclose(
                report["union_dice"], 2 * intersection / denom if denom else 1.0
            )
            assert overlay.size == mask.size == img.size
            assert len(rows) == report["instances"]
            report.update(
                image_id=image_id,
                category_id=cls,
                reference_pixels=int(reference.sum()),
                image_sha256=sha256_file(path),
                label_sha256=sha256_file(labels),
            )
            results.append(report)
            print(json.dumps(report), flush=True)
    assert len(results) == 8
    payload = {
        "checkpoint_sha256": sha256_file(args.checkpoint),
        "torch": torch.__version__,
        "threads": args.threads,
        "results": results,
        "mean_union_iou": float(np.mean([row["union_iou"] for row in results])),
        "mean_union_dice": float(np.mean([row["union_dice"] for row in results])),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
