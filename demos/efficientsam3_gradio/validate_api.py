"""Check the real Gradio endpoint (run the app first, on localhost)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image

from .validate import read_polygons


def main():
    from gradio_client import Client, handle_file

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=7860)
    parser.add_argument("--dataset", required=True, type=Path)
    args = parser.parse_args()
    image_path = args.dataset / "images/val/000000000036.jpg"
    labels_path = args.dataset / "labels/val/000000000036.txt"
    with Image.open(image_path) as img:
        size = img.size
    reference = read_polygons(labels_path, size)[0]
    client = Client(f"http://127.0.0.1:{args.port}", verbose=False)

    with TemporaryDirectory() as tmp:
        reference_path = Path(tmp) / "reference.png"
        Image.fromarray(reference.astype(np.uint8) * 255).save(reference_path)
        # Explicit maximal threshold should yield an empty output, after a positive
        # request, exercising both Gradio serialization and request-state isolation.
        for threshold in (0.5, 1.0):
            overlay, mask, table, report = client.predict(
                handle_file(str(image_path)),
                "person",
                threshold,
                0.45,
                handle_file(str(reference_path)),
                api_name="/segment",
            )
            with Image.open(mask) as mask_image, Image.open(overlay) as overlay_image:
                assert mask_image.size == overlay_image.size == size
                binary = np.asarray(mask_image.convert("L")) > 0
            assert int(binary.sum()) == report["union_foreground_pixels"]
            assert len(table["data"]) == report["instances"]
            union = int((binary | reference).sum())
            intersections = int((binary & reference).sum())
            assert np.isclose(report["union_iou"], intersections / union)
            if threshold == 1.0:
                assert not binary.any() and report["instances"] == 0
            else:
                assert binary.any() and report["instances"] > 0
            print(json.dumps(report, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
