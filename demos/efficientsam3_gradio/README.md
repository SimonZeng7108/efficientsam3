# Local Gradio demo: EfficientSAM3 TV-M

This demo uses the released **EfficientSAM3 TV-M full Stage-3 model**
(TinyViT-11M vision backbone, MobileCLIP-S0, context length 16). It does not
require SAM3 teacher weights, model training, inference API credentials, or
a GPU. CUDA/MPS are optional, but the recorded smoke run is CPU only.

## Install

From the repository root, in a fresh Python 3.12 virtual environment:

```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
# CPU-only PyTorch wheels; omit the index override for an appropriate GPU build.
pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cpu
pip install -r demos/efficientsam3_gradio/requirements.txt
# If your environment uses a SOCKS proxy: pip install "httpx[socks]"
# From the repository root (no need to install Stage-1 training dependencies):
python -m demos.efficientsam3_gradio.app --help
```

Download [the official TV-M weights](https://huggingface.co/Simon7108528/EfficientSAM3/resolve/85b05896928f974e308f889d7ccb2eefc069de98/efficientsam3_ft/efficientsam3_tinyvit.pt)
to a local file (approximately 470 MiB). The checkpoint used in the smoke
run has SHA-256
`3a52c42f975a9562cb656a57aebb60314d7871c3956e4955c91364a8fe3875dc`.
Do not load untrusted checkpoint files.

```bash
python -m demos.efficientsam3_gradio.app --checkpoint /path/to/efficientsam3_tinyvit.pt
```

Open **http://127.0.0.1:7860**. Upload a photo and enter a short concept (e.g.
"dog", "person"). Use the slider to adjust the instance-score threshold.
The service binds to localhost by default and does not create a public
Gradio link. Uploaded images are limited to 20 MB and 2 megapixels.
The model's native encoder context is 16 tokens including start/end tokens;
the demo rejects overlong prompts rather than silently truncating them.

The outputs are a confidence-ordered colored overlay, a downloadable
black/white union mask at original image resolution, a numeric table with
instance confidence, pixel area and original-coordinate boxes, and a
JSON summary with inference time. To compare to an annotation, optionally
upload a binary 0/255 or 0/1 reference image of the same dimensions.
IoU and Dice compare the **union** of predicted instances to the reference
foreground, not instance AP and not calibrated clinical accuracy. Empty
prediction vs. empty reference is agreement 1 by the existing metric
convention. This is a research prototype, not a medical device.

The model is created once. The request processor and its mutable state are
new on every request; inference is serialized to avoid cross-request
state contamination. CPU is the default; use `--device auto`, `cuda` or
`mps` for optional acceleration. No external inference service is used.

## Reproducible validation

```bash
python -m pytest -q tests/test_gradio_demo.py
curl -fL https://github.com/ultralytics/assets/releases/download/v0.0.0/coco8-seg.zip -o /tmp/coco8-seg.zip
unzip /tmp/coco8-seg.zip -d /tmp/coco8
python -m demos.efficientsam3_gradio.validate \
  --checkpoint /path/to/efficientsam3_tinyvit.pt \
  --dataset /tmp/coco8/coco8-seg \
  --out /tmp/efficientsam3-demo-results.json
```

The smoke dataset is [Ultralytics COCO8-Seg](https://docs.ultralytics.com/datasets/segment/coco8-seg/),
a compact subset of COCO train2017. The archive SHA-256 used here is
`82c651abd01d556c77769ea834ebff1e77f76a291463e987fb69b63a87e8eb80`.
It is downloaded separately, not bundled in the contribution. The script
uses **all annotated classes** in the four images in its val folder
(eight image/concept pairs), rasterizes reference polygons with pycocotools,
calls exactly the same request function as the GUI, and independently
checks pixel intersections, union masks, and original-resolution outputs.
This deliberately small functional test is not a held-out performance
benchmark and makes no generalization or clinical performance claim.

For an end-to-end HTTP/API check, keep the local app running in another terminal and run:

```bash
python -m demos.efficientsam3_gradio.validate_api --dataset /tmp/coco8/coco8-seg
```

The two requests check a positive person segmentation and a subsequent empty
output at a strict confidence threshold of 1.0. Both exercise the live Gradio
endpoint, PNG serialization, independent metric arithmetic, and table output.

The source photo/annotation identifiers and hashes, checkpoint hash,
threshold, per-case IoU/Dice and timings are stored in the JSON report.

## Recorded CPU smoke results

Python 3.12.16, PyTorch 2.7.1+cpu, torchvision 0.22.1+cpu, Gradio 5.49.1,
NumPy 2.2.6, SciPy 1.15.3; four PyTorch threads in a shared Linux CPU runtime.
The upstream suite passed 23 tests, with two hardware-dependent skips.
The table retains all eight cases, including missed detections.

| COCO image ID | Concept | Instances | Union IoU | Union Dice | Inference (s) |
|---|---|---:|---:|---:|---:|
| 000000000036 | person | 1 | 0.9017 | 0.9483 | 62.7 |
| 000000000036 | umbrella | 1 | 0.9398 | 0.9690 | 67.5 |
| 000000000042 | dog | 0 | 0.0000 | 0.0000 | 105.9 |
| 000000000049 | person | 2 | 0.1352 | 0.2382 | 121.1 |
| 000000000049 | horse | 2 | 0.7527 | 0.8589 | 85.8 |
| 000000000049 | potted plant | 1 | 0.8115 | 0.8960 | 60.7 |
| 000000000061 | person | 1 | 0.1516 | 0.2633 | 82.1 |
| 000000000061 | cow | 0 | 0.0000 | 0.0000 | 85.5 |

Mean union IoU: **0.4616**; mean union Dice: **0.5217**.
Median CPU inference: 83.8 s on this shared runtime. Timings are descriptive, not hardware performance claims.
All eight cases passed the independent output/metric consistency checks.
The machine-readable details are in [cpu_smoke_results.json](cpu_smoke_results.json).

The live localhost Gradio API also passed with the actual released checkpoint:
threshold 0.5 produced the identical 83,389 foreground pixels and IoU 0.9017
as the headless run; threshold 1.0 then correctly produced zero instances and
an all-black PNG. See [cpu_api_results.json](cpu_api_results.json).
