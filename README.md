# CV-Grocery

A computer-vision experiment for detecting and counting food ingredients in pantry, fridge, and countertop photos.

The end goal is a lightweight, fast, offline-capable object-detection model (COCO-style, e.g. YOLOv8/v9) that can look at a photo of your kitchen and tell you what ingredients you have. This repo currently contains the **first half** of that project: a baseline that uses a general-purpose vision-language model (Claude) to do the same task via API calls, so its accuracy can be used as a benchmark to measure the eventual custom-trained model against.

No custom model has been trained yet. See **Research Needed / Next Steps** below — that's the important part of this README for anyone picking the project up.

---

## What's in this repo

| Path | What it is |
|---|---|
| `VLM-baseline-test.py` | CLI script that sends a photo to the Claude API and asks it to return a JSON list of detected food items. This *is* the baseline. |
| `produce/` | A small hand-labeled object-detection dataset (YOLO format) — see below. |
| `requirements.txt` | Pinned Python dependencies for the baseline script. |
| `.vscode/settings.json` | Editor settings. |

---

## Research Needed / Next Steps (read this first)

**The dataset in `produce/` is a smoke test, not training data.** It has 36 images across 21 classes — roughly 1-2 images per class. Training an object detector from scratch, or even fine-tuning via transfer learning, typically needs hundreds to thousands of labeled examples per class to generalize. 36 images total is about two orders of magnitude short of what's needed to train a usable COCO-style model.

**The open question for whoever works on this next: how do we get from ~36 hand-labeled images to a dataset large enough to train a COCO-format detector (YOLOv8/v9 or similar) that matches VLM-level accuracy on this narrow food-recognition task, while running faster/cheaper/offline compared to calling an API per image?**

Hand-labeling thousands of images one-by-one is a bottleneck that will stall this project. A promising and practical way to scale past it:

- **Use Claude itself to bootstrap/auto-label a much larger set of unlabeled pantry/fridge/countertop photos.** This is "distillation from a frontier model" — have Claude (the VLM) label thousands of raw photos (bounding boxes + class labels), treat that output as training data, and train the lightweight COCO-style detector on it. This turns the VLM baseline script in this repo from just a benchmark into a labeling tool as well.
- Practical considerations for this approach:
  - Claude's output from `VLM-baseline-test.py` currently returns item + quantity + confidence, not bounding boxes — the auto-labeling pipeline would need a prompt that asks for bounding-box coordinates (or crop-and-classify per detected region) to produce YOLO/COCO-format annotations.
  - Auto-labeled data will be noisier than hand-labeled data (VLM bounding boxes and edge cases won't be perfect) — plan for some human spot-checking/correction pass rather than treating it as ground truth.
  - Cost/throughput: labeling thousands of images via API calls has a real dollar cost and rate limits to plan around, but it's almost certainly cheaper and faster than hand-labeling the same volume.
  - Once a first-generation lightweight model exists, it can also help pre-label further images for human review (a second, cheaper labeling loop), further reducing reliance on the VLM over time.
- Sourcing more raw (unlabeled) photos is a separate sub-problem — needs enough variety in lighting, angle, and clutter to generalize.

This is the key research direction — not incremental tweaks to the current 36-image set.

### How to actually train the COCO-style model, once there's enough data

The labels in `produce/labels/` are already in YOLO `.txt` format (`class_id x_center y_center width height`, normalized 0-1), which [Ultralytics YOLOv8/v9](https://docs.ultralytics.com/) consumes natively — this dataset needs a config file, not a format conversion, to be trainable as-is (on however many images end up in it after the scaling work above).

**1. Install the training framework** (separate from `requirements.txt`, which only covers the VLM baseline — add a `requirements-train.txt` or note this as a separate environment):
```bash
pip install ultralytics
```

**2. Split the dataset and write a `data.yaml`.** YOLO training expects `images/train`, `images/val` (and optionally `images/test`) directories with matching `labels/` subfolders, plus a manifest:
```yaml
# produce/data.yaml
path: produce
train: images/train
val: images/val
names:
  0: apple
  1: asparagus
  # ... one line per class, matching produce/classes.txt order exactly
```
A quick 80/20 train/val split script (`glob` the images, shuffle with a fixed seed, copy/symlink into `images/train` and `images/val` plus matching `labels/train`/`labels/val`) is a reasonable next task to add to this repo — none exists yet.

**3. Start from a COCO-pretrained checkpoint — don't train from scratch.** With a dataset this size (even scaled up to a few thousand images), transfer learning from a model already pretrained on COCO's 80 classes gives it a massive head start on "what an object edge/shape looks like" before it ever sees a picture of an apple:
```bash
yolo detect train data=produce/data.yaml model=yolov8n.pt epochs=100 imgsz=640 patience=20
```
`yolov8n.pt` (nano) is the right starting point for a 21-class, resource-constrained, on-device target — trade up to `yolov8s.pt`/`yolov8m.pt` only if accuracy is the bottleneck and inference speed/size can afford it. `patience=20` enables early stopping so it doesn't overfit the moment val loss plateaus, which matters a lot on a still-small dataset.

**4. Evaluate against the VLM baseline, not just against itself.** Run `yolo val model=runs/detect/train/weights/best.pt data=produce/data.yaml` for standard COCO metrics (mAP50, mAP50-95, per-class precision/recall), but the metric that actually answers "did we match Claude" is: run both `VLM-baseline-test.py` and the trained YOLO model on the *same held-out test set* of photos (never seen by either the training data or as few-shot examples to the VLM) and compare item-detection agreement directly. A model can look good on YOLO's own mAP metric while still under- or over-detecting relative to what the VLM (or a human) would say is actually in the photo — the held-out comparison against the VLM is the real acceptance test for "same level as Claude."

**5. Data augmentation stretches a small dataset further, but isn't a substitute for volume.** Ultralytics' training pipeline applies mosaic augmentation, HSV/brightness jitter, and flips by default — useful once there's a few hundred images per class, but it recombines existing pixels rather than adding new visual information, so it won't rescue a dataset that's still at 36 images. Get the data-scaling work above done first; tune augmentation second.

**6. Export for on-device inference once accuracy is acceptable:**
```bash
yolo export model=runs/detect/train/weights/best.pt format=coreml   # iOS
yolo export model=runs/detect/train/weights/best.pt format=tflite   # Android
```

---

## Setup

```bash
pip install -r requirements.txt
```

Create a `.env` file in the repo root with your Anthropic API key:

```
ANTHROPIC_API_KEY=sk-ant-...
```

`ANTHROPIC_API_KEY` is the environment variable the `anthropic` Python SDK looks for by default — `anthropic.Anthropic()` (called with no arguments, as `VLM-baseline-test.py` does) reads it automatically, so no code changes are needed beyond setting it. `load_dotenv()` in the script loads `.env` into the environment before the client is constructed.

---

## Usage

```bash
python VLM-baseline-test.py path/to/photo.jpg
```

Supported image types: JPEG, PNG, GIF, WEBP.

Example output (illustrative — actual detections depend on the photo):

```json
[
  {
    "item": "apple",
    "quantity_type": "count",
    "quantity": 3,
    "confidence": 0.95
  },
  {
    "item": "milk",
    "quantity_type": "presence",
    "quantity": "partial",
    "confidence": 0.8
  },
  {
    "item": "cheddar cheese",
    "quantity_type": "presence",
    "quantity": "full",
    "confidence": 0.7
  }
]
```

---

## The dataset (`produce/`)

- **21 produce classes** (see `produce/classes.txt`): apple, asparagus, avocado, bell pepper, broccoli, carrot, cauliflower, celery, cucumber, egg, eggplant, garlic, green onion, lemon, lettuce, onion, orange, potato, squash, strawberry, tomato.
- **36 labeled images** in `produce/images/`, each with a matching YOLO-format label file in `produce/labels/` (class id + normalized bounding box per line).
- Labeled using [Label Studio](https://labelstud.io/); `produce/notes.json` is its export metadata (category id-to-name mapping).
- **This is a very small dataset** — a smoke test to confirm the labeling pipeline and format work, not something you can train a model on as-is. See "Research Needed" above.

---

## Current state / limitations

- No trained object-detection model exists yet in this repo. Only the VLM baseline (`VLM-baseline-test.py`) is implemented and runnable.
- The dataset is far too small to train on (see above).
- `VLM-baseline-test.py` calls the Claude API per image — this has per-call latency and cost, and requires network access. That's expected for a baseline; it's the thing the eventual custom model is meant to beat on speed/cost while matching on accuracy.

### Cleanup changelog

- Removed `Test-API-videos/` (manual demo screen recordings, ~113 MB) — not used by any code path, pure repo bloat.
- Removed committed `.DS_Store` files and added `.DS_Store`, `venv/`, and `.venv/` to `.gitignore` (`.env`, `__pycache__/`, and `*.pyc` were already ignored).
- **Model ID note:** `VLM-baseline-test.py` hardcodes `model = "claude-opus-5"`. This was initially flagged as a possible placeholder/typo, but verified against Anthropic's current model catalog: `claude-opus-5` **is** a real, current, valid model ID (Anthropic's flagship model for complex agentic/enterprise work, well-suited to a vision task like this). No change was made — the script is runnable as committed, provided a valid `ANTHROPIC_API_KEY` is set.
