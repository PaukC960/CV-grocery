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
