# AGENTS.md

## AI collaboration and code approval

- Keep AI-generated code to a minimum. Use AI primarily for explanation and
  clarification so I can write and understand the code myself.
- Before adding any code, explain the proposed changes in depth, including
  why they are needed, how they work, and their implications.
- Obtain my explicit approval before adding code. A request for explanation
  or investigation does not authorize implementation.

## What this is

- The full AtHomeGardenair project and organization are at
  [github.com/AtHomeGardenair](https://github.com/AtHomeGardenair/); the project
  overview is in the parent repository's [README](../README.md). That README
  currently lists this `model` repository as the AI model at the heart of the
  app.
- AtHomeGardenair aims to let people keep the hands-on parts of gardening (such
  as watering, planting, potting, and picking fruit) while AI handles the
  research about what plants need. The intended experience is free and fully
  local/offline, with no servers, ads, subscriptions, accounts, or social
  features.
- This repository is the **AI model**, not the companion app. It trains and
  exports a plant image classifier; the app can consume the artifacts described
  below. Keep work focused on training/evaluating/exporting the model, not app
  features, UI, or device integration.
- This repo trains and exports a plant image classifier. The app consumes two
  artifacts: `training/model/model.tflite` and
  `training/model/class_names.json`.
- Keep work focused on training/evaluating/exporting the model, not app
  features, UI, or device integration.
- Everything lives in `src/plantai/main.py`: data loading, model, training,
  TFLite export, inference.

## Setup: uv

- Python 3.13 is required (`.python-version` and `pyproject.toml`); `uv.lock`
  pins the dependencies.
- From the repository root, run `uv sync` to create/update the project
  environment. Use `uv add <pkg>` to add a dependency and update
  `pyproject.toml` and `uv.lock` together.
- TensorFlow is installed with the `and-cuda` extra. GPU use depends on a
  working NVIDIA driver/runtime on the host; if training is unexpectedly slow,
  first check whether TensorFlow detects the GPU and whether CUDA libraries are
  available.

## Running

All paths in the code (`data/`, `training/`) are relative to `src/plantai/`, so
run from there:

```sh
cd src/plantai
uv run python main.py             # inference: prompts for an image URL
uv run python main.py --retrain   # 25-epoch train, evaluate, export
```

- `--retrain` writes `training/model/model.tflite`,
  `training/model/class_names.json`, and accuracy/loss plots to
  `training/visualization/`.
- `data/tfds` and `data/keras` cache datasets and downloaded images. `data/`,
  `*.tflite`, and `class_names.json` are gitignored; don't commit them.
- Don't wipe `src/plantai/data/` or `training/model/`: they hold the downloaded
  datasets and the current exported model. Re-downloading/retraining is
  expensive.
- Training is slow and GPU-heavy. Don't retrain just to verify a small change.
- `--retrain` performs 25 epochs. When run without an interactive terminal, it
  exits after training and export instead of prompting for an inference URL.

## Model notes

- Keras + frozen MobileNetV2 backbone, 180x180 RGB input, batch 32, data
  augmentation, dense classifier head.
- Datasets are listed in `sources` inside `load_data()`. Add one with
  `("tfds_name", ["train split", "validation split"])`.
- Class names from all datasets are merged into one global list (aliases handled
  in `ALIASES`/`canonicalize()`), and datasets are sampled with weights
  proportional to their class counts.
- Inference goes through the TFLite signature runner; `class_names.json` must
  match the exported model's class order.

## Verify

- There is no test suite.
- Minimum check for edits:
  `uv run --project . python -m py_compile src/plantai/main.py` (or use the
  active project environment's Python).

## Extra Info

- Read HANDOFF.md for details of the full project, keep in mind that this repo
  is only the ai model(s) behind it
