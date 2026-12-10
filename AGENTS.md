# AGENTS.md

## What this is

- PlantAI (Name not finalized, need ideas) is the **AI model** that powers a gardening companion app. It is not the app itself. The app helps people manage a garden like an automatic gardening system, but still lets them do the hobby part (planting, watering, caring for plants); it just tells them what each plant needs so they don't have to rely on their own knowledge and risk killing it.
- This repo trains and exports a plant image classifier. The app consumes two artifacts: `training/model/model.tflite` and `training/model/class_names.json`.
- Keep work focused on training/evaluating/exporting the model, not app features, UI, or device integration.
- Everything lives in `src/plantai/main.py`: data loading, model, training, TFLite export, inference.

## Setup: uv

- Python 3.13 is required (`.python-version` and `pyproject.toml`); `uv.lock` pins the dependencies.
- From the repository root, run `uv sync` to create/update the project environment. Use `uv add <pkg>` to add a dependency and update `pyproject.toml` and `uv.lock` together.
- TensorFlow is installed with the `and-cuda` extra. GPU use depends on a working NVIDIA driver/runtime on the host; if training is unexpectedly slow, first check whether TensorFlow detects the GPU and whether CUDA libraries are available.

## Running

All paths in the code (`data/`, `training/`) are relative to `src/plantai/`, so run from there:

```sh
cd src/plantai
uv run python main.py             # inference: prompts for an image URL
uv run python main.py --retrain   # 25-epoch train, evaluate, export
```

- `--retrain` writes `training/model/model.tflite`, `training/model/class_names.json`, and accuracy/loss plots to `training/visualization/`.
- `data/tfds` and `data/keras` cache datasets and downloaded images. `data/`, `*.tflite`, and `class_names.json` are gitignored; don't commit them.
- Don't wipe `src/plantai/data/` or `training/model/`: they hold the downloaded datasets and the current exported model. Re-downloading/retraining is expensive.
- Training is slow and GPU-heavy. Don't retrain just to verify a small change.
- `--retrain` performs 25 epochs. When run without an interactive terminal, it exits after training and export instead of prompting for an inference URL.

## Model notes

- Keras + frozen MobileNetV2 backbone, 180x180 RGB input, batch 32, data augmentation, dense classifier head.
- Datasets are listed in `sources` inside `load_data()`. Add one with `("tfds_name", ["train split", "validation split"])`.
- Class names from all datasets are merged into one global list (aliases handled in `ALIASES`/`canonicalize()`), and datasets are sampled with weights proportional to their class counts.
- Inference goes through the TFLite signature runner; `class_names.json` must match the exported model's class order.

## Verify

- There is no test suite.
- Minimum check for edits: `uv run --project . python -m py_compile src/plantai/main.py` (or use the active project environment's Python).
