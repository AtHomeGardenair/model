# AtHomeGardenair Model

## AI collaboration and code approval

- Keep AI-generated code to a minimum. Use AI primarily for explanation and
  clarification so I can write and understand the code myself.
- Before adding any code, explain the proposed changes in depth, including why
  they are needed, how they work, and their implications.
- Obtain my explicit approval before adding code. A request for explanation
  or investigation does not authorize implementation.
- Explain important technical decisions in plain language. Prefer small,
  testable changes and preserve existing work.

## Project scope

- The [AtHomeGardenair organization](https://github.com/AtHomeGardenair/) is
  building a free, mostly open-source, privacy-first gardening companion for
  hobby gardeners and people without botanical expertise.
- The intended product helps people understand and care for individual plants.
  It keeps hands-on gardening with the user and provides evidence-based
  guidance about plant needs.
- The core experience must work locally and offline, with no mandatory servers,
  accounts, paid APIs, subscriptions, ads, or social features. Optional online
  features are stretch goals and must remain opt-in.
- This repository contains the **AI model**, not the companion app. Keep work
  focused on model training, evaluation, and export. App UI, persistence, care
  workflows, and device integration belong in the app project.
- The former `HANDOFF.md` was consolidated into this file and deleted.
  Use this file for project guidance and verify implementation details locally.

## Product direction

Identification is an entry point. The intended value is a reliable care
feedback loop for each plant.

1. Observe a plant and assess the available evidence.
2. Recommend a concrete care action and explain the reason.
3. Record what the user did, including optional photo evidence.
4. Follow up on the plant's condition and record the outcome.
5. Use the accumulated history to inform future recommendations.

- Save individual plants with timestamped photographs, observations,
  assessments, environmental conditions, care history, and reported outcomes.
- Prioritize whole-plant monitoring. Individual-leaf tracking is a later goal
  and should not block the first useful product.
- Distinguish direct observations, model predictions, inferences, user reports,
  recommendations, and outcomes. Explain uncertainty and alternative causes.
- A completed task does not prove biological recovery. Track completion
  separately from improved, unchanged, worsened, or inconclusive outcomes.
- Use contextual checks such as soil moisture instead of treating fixed
  watering intervals as biological facts. Request more evidence before
  recommending aggressive interventions.
- OpenPlants advertises identification, symptom diagnosis, light assessment,
  collections, timelines, and reminders. In the user's hands-on testing, AI
  was used for identification; the diagnosis flow asks users to select observed
  symptoms and provide environmental and care details. Do not equate this with
  AI visual symptom recognition. Outcome-driven care remains a potential
  differentiator that needs validation. Recheck competitors before public claims.

## Care architecture and boundaries

These are product requirements and proposals for the companion app, not
implemented features of this model repository.

- Do not use an LLM to decide care actions. Use structured horticultural
  knowledge, deterministic rules, plant information, observations, and
  history. Authored explanatory templates are acceptable.
- Keep visual assessment separate from the knowledge base, longitudinal
  analysis, recommendation engine, task manager, and feedback processor.
  Start with ordinary application logic where sufficient.
- Support reactive and preventative tasks with priorities that avoid
  overwhelming users. Keep task status separate from follow-up outcomes.
- Retain the triggering observations, model assessment, rule or knowledge
  version, reason, uncertainty, and follow-up window where practical.
- Preserve historical predictions with image reference, plant and observation
  identity, timestamp, model version, results, and confidence. Store
  reanalysis as a new assessment.
- The app targets Android and iOS. Flutter/Dart has been discussed, but the
  framework is not confirmed. TFLite/LiteRT is a deployment direction to
  evaluate on both platforms.

## Model architecture and development direction

- Prefer a shared visual backbone with multiple task-specific heads to reduce
  duplicated parameters and storage. Validate that preference experimentally;
  separate models remain an option if evidence supports them.
- Keep species identification separate from the shared assessment backbone.
  `src/plantai/test.py` is a standalone Iris identification experiment,
  intended for later integration. It supports Iris 10 fusion when all required
  files are available and explicitly falls back to Iris 9 otherwise. Verify
  available artifacts before describing which version runs.
- The assessment model should expose a separate output per head from one
  shared image backbone. The initial experiment is a leaf health head
  (healthy/unhealthy) and a pot status head (potted/unpotted). Both are
  preliminary and expected to change substantially.
- Future assessment heads may cover disease or symptoms, visible damage,
  soil type, container characteristics, and growth indicators such as height.
  Classification and regression heads can use different losses and metrics.
  Height estimation needs suitable measurements and scale information.
- Keep head outputs independently named and preserve their label mappings
  through export and inference. Evaluate each head separately. Mask missing
  labels per task when training on partially annotated images. Isolated
  PlantVillage leaves generally cannot establish pot status, so use suitably
  annotated whole-plant images for that experiment.
  Add heads only when sufficient suitable labels and evaluation are available.
- For partially labelled datasets, consider per-task losses, missing-label
  masking, per-task metrics, class and dataset imbalance, loss weighting, and
  gradient conflicts.
- Establish per-source validation before experimenting with adaptive dataset
  sampling. Any adjustments should be bounded, logged, and evaluated against
  a separate held-out test set. Adaptive weighting is a proposal.
- Evaluate generalization, leakage, label quality, domain mismatch, confidence
  calibration, and robustness to lighting, backgrounds, and cameras.
- Measure mobile model size, memory, latency, battery use, operator
  compatibility, and accuracy after quantization. Do not optimize solely for
  the development laptop.
- Start temporal analysis with stored observations, image comparisons, and
  deterministic rules. Consider temporal models only with supporting data.

## Current implementation

Verify the code before relying on these notes.

- Data loading, model creation, training, evaluation, export, and inference
  live in `src/plantai/main.py`.
- The current loader reads local PlantVillage class folders and maps labels
  into **healthy** and **unhealthy**. It does not currently train a species
  classifier or specific disease classifier.
- The main pipeline currently has one classification output. Multiple
  assessment heads and integration of the standalone Iris experiment are
  planned, and are not implemented in the main pipeline.
- The model uses a frozen ImageNet MobileNetV2 backbone, 180x180 RGB inputs,
  batch size 32, augmentation, pooling, dropout, and a dense classifier.
- Training uses a validation split and early stopping. Previous flower
  datasets and dataset-weighting discussions describe earlier work.
- The app-facing artifacts are `training/model/model.tflite` and
  `training/model/class_names.json`, relative to `src/plantai/`. Class
  names must match the exported output order.
- Inference uses the TFLite signature runner with a local image path.
- Persistent profiles, care rules, outcome tracking, and longitudinal
  monitoring are product plans. Do not report them as implemented here.

## Setup and running

- Python 3.13 is required by `.python-version` and `pyproject.toml`.
  `uv.lock` pins dependencies. Run `uv sync` from the repository root.
  Use `uv add <pkg>` to update the project and lockfile together.
- TensorFlow uses the `and-cuda` extra. Inspect the existing NixOS,
  `devenv.nix`, driver, and CUDA setup before changing it. Verify the actual
  GPU and VRAM instead of assuming a specific model.
- Vast.ai is an optional remote training resource under consideration. Keep
  production inference local and account for storage, transfer, persistence,
  and hourly costs if evaluating rented GPUs.

Run from `src/plantai/` because paths are relative to that directory.

```sh
cd src/plantai
uv run python main.py /path/to/image.jpg
uv run python main.py --retrain
```

- `--retrain` runs up to 25 epochs with early stopping, evaluates, exports
  the model and class names, and writes accuracy/loss plots to
  `training/visualization/`.
- Training is slow and GPU-heavy. Do not retrain just to verify a small change.
- Do not wipe `src/plantai/data/` or `training/model/`. Cached datasets and
  exported models are expensive to recreate. Do not commit ignored data,
  `*.tflite`, or `class_names.json`.

## Licensing and data provenance

- Track dataset sources, licenses, label schemas, distribution, known biases,
  and permitted use. Public availability does not establish redistribution
  rights.
- Check dataset, pretrained weight, and model artifact licenses separately
  from the code license. Do not make licensing decisions or add license files
  without approval.

## Verification and working safely

- There is no test suite. For Python edits, the minimum check is
  `uv run --project . python -m py_compile src/plantai/main.py` from the
  repository root, or the active project environment's Python.
- Inspect the working tree before changing files. Preserve uncommitted and
  untracked user work.
- Distinguish current code, historical findings, proposals, and verified
  runtime behavior. Do not assume older review findings still apply.
- Before adding model complexity, establish a reproducible baseline and
  evaluate held-out performance, dataset provenance, export correctness,
  and artifact consistency.
