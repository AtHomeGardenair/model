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
- The planned care engine consumes visible symptom predictions alongside
  species, environmental observations, and care history. It evaluates possible
  causes and suggests checks or treatments with reasons and uncertainty.
  Diagnosis and treatment decisions belong to this engine, outside the
  visual model and this repository.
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

- The current assessment classifier predicts PlantVillage folder classes,
  including species and condition together. Healthy and diseased classes remain
  separate. There is no binary health mapping or pot-status head in the main
  pipeline.
- The intended role of the leaf head is visible symptom detection. It should
  describe observable features such as yellowing, browning, spots, or holes
  without assigning a disease or treatment. Several symptoms may be present
  in one image, so plan for independent multi-label outputs.
  Train on image-level symptom annotations and distinguish unknown labels from
  confirmed absence. Mask unknown labels in the loss and metrics. PlantVillage
  disease classes do not directly provide these symptom annotations.
- Disease-labelled datasets are easier to obtain and remain useful for the
  current classifier baseline and optional condition prediction experiments.
  A validated condition head may provide supporting evidence to the care
  engine. Treat its output as a prediction with uncertainty, never as proof
  of a cause or an instruction to treat. Keep its outputs distinct from
  symptom observations.
- Use disease labels to select diverse images for symptom annotation where
  helpful. Do not infer symptom presence or absence from a disease label
  alone. Start with a smaller, representative image-level annotated subset
  and expand it as resources allow. Keep unknown symptoms masked during
  training and evaluation. Evaluate symptom and condition predictions
  separately on held-out data, including real garden photos where available.
- The deterministic care engine will use these observations to assess possible
  diagnoses and treatments with additional context. It should request more
  evidence when symptoms have multiple plausible causes.
- The current joint species/condition classifier is a baseline and has not
  implemented the proposed symptom head.
  Species identification is delegated to the separate Iris 10/9 pipeline in
  `src/plantai/recognition.py` in the intended architecture. Iris outputs are not yet
  integrated with the assessment model. That integration is planned for later.
  Do not add a species identification objective to the leaf-health head. Its
  current joint labels are a property of the training dataset; any future
  diagnosis label design should account for this separation.
- Prefer a shared visual backbone with multiple task-specific heads if later
  tasks justify it. Validate this preference experimentally; separate models
  remain an option. Keep species identification separate from assessment.
- Potential future heads include soil or container characteristics and growth
  indicators. Pot status needs annotated whole-plant
  images. Height estimation needs measurements and scale information. Add heads
  only when suitable labels and evaluation are available.
- Name head outputs independently, preserve label mappings through export and
  inference, and evaluate each head separately. For partially labelled data,
  consider masking missing labels, task losses and metrics, imbalance, loss
  weighting, and gradient conflicts.
- Establish per-source validation before adaptive dataset sampling. Bound and
  log any adjustments and evaluate against a separate held-out test set.
  Adaptive weighting remains a proposal.
- Evaluate leakage, label quality, domain mismatch, calibration, and robustness
  to lighting, backgrounds, and cameras. Measure mobile size, memory, latency,
  battery use, operator compatibility, and accuracy after quantization.
- Start temporal analysis with stored observations, image comparisons, and
  deterministic rules. Consider temporal models only with supporting data.

## Current implementation

Verify the code and artifacts before relying on these notes.

- `src/plantai/main.py` contains loading, training, validation, plotting,
  TFLite export, and image inference. The active loader reads class folders
  directly from `data/tfds/plant_village_local` relative to `src/plantai/`.
  It excludes `Background_without_leaves` and uses sorted folder names as
  integer labels. The TFDS helper exists but is not used by `load_data()`.
- The current `training/model/class_names.json` contains 38 PlantVillage
  species/condition classes, including healthy classes. The classifier predicts
  these joint labels directly. It does not map them to healthy/unhealthy or
  predict a separate species output. The folder contents determine the class
  count at training time.
- The model uses a frozen ImageNet MobileNetV2 backbone, 180x180 RGB inputs,
  training-only random flip, rotation and zoom, rescaling to [-1, 1], global
  average pooling, dropout (0.5), a 128-unit ReLU layer, and one logits output.
  Training uses Adam and sparse categorical cross-entropy from logits.
- The loader makes an 80/20 training/validation split with seed 123. Training
  allows up to 25 epochs and stops on validation loss with patience 3,
  restoring the best weights. Validation is evaluated after training. There is
  no independent test split or per-class evaluation in this pipeline.
- Export writes `training/model/model.tflite` and training writes
  `training/model/class_names.json`. Inference loads the TFLite signature,
  applies softmax to logits, and prints up to five results using a 10% threshold.
  Keep the label order paired with the exported model. The converter does not
  explicitly enable quantization.
- `src/plantai/recognition.py` is a standalone species-identification experiment.
  It supports Iris 10 fusion when all required files are present and falls back
  to Iris 9 otherwise. The checked-in `models/iris10/` files currently support
  the Iris 9 fallback (1,569 classes); the Iris 10 encoder and reference files
  are absent. `models/plantnet300k/` contains a separate model and mappings,
  but neither script currently runs it. These experiments are not integrated
  into the assessment model.
- The intended combination of Iris species results with leaf-condition results
  is not implemented. Any future matching must account for the different label
  schemas and uncertain or incompatible predictions.
- Persistent profiles, care rules, outcome tracking, and longitudinal
  monitoring are product plans. They are not implemented here.

## Recorded training plots

The current working-tree `src/plantai/training/visualization/accuracy.png` and
`loss.png` show approximately 11 epochs (plot indices 0–10). Values read
visually are approximate.

- Training accuracy rises from about 78% to 90%. Validation accuracy starts
  near 91%, peaks around 94%, and ends near 93%.
- Training loss falls from about 0.74 to 0.31. Validation loss starts near
  0.30, reaches about 0.19 around plot index 7, and ends near 0.20.
- Validation accuracy is higher and validation loss lower than training
  throughout the plots. Training-only augmentation and dropout can contribute
  to this pattern. The curves alone do not establish its cause or prove
  generalization to real garden photos.
- The plots do not record dataset provenance, exact split membership, per-class
  results, or the exported model identity. Verify these separately before
  attributing the numbers to an artifact or making performance claims.

## Setup and running

- Python 3.13 is required by `.python-version` and `pyproject.toml`.
  `uv.lock` pins dependencies. Run `uv sync` from the repository root.
  Use `uv add <pkg>` to update the project and lockfile together.
- TensorFlow uses the `and-cuda` extra. Inspect the existing NixOS,
  `devenv.nix`, driver, and CUDA setup before changing it. Verify the actual
  GPU and VRAM instead of assuming a specific model.

Run from `src/plantai/` because paths are relative to that directory.

```sh
cd src/plantai
uv run python main.py /path/to/image.jpg
uv run python main.py --retrain

# Standalone Iris experiment
uv run python recognition.py /path/to/image.jpg
```

- Place the extracted PlantVillage color class folders directly inside
  `src/plantai/data/tfds/plant_village_local/`. No TFDS conversion is needed.
- `--retrain` writes class names before training, then evaluates, writes
  accuracy/loss plots to `training/visualization/`, and exports the model.
  These outputs overwrite existing files; verify that the model and labels
  match after a successful run.
- Training is slow and GPU-heavy. Do not retrain just to verify a small change.
- Do not wipe `src/plantai/data/` or `training/model/`. Cached datasets and
  exported models are expensive to recreate. Do not commit ignored data,
  `*.tflite`, or `class_names.json` as new artifacts. Existing tracked artifacts
  are user work; preserve them unless explicitly asked to replace them.

## Licensing and data provenance

- All datasets are stored under `src/plantai/data/` and are ignored by Git.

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
