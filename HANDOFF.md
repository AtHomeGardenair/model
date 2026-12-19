# AtHomeGardenair — Project Handoff

> **Purpose:** This document provides project context for Codex. Treat it as the
> working product and engineering brief, but verify all implementation details
> against the local repository before making changes.
>
> **Former project name:** PlantAI\
> **Current project name:** AtHomeGardenair\
> **Document status:** Reconstructed from project discussions. Repository
> implementation status has not been freshly verified.

---

# 1. Project overview

## 1.1 What is AtHomeGardenair?

AtHomeGardenair is intended to be a free, mostly open-source, privacy-first
gardening companion for hobby gardeners who lack botanical expertise.

Its central purpose is to help people understand their plants, keep them
healthy, identify potential problems, and learn how to care for them.

The project is intended to become a real mobile product, not merely a
plant-identification model or an AI/ML learning experiment.

The fundamental product vision is:

**Help ordinary people become better at keeping plants alive by combining visual
plant understanding, longitudinal monitoring, evidence-based care
recommendations, and feedback from real-world outcomes.**

The project should prioritise usefulness, reliability, accessibility, privacy,
and scientific credibility over novelty for its own sake.

## 1.2 Target users

Primarily:

- Hobby gardeners.
- People who own houseplants but lack botanical knowledge.
- Beginners who struggle to understand plant health and care requirements.
- People who want guidance rather than having to research every plant problem
  themselves.

The application should be understandable to someone with little or no gardening
experience.

## 1.3 Product goals

The application should eventually be able to:

1. Identify plants from photographs.
2. Maintain a persistent collection of individual plants.
3. Monitor plant health and growth over time.
4. Identify potential diseases, symptoms, and other visible problems.
5. Provide structured, actionable care recommendations.
6. Track user actions and subsequent plant outcomes.
7. Explain recommendations and help users develop gardening knowledge.
8. Operate primarily offline, with AI inference performed locally on the device.

## 1.4 Product principles

- Free to use; no subscription or monetisation is currently planned.
- Mostly FOSS.
- Privacy-first.
- On-device AI inference.
- No mandatory cloud inference or external AI API.
- Recommendations should be explainable and evidence-based.
- Uncertainty should be communicated honestly.
- Do not confuse an AI prediction with an established fact.
- Do not confuse task completion with successful treatment.
- Avoid unnecessary complexity and features without a clear user benefit.

---

# 2. Important product direction: differentiate through plant care, not identification

Plant identification and disease recognition are already mature and crowded
product categories.

Existing products discussed during the project include:

- Planta
- PictureThis
- Viridia
- OpenPlants
- Plantix
- Greg
- Blossom
- PlantIn
- Plant Parent

Particularly important comparisons:

- Planta already offers identification, diagnosis, care schedules, reminders,
  guides, and plant journals.
- PictureThis offers identification, disease diagnosis, and treatment advice.
- Viridia overlaps with diagnosis, garden histories, personalised tasks,
  treatment follow-ups, and follow-up photographs.
- OpenPlants overlaps with open-source, privacy-friendly, on-device
  identification, plant collections, and care reminders.
- Plantix demonstrates established image-based diagnosis and agricultural
  recommendations.

These comparisons were discussed in December 2026. Their exact current
capabilities, licensing, availability, and feature details should be
independently rechecked before making public competitive claims.

### 2.1 Strategic conclusion

AtHomeGardenair should not assume that any of the following is a unique selling
point:

- Plant identification.
- Disease identification.
- On-device inference.
- Plant collections.
- Photo histories.
- Care reminders.
- Personalised care tasks.
- Open-source software.
- A multi-head neural network.

The multi-head model is an engineering decision, not a user-facing
differentiator.

The most promising direction identified so far is:

**An evidence-driven plant-care system that learns from each plant's history and
uses observations and subsequent outcomes to provide better, more trustworthy
recommendations.**

This is a product hypothesis, not a validated competitive advantage.

### 2.2 Potential differentiation

Investigate and develop these areas:

1. **Explainable recommendations**
   - Explain what was observed.
   - Explain what the system suspects.
   - Distinguish observations from inferences.
   - Explain confidence and uncertainty.
   - Present alternative explanations when appropriate.
   - Explain what the user should check and why.

2. **Longitudinal plant understanding**
   - Preserve a history of each plant.
   - Compare observations over time.
   - Detect changes rather than treating every photograph independently.
   - Track whether symptoms improve, persist, or worsen.

3. **Evidence-driven care**
   - Generate structured tasks.
   - Collect completion information and optional evidence.
   - Ask for follow-up observations.
   - Evaluate subsequent outcomes.
   - Use accumulated evidence to improve future assessments.

4. **Education**
   - Explain the reasoning behind recommendations.
   - Help users understand their plants rather than blindly follow instructions.

5. **Privacy and offline operation**
   - Make the application useful without a cloud AI service.
   - Keep plant photographs and personal garden history local by default.

Do not claim these areas are unique without further competitor research and
actual product validation.

---

# 3. Established requirements

The following requirements have been explicitly established in project
discussions.

## 3.1 Platforms

- Android.
- iOS.

Both are intended targets.

The user does not have a Mac or Xcode and is not experienced in Kotlin or Java.

Flutter/Dart was recommended as a cross-platform approach, but it has not been
confirmed as the final framework.

Do not assume the mobile application already uses Flutter.

## 3.2 Plant identification

- Initial plant recognition should work from one photograph.
- Once identified, a plant can be saved to the user's Garden.
- Each saved plant should have its own persistent identity and history.
- Subsequent photographs should be associated with that individual plant.

## 3.3 Longitudinal monitoring

Users should be able to photograph plants repeatedly, with weekly photographs
given as an example.

The system should use:

- Current photographs.
- Previous photographs.
- Previous assessments.
- Recorded conditions.
- Care history.
- User-provided observations.
- Previous task completions and reported outcomes.

The goal is to understand how an individual plant changes over time.

Both levels of monitoring are desired:

**Overall plant monitoring**

- General health.
- Growth.
- Visible deterioration.
- Changes in condition.

**Individual leaf monitoring**

- Leaf-level health.
- Visible symptoms.
- Damage and deterioration.
- Changes to individual leaves over time, where feasible.

Overall plant monitoring should be prioritised for the initial product.
Individual leaf tracking can be implemented incrementally.

Do not assume that reliable leaf identity tracking across photographs is already
solved.

## 3.4 Care recommendations

Care recommendations are a core product feature, not an optional addition to
plant identification.

The system should recommend concrete actions users can understand and perform.

Examples:

- Check soil moisture.
- Adjust light exposure.
- Inspect leaves for pests.
- Remove damaged material where appropriate.
- Investigate possible disease symptoms.
- Perform routine or seasonal care.

Recommendations must be context-sensitive.

Avoid rigid watering schedules presented as biological facts. Encourage users to
inspect actual soil and plant conditions.

## 3.5 No LLM recommendation engine

This is an explicit requirement.

**Do not use a language model to decide which care actions to recommend.**

Recommendations should come from:

- Structured horticultural knowledge.
- Deterministic rules.
- Plant-specific information.
- Visual assessments.
- Environmental information where available.
- Historical observations and outcomes.

A language model is not required for the care engine. Do not introduce one
merely to generate conversational recommendations.

The application may eventually use carefully authored explanatory text or
templates, but recommendation decisions must remain structured and traceable.

## 3.6 Structured task feedback loop

Recommendations should be represented as actionable tasks.

A task may contain:

- Task identifier.
- Plant identifier.
- Category.
- Title.
- Description.
- Priority.
- Status.
- Creation timestamp.
- Due date or follow-up date.
- Estimated duration.
- Instructions.
- Completion requirements.
- Optional evidence requirements.
- Follow-up requirements.
- Triggering observations or rules.

Users should be able to report:

- Completed.
- Partially completed.
- Unable to complete.
- Skipped or not applicable, where appropriate.

Users may upload photographs as evidence.

The system should separately collect subsequent outcomes:

- Improved.
- No change.
- Worsened.
- Unsure or inconclusive.

**Task completion and biological outcome must be separate concepts.**

A user completing a task does not establish that the task was effective or that
the plant recovered.

## 3.7 Types of tasks

Two broad categories were established:

- **Reactive tasks:** Actions prompted by a detected or suspected problem.
- **Preventative tasks:** Routine, seasonal, or proactive care.

Priority should distinguish genuinely urgent tasks from ordinary recommendations
and informational guidance.

Avoid generating unnecessary tasks or overwhelming users with notifications.

## 3.8 Knowledge and uncertainty

The system should distinguish:

- Direct observations.
- Model detections.
- Inferences.
- Recommendations.
- User-reported information.
- Confirmed task outcomes.

Do not present uncertain diagnoses as facts.

A single photograph should not automatically trigger aggressive treatment
recommendations.

When evidence is insufficient, request additional observations or checks rather
than inventing certainty.

---

# 4. AI and model architecture

## 4.1 General direction

The user prefers one shared visual model with multiple task-specific heads
instead of multiple separate bundled models.

Reasons:

- Reduce duplicated model parameters.
- Reduce app size and storage requirements.
- Share visual features between related tasks.
- Potentially simplify deployment and model updates.

This is a preference, not proof that a single model is technically optimal.
Validate it experimentally.

## 4.2 Potential model tasks

Candidate visual tasks discussed:

- Plant/species identification.
- Disease classification or detection.
- Symptom recognition.
- Visible condition assessment.
- Damage indicators.
- Growth-related visual indicators.

Do not assume all these heads have been implemented.

Do not add a head merely because it appears in the product vision. Evaluate
whether the task has sufficient labelled data and whether a dedicated model is
justified.

## 4.3 Multi-task learning considerations

Datasets may have different labels and may not provide annotations for every
task.

A shared model with multiple heads will therefore need to account for partially
labelled samples.

Potential implementation considerations:

- Separate loss functions per task.
- Masking missing labels.
- Per-task metrics.
- Class imbalance.
- Dataset imbalance.
- Task-specific validation.
- Loss weighting.
- Potential gradient conflicts between tasks.

Do not blindly combine all available datasets into one classification problem.

Do not assume that hardcoded dataset proportions are optimal.

## 4.4 Dataset weighting

A recent model-repository discussion described datasets being combined using
hardcoded weights of 0.5.

The user asked whether the model could learn its own dataset weights instead.

The proposed direction was to investigate validation-driven adaptive dataset
sampling or weighting, rather than immediately introducing unconstrained
learnable weights.

Potential approach:

1. Establish per-dataset validation performance.
2. Define what the weighting mechanism should optimise.
3. Experiment with bounded, gradual adjustments.
4. Log all weights and changes.
5. Keep held-out test data separate.
6. Evaluate real-world performance, not just training metrics.

This is a proposed investigation, not an implemented feature.

Do not let the model manipulate its own dataset weights without a clear
objective, safeguards, and evidence that this improves generalisation.

## 4.5 Temporal analysis

The initial longitudinal system does not need to be another large neural
network.

Start with:

- Stored observations.
- Timestamped predictions.
- Image comparisons.
- Structured user observations.
- Historical task information.
- Deterministic rules.

More sophisticated temporal models can be considered later if justified by data
and evaluation.

## 4.6 Preserve historical predictions

For each visual assessment, preserve:

- Original image reference.
- Prediction results.
- Model version.
- Timestamp.
- Relevant confidence values.
- Associated plant and observation.

Do not overwrite historical predictions when a model is updated.

If old photographs are reanalysed with a newer model, store the new assessment
separately and preserve the original result.

---

# 5. Care engine architecture

The care engine should not be tightly coupled to the visual neural network.

A proposed separation:

### 5.1 Visual assessment

Receives photographs and produces structured predictions.

### 5.2 Plant history and longitudinal analysis

Combines current observations with the plant's history.

### 5.3 Knowledge base

Contains structured plant-care knowledge and vetted rules.

### 5.4 Recommendation engine

Evaluates the available evidence and determines which care tasks are
appropriate.

### 5.5 Task manager

Creates, schedules, and tracks tasks.

### 5.6 Feedback processor

Processes task completion, evidence, and later outcomes.

These can initially be ordinary application code. They do not all need
machine-learning models.

### 5.7 Suggested task lifecycle

A possible lifecycle:

`proposed → active → completed / partially_completed / skipped / unable`

Follow-up evaluation should be separate:

`pending → improved / unchanged / worsened / inconclusive`

This is a suggested domain model, not an existing implementation requirement for
exact status names.

### 5.8 Traceability

Where practical, every recommendation should retain:

- Triggering observation.
- Relevant model assessment.
- Rule or knowledge-base version.
- Reason for recommendation.
- Confidence or uncertainty.
- Relevant task prerequisites.
- Follow-up window.

This will make recommendations easier to audit, debug, and improve.

---

# 6. Proposed data model

The following is an architectural proposal to investigate. It is not a
description of existing database tables.

| Entity             | Purpose                                                 |
| ------------------ | ------------------------------------------------------- |
| Plant              | Persistent identity and profile for an individual plant |
| Observation        | Timestamped observation of a plant                      |
| VisualAssessment   | Versioned model predictions for an observation          |
| Task               | Recommended care action                                 |
| TaskCompletion     | User's report of task execution                         |
| Evidence           | Photographs or other supporting evidence                |
| OutcomeAssessment  | Subsequent assessment of plant response                 |
| CareRule           | Deterministic recommendation rule                       |
| KnowledgeEntry     | Structured horticultural information                    |
| EnvironmentProfile | Relevant environmental conditions                       |

Possible relationships:

- A Plant has many Observations.
- An Observation can have one or more VisualAssessments.
- A Plant can have many Tasks.
- A Task can have multiple TaskCompletions or evidence records if the
  implementation requires them.
- A Task can be associated with one or more OutcomeAssessments.
- A CareRule can trigger Tasks.
- A Task should retain the reason and rule version that produced it.

Codex should inspect the existing data model before proposing migrations or
replacing it.

---

# 7. Technology stack and development environment

## 7.1 Existing machine

The user most recently described the development machine as:

- Lenovo laptop.
- Intel Core i7.
- GPU described by the user as "Rex 4060 integrated gpu".

**Important:** Verify the exact GPU model. Do not silently assume that this is
an NVIDIA RTX 4060 or that it is integrated graphics. The exact GPU, VRAM,
driver, and CUDA compatibility must be established locally.

- Operating system: NixOS.
- Existing Python/CUDA development environment.
- Existing `devenv.nix`.
- The user's NixOS configuration is publicly available on GitHub.

The user is currently training the model on their own hardware using
Python/CUDA.

The user is also investigating GPU rental through Vast.ai for larger training
workloads.

## 7.2 Important environment distinction

Earlier discussions also described the user working on Arch Linux with Omarchy
and using Codex CLI and desktop.

The most recent machine description for this project is the Lenovo running
NixOS.

Do not assume that the Arch/Omarchy environment and NixOS environment are the
same machine or overwrite the user's current environment assumptions.

Ask or inspect the actual project environment when relevant.

## 7.3 Model development

Existing direction:

- Python.
- CUDA.
- `devenv.nix`.
- TensorFlow/Keras has been used in the existing model pipeline.

The existing training environment should be inspected before modifying it.

Do not replace working CUDA or Python configuration without understanding its
purpose.

## 7.4 Mobile application

Flutter/Dart was recommended because:

- One application codebase can target Android and iOS.
- It avoids requiring the user to learn Kotlin/Java and Swift immediately.
- Most application functionality can be developed on Linux.
- iOS builds can eventually be delegated to hosted macOS build infrastructure.

However:

- Flutter has not been confirmed as the final choice.
- Do not assume Flutter is installed.
- Do not create a new Flutter application until the repository structure and
  existing decisions have been inspected.

## 7.5 On-device inference

TensorFlow Lite / LiteRT was discussed as a possible deployment path.

A Flutter integration was also mentioned.

This is not yet a confirmed deployment implementation.

Investigate:

- Model conversion support.
- Operator compatibility.
- Android runtime support.
- iOS runtime support.
- Quantisation.
- Model size.
- Peak memory usage.
- Inference latency.
- Accuracy degradation after quantisation.
- Hardware acceleration options.

The deployed model must run locally on the device. Cloud inference should not
become a required dependency.

## 7.6 iOS development without a Mac

The user does not own a Mac and does not have Xcode.

Possible future workflow:

- Develop on NixOS.
- Push code to GitHub.
- Use a hosted macOS build service such as Codemagic.
- Handle Apple signing and provisioning.
- Test on a real iOS device when possible.

Cloud builds do not eliminate the need for Apple signing, provisioning, or
real-device testing.

Do not make purchasing a Mac a prerequisite for starting application
development.

## 7.7 Vast.ai

Vast.ai is being considered as a remote GPU training resource.

It should be treated as an optional training environment, not part of the
production mobile application's infrastructure.

Potential workflow:

1. Develop and manage code locally.
2. Keep training code and dependencies reproducible.
3. Upload or make datasets available to a rented GPU.
4. Train remotely.
5. Persist checkpoints and logs independently.
6. Retrieve model artifacts.
7. Evaluate and convert locally.
8. Integrate the final model into the mobile application.

Consider:

- GPU hourly cost.
- Persistent storage charges.
- Bandwidth and download charges.
- Data persistence.
- Instance reliability.
- Security of datasets and credentials.

Do not leave expensive instances running unnecessarily.

---

# 8. Previous repository review — provisional findings

A ZIP of the remote GitHub `main` branch was reviewed in an earlier discussion.

The user mentioned having a few local changes that were not pushed at that time.

The review described the following pipeline:

1. Download flower datasets through TensorFlow Datasets.
2. Combine TF Flowers and Oxford Flowers 102.
3. Standardise labels.
4. Resize images and apply augmentation.
5. Transfer learning using pretrained MobileNetV2.
6. Export to TensorFlow Lite.
7. Test predictions against image URLs.

The reviewed architecture was described as:

- Input: 180 × 180 RGB.
- MobileNetV2 backbone.
- Global average pooling.
- Dense layer with 128 units.
- Output classification layer.

The earlier training results were described as approximately:

- 99% training accuracy.
- 74% validation accuracy.
- Validation loss around 1.1.

The earlier review identified possible overfitting.

### 8.1 Previously identified code issues

These are historical review findings and must be checked against the current
local repository:

- README was empty.
- `training/model/` might not be created before model saving.
- `pyproject.toml` contained a placeholder description.
- Console script referenced `plantai:main`, while `main()` was in
  `plantai/main.py`; package exports needed verification.
- Automated tests were absent.
- Paths might depend on the current working directory.
- Plotting code used a two-panel subplot layout despite only one graph.
- `pyproject.toml` contained an Outlook email address that the user might not
  want public.
- Python syntax compilation passed, but a full training/runtime test had not
  been completed.

### 8.2 Instructions for Codex

Do not assume these issues still exist.

Inspect the actual local working tree and compare it with the remote branch.

Distinguish:

- Current committed state.
- Uncommitted changes.
- Untracked files.
- Previous review findings.
- Actual runtime behaviour.

Do not overwrite or discard the user's uncommitted work.

The previous review was not a comprehensive audit of the current repository.

---

# 9. Decisions and rejected approaches

## 9.1 Explicitly established decisions

| Decision                                         | Reason                                                             |
| ------------------------------------------------ | ------------------------------------------------------------------ |
| Target both Android and iOS                      | Required product platforms                                         |
| Prefer on-device inference                       | Privacy, independence, no inference API costs                      |
| Prefer one shared multi-head model               | Reduce duplicated model size and storage                           |
| Initial recognition from one image               | Simple initial user experience                                     |
| Maintain persistent plant profiles               | Enable longitudinal monitoring                                     |
| Support overall and individual-leaf monitoring   | Both are desired capabilities                                      |
| Use structured care tasks                        | Actionable user workflow                                           |
| Do not use an LLM as the recommendation engine   | Recommendations should be deterministic, structured, and traceable |
| Collect optional photo evidence                  | Support feedback and follow-up                                     |
| Separate task completion from biological outcome | Completion does not prove effectiveness                            |
| Prefer mostly FOSS                               | Project values and accessibility                                   |
| No subscription planned                          | Free product vision                                                |

## 9.2 Rejected or discouraged approaches

### LLM-driven care recommendations

Rejected explicitly.

Reason: the user wants a structured, deterministic care engine, not a language
model deciding what a plant needs.

### Cloud/API-dependent inference

Rejected as a core requirement.

Reason: the application should run inference locally and avoid mandatory
external inference services.

### Multiple independent bundled visual models by default

Not preferred.

Reason: duplicated parameters and larger application/model storage. A shared
multi-head model is preferred, provided it works well.

This is not a prohibition on separate models if evidence later demonstrates that
they are necessary.

### Fixed watering schedules as biological truth

Discouraged.

Reason: plant water requirements depend on actual conditions and should not be
reduced to blindly followed calendar intervals.

### Treating task completion as proof of recovery

Explicitly rejected.

Reason: the task may have been ineffective, performed incorrectly, or unrelated
to the actual cause.

### Overengineering the initial model

Discouraged.

Reason: establish a reliable baseline before adding many tasks and heads.

### Building leaf tracking first

Not recommended.

Reason: whole-plant monitoring is a more manageable initial implementation. Leaf
identity and alignment across photographs are harder problems.

### Assuming the product is unique because it uses AI or is open-source

Rejected as a strategic assumption.

Reason: competitors already offer overlapping capabilities.

---

# 10. Open-source and licensing goals

The user wants the project to be as FOSS as reasonably possible.

Potentially open components:

- Application source.
- Model architecture.
- Training code.
- Evaluation and benchmarking code.
- Model weights, when licensing permits.
- Dataset metadata or derived materials, when licensing permits.

Important:

- The application's software licence does not automatically cover datasets or
  model weights.
- Pretrained model licences must be checked.
- Dataset licences must be checked individually.
- Redistribution rights must not be assumed.

Apache-2.0 for model code and GPLv3 for application code were previously
discussed as possible choices, but no final licensing decision has been made.

Do not add licence files or claim that the project is fully open-source without
the user's approval and proper review.

---

# 11. Current implementation status

**The actual implementation status is unknown until Codex inspects the local
project directory.**

The following is what discussions establish, not a claim that the features are
complete.

| Area                                 | Known status from discussions                                        |
| ------------------------------------ | -------------------------------------------------------------------- |
| Model training project               | Exists                                                               |
| Python/CUDA environment              | Exists; `devenv.nix` mentioned                                       |
| Plant image classification pipeline  | Previously reviewed                                                  |
| TF Flowers and Oxford Flowers 102    | Previously used                                                      |
| Dataset sampling weights             | Discussed as hardcoded 0.5 each in a recent model-repository context |
| Mobile application                   | No confirmed implementation details                                  |
| Flutter                              | Recommended, not confirmed                                           |
| Android application                  | No confirmed implementation details                                  |
| iOS application                      | No confirmed implementation details                                  |
| LiteRT/TFLite mobile integration     | Discussed, not confirmed                                             |
| Garden and persistent plant profiles | Planned                                                              |
| Longitudinal plant monitoring        | Planned                                                              |
| Leaf tracking                        | Planned                                                              |
| Structured care engine               | Planned                                                              |
| Task management and evidence         | Planned                                                              |
| Outcome feedback processor           | Planned                                                              |
| Horticultural knowledge base         | Planned                                                              |
| Competitor validation                | Initial discussion/research only                                     |
| Vast.ai                              | Being investigated, not confirmed as active infrastructure           |

Do not mark any planned feature as implemented merely because it has been
discussed extensively.

---

# 12. Known risks and technical challenges

## 12.1 Model quality and generalisation

High training accuracy does not establish good real-world performance.

The previous review described a large training/validation gap.

Investigate:

- Overfitting.
- Dataset leakage.
- Class imbalance.
- Label quality.
- Dataset domain mismatch.
- Real-world image performance.
- Confidence calibration.
- Robustness to lighting, backgrounds, and camera differences.

A model trained on flower datasets should not automatically be treated as a
general plant-health or disease model.

## 12.2 Dataset licensing and provenance

Track:

- Dataset source.
- Licence.
- Label schema.
- Image quality.
- Class distribution.
- Known biases.
- Permitted use and redistribution.

Do not assume that a publicly downloadable dataset is freely redistributable.

## 12.3 Longitudinal image comparison

Repeated photographs may differ because of:

- Lighting.
- Camera.
- Angle.
- Distance.
- Background.
- Plant movement.
- Seasonal changes.

These differences can look like biological changes.

Consider guided capture, repeatable framing, and uncertainty-aware comparisons.

## 12.4 Leaf-level tracking

Individual leaf tracking across photographs is more difficult than whole-plant
assessment.

Potential challenges:

- Occlusion.
- New leaves.
- Leaves falling off.
- Changes in orientation.
- Different image framing.
- Similar-looking leaves.

Do not claim reliable individual-leaf identity tracking until it is evaluated.

## 12.5 Recommendation safety and reliability

Incorrect horticultural advice can damage plants.

Avoid aggressive interventions from a single uncertain prediction.

Use vetted sources for care knowledge, make uncertainty explicit, and ask for
additional evidence when appropriate.

## 12.6 Mobile resource constraints

The model must be practical on ordinary phones.

Measure:

- Model file size.
- RAM consumption.
- Inference latency.
- Battery use.
- Quantised accuracy.
- Hardware acceleration availability.

Do not optimise only for the user's development laptop.

---

# 13. Constraints and things that must not be changed without approval

1. Do not turn the recommendation engine into an LLM-based chatbot.
2. Do not make cloud inference a mandatory application dependency.
3. Do not discard the preference for a shared multi-head model without
   evaluating alternatives.
4. Do not remove the longitudinal monitoring objective.
5. Do not treat individual-leaf tracking as a prerequisite for the first usable
   product.
6. Do not conflate task completion with successful biological outcomes.
7. Do not overwrite historical model predictions when updating the model.
8. Do not discard or overwrite user changes in the local repository.
9. Do not replace the existing NixOS/CUDA setup without understanding it.
10. Do not assume the user's exact GPU model; verify it.
11. Do not assume Flutter, TensorFlow Lite, or any proposed technology has
    already been adopted.
12. Do not invent implementation status.
13. Do not introduce paid APIs or subscriptions as core requirements.
14. Do not make licensing decisions on the user's behalf.
15. Do not expand scope with features that do not support the core gardening
    problem.

The user is learning AI/ML and mobile development. Explain architectural and
technical decisions clearly, and avoid unnecessary complexity.

---

# 14. Unresolved questions

These remain open unless the repository or the user provides newer answers.

## Product

- What exact initial user experience should the MVP deliver?
- Which plant categories should be supported first?
- Should the first release focus on houseplants, outdoor ornamental plants,
  edible plants, or a narrower group?
- What minimum level of identification reliability is acceptable?
- How should users report environmental conditions?
- What is the minimum useful follow-up workflow?
- How should the application handle multiple possible diagnoses?
- How should it prioritise tasks without overwhelming users?

## Model

- Should the project continue with MobileNetV2 or evaluate newer backbones?
- Which tasks should share the backbone?
- Which tasks need separate models?
- How should missing labels be handled?
- What dataset-weighting method should be used?
- Which disease and symptom datasets are appropriate?
- How should confidence be calibrated?
- What is the model's target mobile size and latency?
- Which deployment runtime should be selected?

## Longitudinal analysis

- How should repeated photographs be aligned?
- What observations should be user-provided versus model-derived?
- How should the system distinguish seasonal changes from deterioration?
- When should the system request another photograph?
- How should individual leaves be identified over time?

## Recommendation engine

- Which horticultural sources will form the knowledge base?
- How will care rules be represented and versioned?
- How will conflicting recommendations be resolved?
- How will recommendations account for local climate and environment?
- How should uncertainty thresholds be determined?
- How will the system assess treatment effectiveness without falsely claiming
  causality?

## Mobile application

- Is Flutter the final framework?
- What local database should be used?
- How should images be stored and backed up?
- What Android and iOS versions should be supported?
- How will model updates be distributed?
- Which inference runtime works reliably on both platforms?

## Open source

- What licences should be selected for application code and model code?
- Which model weights can legally be distributed?
- Which datasets can be redistributed?
- What should be published in the repository?

## Infrastructure

- What is the exact Lenovo GPU?
- What is its available VRAM?
- Is the existing CUDA environment reproducible?
- Is Vast.ai economically worthwhile for the actual training workloads?
- What storage and checkpoint strategy should be used for rented instances?

---

# 15. Recommended next steps for Codex

These are instructions for the first Codex session, not permission to
immediately rewrite the project.

## Phase 1 — Establish the actual state

1. Inspect the repository structure.
2. Read the README, project metadata, configuration, and `devenv.nix`.
3. Inspect the model-training code and dataset pipeline.
4. Identify the current model architecture and training configuration.
5. Inspect the latest Git history.
6. Check the working tree for uncommitted and untracked files.
7. Identify the current model export and evaluation pipeline.
8. Determine which findings from the previous repository review still apply.

Produce a concise implementation audit.

Do not modify files during this initial audit.

## Phase 2 — Stabilise the existing model pipeline

After the audit, propose a prioritised plan covering:

- Reproducible training.
- Dataset provenance and licensing.
- Dataset splitting and leakage prevention.
- Validation and test methodology.
- Overfitting.
- Model evaluation.
- Model export.
- Model artefact versioning.
- Automated tests.

Do not begin implementing a large multi-head architecture until the current
baseline is understood and evaluated.

## Phase 3 — Validate product direction

Research and compare existing applications, particularly:

- OpenPlants.
- Planta.
- Viridia.
- PictureThis.

Focus on actual user workflows, not just feature lists.

Identify a specific problem that AtHomeGardenair can solve better.

Do not claim differentiation without evidence.

## Phase 4 — Define the MVP

Propose a minimal useful product that includes:

1. Plant identification.
2. Persistent plant profiles.
3. Timestamped observations.
4. Initial visual assessments.
5. Structured care tasks.
6. Task completion and optional evidence.
7. Follow-up outcome reporting.
8. Basic longitudinal history.

Keep individual-leaf tracking and advanced model features out of the initial
critical path.

## Phase 5 — Design the application architecture

Once the existing model and MVP are understood:

- Evaluate Flutter/Dart.
- Design the local data model.
- Define model-to-application interfaces.
- Choose local image storage.
- Choose local database technology.
- Design task and outcome lifecycles.
- Establish model versioning.
- Plan Android-first development while retaining iOS compatibility.

Do not assume that all architectural proposals in this document should be
implemented exactly as written. Validate them against the repository and
practical constraints.

## Phase 6 — Implement incrementally

Build a working end-to-end application before expanding the AI system.

A sensible order:

1. Basic mobile application.
2. Garden and plant profiles.
3. Photo capture and local persistence.
4. Model inference integration.
5. Structured care tasks.
6. Task completion and evidence.
7. Follow-up outcome tracking.
8. Longitudinal comparisons.
9. Improved model capabilities.
10. Individual-leaf monitoring.

---

# 16. How Codex should work with this handoff

Treat this document as context and design intent, not as proof of
implementation.

When working on the project:

- Inspect before modifying.
- Explain important decisions.
- Prefer small, testable changes.
- Preserve existing working functionality.
- Do not silently change project direction.
- Identify assumptions explicitly.
- Ask before making major architectural or licensing decisions.
- Keep documentation aligned with actual implementation.
- Distinguish completed features from planned features.
- Report test results honestly.
- Avoid unnecessary abstractions and premature optimisation.

The user wants to learn while building the project. Explanations should make the
reasoning behind important implementation decisions understandable.

---

# 17. Final project direction

AtHomeGardenair should not aim to be another plant-identification application.

Identification is an entry point.

The larger product should help users understand an individual plant, monitor its
development, decide what action to take, and learn from what happens afterwards.

The most important product loop is:

**Observe → Assess → Recommend → Act → Collect evidence → Evaluate outcome →
Update plant history → Improve future recommendations.**

The project should prioritise making this loop reliable and genuinely useful
over adding more AI features.

**The ultimate objective is not to build the most impressive plant AI model. It
is to build a trustworthy gardening companion that helps people keep their
plants alive.**
