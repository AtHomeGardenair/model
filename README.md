# AtHomeGardenair

> [!WARNING]
> This project is in VERY early development, if you wanna use it as it is right now, understand that you are a tester, not a user. Contributions greatly appreciated!

This repository is the AI model empowering a fully local, offline, privacy-first personalized garden care app AtHomeGardenair

# AtHomeGardenair Model(s)
This repository contains all of the ai model(s) that power the AtHomeGardenair apps

## Roadmap (Rough)

### Immediate TODOs

   - [ ] Make detection more reliable (See [Current stats](#current-stats))
   - [ ] Expand dataset
   - [ ] Unhealthy leaf detection
   - [ ] Potted/Grounded detection

### Future scope

  - [ ] Care knowledge for each plant
  - [ ] Ability to recognize dry leaves/unhealthy soil/diseases/infections/anything your plant may not like
  - [ ] Ability to tell the user what to do about it
    - [ ] Create actionable tasks based on it and encourage the user to do them and submit feedback for even more info
  - [ ] Historical plant tracking
  - [ ] Android/iOS app(s) (Different repo)

### Stretch goals (May or may not happen)

  - [ ] Optional internet connectivity for weather/backup/other features (opt-in)

## For Developers

### Main stack

 - Python
 - Tensorflow
 - uv
 - MobileNetV2 Backbone

### How to contribute/modify

 1. Fork and clone the repo
 2. Run `uv sync` to download all dependencies
 4. Run `source .venv/bin/activate` to enter the virtualenv

### Running the model

 1. Run `uv sync` to download dependencies
 3. cd into src/plantai
 2. Run `uv run main.py` to run/test the model with an image link
 3. Add the `--retrain` flag to regenerate class names, the model, and accuracy graphs

### Current stats

**Accuracy**

![accuracy](src/plantai/training/visualization/accuracy.png)

**Loss**

![loss](src/plantai/training/visualization/loss.png)

## Project License

See [LICENSE](LICENSE). Datasets, pre-trained weights, and model artifacts licensing below

## Credits/Attributions

### Datasets

#### Tensorflow datasets (Oxford Flowers 102 + TF_flowers)

- Source: [TFDS Repository](https://github.com/tensorflow/datasets)
- License: [Apache 2.0](https://github.com/tensorflow/datasets/blob/master/LICENSE)
- Usage: Datasets for training

#### MobileNetV2

- Source: [Repository](https://github.com/tensorflow/models/tree/master/research/slim/nets/mobilenet)
- License: [Apache 2.0](https://github.com/tensorflow/models/blob/master/LICENSE)
- Usage: Pre-trained backbone for image recognition

#### Iris (Iris 9 classifier)

- Source: [Model repository](https://huggingface.co/brunopaiva15/iris)
- License: [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)
- Usage: Locally run plant identification model for testing
