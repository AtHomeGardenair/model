# PlantAI

>[!ALERT]
> This project is in VERY early development, if you wanna use it as it is right now, understand that you are a tester, not a user. Contributions greatly appreciated!

PlantAI (Name not finalized, need sugestions) is the AI model empowering a fully local, offline, privacy-first personalized garden care app

How much have you spent on plants just to have them die within a week? Cuz apparently you can water plants "too much"?? And alot of them need different types of soil?? And fertilizers should help?? Sometimes?? But dont use them alot cuz thats actually bad for the soil?? 

All you wanted was some natural beauty and now your hobby has turned into a full time research project, and you're pretty sure you can fit right in with a panel of biologists and botanists.
You could just buy an automatic gardening system, but wheres the fun in that?
You used to like gardening but all of a sudden you have to pick between reading a bunch of nerdy stuff you barely understand, or letting a clanker take over your hobby

But there is another way.

What if you could do all the fun, physical parts of gardening (watering, picking fruit, planting, potting, etc.) and let AI handle all the boring nerdy stuff? 

This repository is just the model, which is going to do alot of stuff, but right now just recognizes plants, and it is NOT reliable, have some (a ton of) patience

## Features:

  I'm aware that alot of similar(ish) solutions already exist, here's why this is much better than all of them

  -  Fully offline => No subscriptions!
     The app will be fully free, *always*
  - No servers => No data farming and NO ads

#### Immediate TODOs:
   - [ ] Make detection more reliable
   - [ ] Expand dataset
   - [ ] Unhealthy leaf detection

#### Future scope:
  - [ ] Care knowledge for each plant
  - [ ] Ability to recognize dry leaves/unhealthy soil/diseases/infections/anything your plant may not like
  - [ ] Ability to tell the user what to do about it
    - [ ] Create actionable tasks based on it and encourage the user to do them and submit feedback for even more info
  - [ ] Historical plant tracking
  - [ ] Android/iOS app(s) (Different repo)

#### Stretch goals (May or may not happen):
  - [ ] Optional internet connectivity for weather/backup/other features (opt-in)



## Development

### Main stack
 - Python
 - Tensorflow
 - uv

### How to contribute/modify
 - Fork and clone the repo
 - Run 'uv sync' to download all dependencies
 - Run 'source .venv/bin/activate' to enter the virtualenv

### Running the model
 - Run 'uv run src/main.py' to run/test the model with an image link
 - Add the '--retrain' flag to regenerate class names, the model, and accuracy graphs

### Current stats

**Accuracy**

![accuracy](src/plantai/training/visualization/accuracy.png)

**Loss**

![loss](src/plantai/training/visualization/loss.png)

## License

See [LICENSE](LICENSE). Dataset, pretrained-weight, and model-artifact terms may be separate.
