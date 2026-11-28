import tensorflow as tf
import matplotlib.pyplot as plt
from tensorflow import keras
import tensorflow_datasets as tfds

# TODO: load other datasets

# load 32 180x180 images simultaneously during training
batch_size = 32
img_height = 180
img_width = 180

# Tensorflow's builtin algorithm to optimize the memory allocation
AUTOTUNE = tf.data.AUTOTUNE

# Fetch a database of RGB images of flowers with their correct names
(train_ds, val_ds), metadata = tfds.load(
    "tf_flowers",
    # Download into ./data
    data_dir="data/tfds",
    # Use 80% for training, 20% for val
    split=["train[:80%]", "train[80%:]"],
    # Turn dictionaries with metadata into flat tuples, easier to map
    as_supervised=True,
    # Inclode metadata (such as number of classes that we use later)
    with_info=True,
    # Randomize the shards (groups of files) so the AI doesn't overfit for a single pattern
    shuffle_files=True,
)

# Number of different possible labels/outputs)
num_classes = metadata.features["label"].num_classes


# Convert all images to 180x180
def preprocess(image, label):
    return tf.image.resize(image, (img_height, img_width)), label


train_ds = (
    train_ds.map(preprocess, num_parallel_calls=AUTOTUNE)
    # Load images into cache
    .cache()
    # Shuffle randomly
    .shuffle(1000, seed=123)
    # In batches of 32 images
    .batch(batch_size)
    # Preload the next batch while this one is training
    .prefetch(buffer_size=AUTOTUNE)
)

val_ds = (
    val_ds.map(preprocess, num_parallel_calls=AUTOTUNE)
    .cache()
    .shuffle(1000, seed=123)
    .batch(batch_size)
    .prefetch(buffer_size=AUTOTUNE)
)


model = keras.models.Sequential(
    [
        #  rescale all 3 rgb values to a float between 0 and 1, large inputs can skew the data
        keras.layers.Rescaling(1.0 / 255),
        # seperate the red, green, and blue values into seperate 2d planes with the dimensions of the image
        keras.layers.Conv2D(32, 3, activation="relu"),
        keras.layers.MaxPool2D(),
        keras.layers.Conv2D(32, 3, activation="relu"),
        keras.layers.MaxPool2D(),
        keras.layers.Conv2D(32, 3, activation="relu"),
        keras.layers.MaxPool2D(),
        # Take the grids and FLATTEN them into a single 1D array
        keras.layers.Flatten(),
        # Apply wheights, these are initially random but change based on the loss function
        keras.layers.Dense(128, activation="relu"),
        # Ranks each option on how much chance the AI thinks it has to be the correct option, these guesses then get rated by the loss function
        keras.layers.Dense(num_classes),
    ]
)

model.compile(
    optimizer="adam",
    # standard loss function to measure how far the rated probability of each guess is from the actual guess
    loss=keras.losses.SparseCategoricalCrossentropy(from_logits=True),
    metrics=["accuracy"],
)

# Define a fitness function for what input to train with, what to train against, and how many times per run
# Store a log of the results per epoch in history
epochs = 40
history = model.fit(train_ds, validation_data=val_ds, epochs=epochs)
model.evaluate(val_ds, verbose=2)
model.summary()


# Visualize accuracy and loss
acc = history.history["accuracy"]
val_acc = history.history["val_accuracy"]
loss = history.history["loss"]
val_loss = history.history["val_loss"]
epochs_range = range(epochs)

plt.figure(figsize=(8, 8))
plt.subplot(1, 2, 1)
plt.plot(epochs_range, acc, label="Training Accuracy")
plt.plot(epochs_range, val_acc, label="Validation Accuracy")
plt.legend(loc="lower right")
plt.title("Training and Validation Accuracy")
plt.savefig("training/visualization/accuracy.png")

plt.figure(figsize=(8, 8))
plt.subplot(1, 2, 1)
plt.plot(epochs_range, loss, label="Training Loss")
plt.plot(epochs_range, val_loss, label="Validation Loss")
plt.legend(loc="upper right")
plt.title("Training and Validation Loss")
plt.savefig("training/visualization/loss.png")
