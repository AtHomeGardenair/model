import PIL
import tensorflow as tf
from tensorflow import keras
import pathlib

# Fetch a database of RGB color images of flowers with their correct household names
# TODO: migrate to tfds and load the data from there, i will be loading a lot of things

dataset_url = "https://storage.googleapis.com/download.tensorflow.org/example_images/flower_photos.tgz"
archive = keras.utils.get_file(origin=dataset_url, extract=True)
data_dir = pathlib.Path(archive) / "flower_photos"

# load 32 180x180 images simultaneously
batch_size = 32
img_height = 180
img_width = 180

# Tensorflow's builtin algorithm to optimize the memory allocation
AUTOTUNE = tf.data.AUTOTUNE

# Number of different possible labels/outputs
num_classes = 5

train_ds = keras.utils.image_dataset_from_directory(
    data_dir,
    # Use 20 percent of the dataset for testing/validation (keep the currect answers)
    validation_split=0.2,
    # leave 80% for training
    subset="training",
    seed=123,
    # convert all photos to 180x180
    image_size=(img_height, img_width),
    # split the images into batches in a list, each item is a group of 32 images
    # the shape of each item is a tensor (multidimentional vector) with these properties  ( 32 (num of images), 180 , 180 (width/height), 3 (color channels))
    batch_size=batch_size,
)

val_ds = keras.utils.image_dataset_from_directory(
    data_dir,
    validation_split=0.2,
    # Use 20 percent for training (automatically splits minority to validation)
    subset="validation",
    # Same seed so the training output and validation on said training can be linked together
    seed=123,
    image_size=(img_height, img_width),
    batch_size=batch_size,
)

# Define a layer to rescale all 3 rgb values to a float between 0 and 1, large inputs can skew the data
normalization_layer = keras.layers.Rescaling(1.0 / 255)

# Put images in cache while training with them (.cache) and preprocess data before executing the model (prefetch) for better performance
train_ds = train_ds.cache().prefetch(buffer_size=AUTOTUNE)

model = keras.models.Sequential(
    [
        normalization_layer,
        # seperate the red, green, and blue values into seperate 2d planes with the dimensions of the image
        keras.layers.Conv2D(32, 3, activation="relu"),
        keras.layers.MaxPool2D(),
        keras.layers.Conv2D(32, 3, activation="relu"),
        keras.layers.MaxPool2D(),
        keras.layers.Conv2D(32, 3, activation="relu"),
        keras.layers.MaxPool2D(),
        # Take the grids and FLATTEN them into a 1D array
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

# Define a fitness  function for what input to train with, what to train against, and how many times per run
model.fit(train_ds, validation_data=val_ds, epochs=10)
