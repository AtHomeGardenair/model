import tensorflow as tf
import matplotlib.pyplot as plt
from tensorflow import keras
import hashlib
import numpy as np
import tensorflow_datasets as tfds

# TODO: load other datasets

# load 32 180x180 images simultaneously during training
batch_size = 32
img_height = 180
img_width = 180
retrain = True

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

# Names of the classes, final possible outputs
class_names = metadata.features["label"].names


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

print(class_names)

val_ds = (
    val_ds.map(preprocess, num_parallel_calls=AUTOTUNE)
    .cache()
    .shuffle(1000, seed=123)
    .batch(batch_size)
    .prefetch(buffer_size=AUTOTUNE)
)


model = keras.models.Sequential(
    [
        ## Data Augmentation
        # Before this, the accuracy graphs show the model very accurate for the training set, but way less accurate for the validation set
        # Meaning the model has been overfit to the training set and cannot genralize to recognize other images
        # Data augmentation adds random, realistic variation to the data to break uneeded patterns and pick up on the real ones
        # Randomly flip images horizontaly, this happens individually per image so the shape is height * width * 3 color channels
        keras.layers.RandomFlip("horizontal", input_shape=(img_height, img_width, 3)),
        # Randomly rotate each image
        keras.layers.RandomRotation(0.1),
        # Randomly rotate each image
        keras.layers.RandomZoom(0.1),
        # All changes above are possible transformations for an actual image, camera flip, different angle, wierd zoom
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
        # Randomly remove 20% of the data (set it to 0) so the AI trains a different batch each time
        keras.layers.Dropout(0.2),
        # Apply wheights, these are initially random but change based on the loss function
        keras.layers.Dense(128, activation="relu"),
        # Ranks each option on how much chance the AI thinks it has to be the correct option, these guesses then get rated by the loss function
        keras.layers.Dense(num_classes, name="outputs"),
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


def statistics():
    """
    Prints model statistics and compares validation vs training accuracy
    """
    model.summary()
    # Print a summary of the inputs/outputs at each layer

    # Visualize accuracy and loss
    acc = history.history["accuracy"]
    val_acc = history.history["val_accuracy"]
    loss = history.history["loss"]
    val_loss = history.history["val_loss"]
    epochs_range = range(epochs)

    # Compare training accuracy with validation accuracy to see how well the model genralizes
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


if retrain:
    statistics()

#
# Compress the model using TFLite to make it usable on device


def compress_model():

    converter = tf.lite.TFLiteConverter.from_keras_model(model)
    tflite_model = converter.convert()

    # Save the smaller model
    with open("training/model/model.tflite", "wb") as f:
        f.write(tflite_model)

    TF_MODLE_FILE_PATH = "training/model/model.tflite"

    interpreter = tf.lite.Interpreter(model_path=TF_MODLE_FILE_PATH)
    classify_lite = interpreter.get_signature_runner("serving_default")
    return classify_lite


def convert_image(picture_url):
    # Convert 1 image into the standard dimensions and put it in an array with one element (the model expects a 3d vector)
    # Reusing the filename makes keras reuse the cached file instead of the one passed in, so assign a new name each time by hashing it
    fname = hashlib.sha256(picture_url.encode()).hexdigest() + ".jpg"
    picture_path = keras.utils.get_file(
        fname, origin=picture_url, cache_dir="./data/keras/"
    )

    img = keras.utils.load_img(picture_path, target_size=(img_height, img_width))

    img_array = keras.utils.img_to_array(img)
    img_array = tf.expand_dims(img_array, 0)
    return img_array


def print_output(score):
    print(
        "This is most likely a {} ({:.2f}% confidence).".format(
            class_names[np.argmax(score)].rstrip("s"), 100 * np.max(score)
        )
    )


def test_big(img_array):
    predictions = model.predict(img_array)
    score = tf.nn.softmax(predictions[0])

    print_output(score)


def test_small(img_array, classify_lite):
    predictions_lite = classify_lite(keras_tensor=img_array)["output_0"]
    score_lite = tf.nn.softmax(predictions_lite[0])

    print_output(score_lite)


picture_url = input("Please enter an image url: ")


converted_image = convert_image(picture_url)

# test_big(converted_image)
test_small(converted_image, compress_model())

# print(np.max(np.abs(predictions - predictions_lite)))
