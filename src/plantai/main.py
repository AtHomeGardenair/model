import enum

import tensorflow as tf
import argparse
import matplotlib.pyplot as plt
from tensorflow import keras
import hashlib
import numpy as np
import tensorflow_datasets as tfds
from scipy import io
import json

CLASS_NAMES_PATH = "training/model/class_names.json"

# TODO: load other datasets


# load 32 180x180 images simultaneously during training
batch_size = 32
img_height = 180
img_width = 180

parser = argparse.ArgumentParser(description="Sets retraining")
parser.add_argument(
    "--retrain", action="store_true", help="whether to retrain or only test"
)
args = parser.parse_args()

retrain = args.retrain

# Tensorflow's builtin algorithm to optimize the memory allocation
AUTOTUNE = tf.data.AUTOTUNE


# Convert all images to 180x180
def preprocess(image, label):
    return tf.image.resize(image, (img_height, img_width)), label


def load_tfds(name, splits):
    datasets, info = tfds.load(
        name,
        data_dir="data/tfds",
        split=splits,
        # Turn dictionaries with metadata into flat tuples, easier to map
        as_supervised=True,
        # Inclode metadata (such as number of classes that we use later)
        with_info=True,
        # Randomize the shards (groups of files) so the AI doesn't overfit for a single pattern
        shuffle_files=True,
    )
    return datasets, info


def load_data():
    # Fetch a database of RGB images of flowers with their correct names, formatted correctly
    (flowers_train, flowers_val), flowers_info = load_tfds(
        "tf_flowers", ["train[:80%]", "train[80%:]"]
    )
    (oxford_train, oxford_val), oxford_info = load_tfds(
        "oxford_flowers102", ["train", "validation"]
    )

    # Names of the classes, final possible outputs
    flowers_names = flowers_info.features["label"].names
    oxford_names = oxford_info.features["label"].names
    class_names = flowers_names + oxford_names
    # print(class_names)

    ALIASES = {
        "common dandelion": "dandelion",  # Taraxacum officinale
        "sunflower": "sunflower",  # Helianthus annuus
        "sunflowers": "sunflower",
        "rose": "rose",  # Rosa
        "roses": "rose",
    }

    def canonicalize(name):
        return ALIASES.get(name.strip().lower(), name.strip().lower())

    # Build stable global class list + name->id map (first-seen order).
    all_names = flowers_names + oxford_names
    class_names = []
    name_to_id = {}
    for name in all_names:
        canon = canonicalize(name)
        if canon not in name_to_id:
            name_to_id[canon] = len(class_names)
            class_names.append(canon)

    flowers_map = tf.constant(
        [name_to_id[canonicalize(n)] for n in flowers_names], dtype=tf.int64
    )
    oxford_map = tf.constant(
        [name_to_id[canonicalize(n)] for n in oxford_names], dtype=tf.int64
    )

    def relabel(mapping):
        return lambda image, label: (image, tf.gather(mapping, label))

    # Repeat each souce indefenitely and let it be a random sample, that way it doesnt train on the same pictures 80 times over
    flowers_stream = flowers_train.map(relabel(flowers_map)).repeat()
    oxford_stream = oxford_train.map(relabel(oxford_map)).repeat()

    # Tf_flowers has 5 classes, oxford has a 102, weigh them according to their proportion
    weights = [5 / 107, 102 / 107]

    mixed = tf.data.Dataset.sample_from_datasets(
        [flowers_stream, oxford_stream], weights, 123
    )
    # tf.gather splices tensors based on index, here it will help remap all images in tf_flowers and oxford_flowers102 to their new global indexes in flowers_map and oxford_map following the new combined class names

    # Put the dataset definitions into a function so it can be reused
    def pipeline(ds):
        return (
            ds.map(preprocess, num_parallel_calls=AUTOTUNE)
            # Shuffle randomly
            .shuffle(2000, seed=123)
            # In batches of 32 images
            .batch(batch_size)
            # Preload the next batch while this one is training
            .prefetch(buffer_size=AUTOTUNE)
        )

    # Sample 100 from both sets in the proportions defined above, so 4% (5/107) of the images are from tf_flowers, the rest from oxford.
    train_ds = pipeline(mixed).take(100)

    val_ds = pipeline(
        flowers_val.map(relabel(flowers_map)).concatenate(
            oxford_val.map(relabel(oxford_map))
        )
    )

    # Set the number of classes to the total between 2 datasets
    num_classes = len(class_names)
    return train_ds, val_ds, num_classes, class_names


def create_model(num_classes):

    # Add a MobileNetV2 layer (called a "pretrained backbone") so I don't have to teach the model basic stuff like shapes
    backbone = keras.applications.MobileNetV2(
        input_shape=(img_height, img_width, 3),
        include_top=False,
        weights="imagenet",
    )

    # MobileNetV2 is already trained to tell shapes and borders apart from each other so we dont need to adjust the weights
    backbone.trainable = False

    model = keras.models.Sequential(
        [
            # Standardize the input
            keras.Input(shape=(img_height, img_width, 3), name="keras_tensor"),
            ## Data Augmentation (Training only)
            # Before this, the accuracy graphs show the model very accurate for the training set, but way less accurate for the validation set
            # Meaning the model has been overfit to the training set and cannot genralize to recognize other images
            # Data augmentation adds random, realistic variation to the data to break uneeded patterns and pick up on the real ones
            # Randomly flip images horizontaly, this happens individually per image so the shape is height * width * 3 color channels
            keras.layers.RandomFlip("horizontal"),
            # Randomly rotate each image
            keras.layers.RandomRotation(0.1),
            # Randomly rotate each image
            keras.layers.RandomZoom(0.1),
            # All changes above are possible transformations for an actual image, camera flip, different angle, wierd zoom
            #  rescale all 3 rgb values to a float between -1 and 1, as expected by MobileNetV2
            keras.layers.Rescaling(1.0 / 127.5, offset=-1),
            # Call MobileNet
            backbone,
            # seperate the red, green, and blue values into seperate 2d planes with the dimensions of the image
            # keras.layers.Conv2D(32, 3, activation="relu"),
            # keras.layers.MaxPool2D(),
            # keras.layers.Conv2D(32, 3, activation="relu"),
            # keras.layers.MaxPool2D(),
            # keras.layers.Conv2D(32, 3, activation="relu"),
            # keras.layers.MaxPool2D(),
            # Take the grids and FLATTEN them into a single 1D array
            # keras.layers.Flatten(),
            # Take the average of the values for all 1280 of the features per image, there are multiple values because each feature shows up many times in the image
            keras.layers.GlobalAveragePooling2D(),
            # Randomly remove 20% of the data (set it to 0) so the AI trains a different batch each time
            keras.layers.Dropout(0.2),
            # Apply wheights, these are initially random but change based on the loss function
            keras.layers.Dense(128, activation="relu"),
            # Ranks each option on how much chance the AI thinks it has to be the correct option, these guesses then get rated by the loss function
            keras.layers.Dense(num_classes, name="outputs"),
        ]
    )
    return model


def train_model(num_classes, train_ds, val_ds, epochs):
    model = create_model(num_classes)
    model.compile(
        optimizer="adam",
        # standard loss function to measure how far the rated probability of each guess is from the actual guess
        loss=keras.losses.SparseCategoricalCrossentropy(from_logits=True),
        metrics=["accuracy"],
    )

    # Define a fitness function for what input to train with, what to train against, and how many times per run
    # Store a log of the results per epoch in history
    history = model.fit(train_ds, validation_data=val_ds, epochs=epochs)
    print(model.evaluate(val_ds, verbose=2))

    return (model, history)


def statistics(model, history, epochs):
    """
    Prints model statistics and compares validation vs training accuracy and loss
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

    # Same with loss
    plt.figure(figsize=(8, 8))
    plt.subplot(1, 2, 1)
    plt.plot(epochs_range, loss, label="Training Loss")
    plt.plot(epochs_range, val_loss, label="Validation Loss")
    plt.legend(loc="upper right")
    plt.title("Training and Validation Loss")
    plt.savefig("training/visualization/loss.png")


# Compress the model using TFLite to make it usable on device


def compressed_model_save(model):

    converter = tf.lite.TFLiteConverter.from_keras_model(model)
    tflite_model = converter.convert()

    # Save the smaller model
    with open("training/model/model.tflite", "wb") as f:
        f.write(tflite_model)


def compressed_model_load():

    TF_MODEL_FILE_PATH = "training/model/model.tflite"
    interpreter = tf.lite.Interpreter(model_path=TF_MODEL_FILE_PATH)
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


def print_output(score, class_names, top=5, min_confidence=0.10):
    # Put all scores per class in a flat list
    score = np.asarray(score)
    # sort by decending order of confidence
    top_indicies = np.argsort(score)[::-1][:top]
    best = top_indicies[0]

    # Always show the top guess, indicate when unsure
    if score[best] < min_confidence:
        print(
            f"Uncertain. Best guess: {class_names[best]} ({score[best]:.2%}) confidence"
        )
        return

    for rank, i in enumerate(top_indicies, start=1):
        # Dont print scores less than 10% confident
        if score[i] < min_confidence:
            break
        print(f"{rank}. {class_names[i]}: {score[i]:.2%}")


def test_small(img_array, classify_lite, class_names):
    predictions_lite = classify_lite(keras_tensor=img_array)["output_0"]
    score_lite = tf.nn.softmax(predictions_lite[0])

    print_output(score_lite, class_names)


def main():
    if retrain:
        epochs = 25
        train_ds, val_ds, num_classes, class_names = load_data()

        # Store class_names in a seperate file so they can be reused, and be present without retraining
        with open(CLASS_NAMES_PATH, "w") as f:
            json.dump(class_names, f)
        model, history = train_model(num_classes, train_ds, val_ds, epochs)
        statistics(model, history, epochs)
        compressed_model_save(model)
    else:
        # Read the class names from latest training during testing
        with open(CLASS_NAMES_PATH, "r") as f:
            class_names = json.load(f)

    picture_url = input("Please enter an image url: ")

    converted_image = convert_image(picture_url)

    test_small(converted_image, compressed_model_load(), class_names)


if __name__ == "__main__":
    main()


def test_big(model, img_array, class_names):
    predictions = model.predict(img_array)
    score = tf.nn.softmax(predictions[0])

    print_output(score, class_names)
