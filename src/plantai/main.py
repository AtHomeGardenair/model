import argparse
import enum
import hashlib
import json

import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
import tensorflow_datasets as tfds
from scipy import io
from tensorflow import keras

CLASS_NAMES_PATH = "training/model/class_names.json"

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
    # Every tfds dataset is loaded with: (tfds name, [train split, validation split]).
    # Add new datasets here.
    # TODO: load other datasets
    
    sources = [
        ("tf_flowers", ["train[:80%]", "train[80%:]"]),
        ("oxford_flowers102", ["train", "validation"]),
    ]

    # Fetch a database of RGB images of flowers with their correct names, formatted correctly
    loaded = []
    for name, splits in sources:
        (train, val), info = load_tfds(name, splits)
        loaded.append((train, val, info))

    ALIASES = {
        "common dandelion": "dandelion",
        "sunflower": "sunflower",
        "sunflowers": "sunflower",
        "rose": "rose",
        "roses": "rose",
    }

    def canonicalize(name):
        return ALIASES.get(name.strip().lower(), name.strip().lower())

    # Build stable global class list + name->id map (first-seen order).
    class_names = []
    name_to_id = {}
    for _, _, info in loaded:
        for name in info.features["label"].names:
            canon = canonicalize(name)
            if canon not in name_to_id:
                name_to_id[canon] = len(class_names)
                class_names.append(canon)

    # tf.gather splices tensors based on index, here it will help remap all images to their new global indexes following the combined class names
    def relabel(mapping):
        return lambda image, label: (image, tf.gather(mapping, label))

    train_streams = []
    val_sets = []
    weights = []
    for train, val, info in loaded:
        source_names = info.features["label"].names
        mapping = tf.constant(
            [name_to_id[canonicalize(n)] for n in source_names], dtype=tf.int64
        )
        # Repeat each souce indefenitely and let it be a random sample, that way it doesnt train on the same pictures 80 times over
        train_streams.append(train.map(relabel(mapping)).repeat())
        val_sets.append(val.map(relabel(mapping)))
        # Weigh each dataset by how many classes it has
        weights.append(len(source_names))

    # Tf_flowers has 5 classes, oxford has 102, weigh them according to their proportion
    # weights = [w / sum(weights) for w in weights]
    weights = [0.5 for w in weights]

    mixed = tf.data.Dataset.sample_from_datasets(train_streams, weights, 123)

    # Put the dataset definitions into a function so it can be reused
    def pipeline(ds, shuffle=False):
        # Resize images before batching them for training or evaluation.
        ds = ds.map(preprocess, num_parallel_calls=AUTOTUNE)
        # Shuffle training examples, while keeping validation order stable.
        if shuffle:
            ds = ds.shuffle(2000, seed=123)
        return ds.batch(batch_size).prefetch(buffer_size=AUTOTUNE)

    # Sample 100 batches in the proportions defined above, so 4% (5/107) of the images are from tf_flowers, the rest from oxford.
    train_ds = pipeline(mixed, shuffle=True).take(100)

    # Keep validation datasets separate so performance on each source is visible.
    val_ds_by_name = {
        name: pipeline(val_set)
        for (name, _), val_set in zip(sources, val_sets)
    }

    # Set the number of classes to the total between all datasets
    num_classes = len(class_names)
    return train_ds, val_ds_by_name, num_classes, class_names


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
            # Randomly remove 50% of the data (set it to 0) so the AI trains a different batch each time
            keras.layers.Dropout(0.5),
            # Apply wheights, these are initially random but change based on the loss function
            keras.layers.Dense(128, activation="relu"),
            # Ranks each option on how much chance the AI thinks it has to be the correct option, these guesses then get rated by the loss function
            keras.layers.Dense(num_classes, name="outputs"),
        ]
    )
    return model


def train_model(num_classes, train_ds, val_ds_by_name, epochs):
    model = create_model(num_classes)
    model.compile(
        optimizer="adam",
        # standard loss function to measure how far the rated probability of each guess is from the actual guess
        loss=keras.losses.SparseCategoricalCrossentropy(from_logits=True),
        metrics=["accuracy"],
    )


    early_stopping = keras.callbacks.EarlyStopping(
        monitor="val_loss",
        patience=3,
        restore_best_weights=True,
        verbose=1,
    )

    # Early stopping needs one validation stream, so combine the datasets for epoch selection.
    # We still evaluate and report each source separately after training.
    val_ds_combined = None
    for val_ds in val_ds_by_name.values():
        val_ds_combined = (
            val_ds if val_ds_combined is None else val_ds_combined.concatenate(val_ds)
        )

    # Store per-epoch training and combined-validation metrics in the History object.
    history = model.fit(
        train_ds,
        validation_data=val_ds_combined,
        epochs=epochs,
        callbacks=[early_stopping],
    )
    best_index = min(
        range(len(history.history["val_loss"])),key=history.history["val_loss"].__getitem__
    )
    print(
        f"Best epoch: {best_index + 1}",
        f"combined val_loss: {history.history['val_loss'][best_index]:.4f}"
    )

    # EarlyStopping restored the best epoch's weights; measure those weights on each source.
    for name, val_ds in val_ds_by_name.items():
        loss, accuracy = model.evaluate(val_ds, verbose=2)
        print(f"{name}: loss={loss:.4f}, accuracy={accuracy:.2%}")

    return (model, history)


def statistics(model, history, epochs):
    """
    Prints model statistics and compares validation vs training accuracy and loss
    """
    # Print a summary of the inputs/outputs at each layer
    model.summary()

    # Visualize accuracy and loss
    acc = history.history["accuracy"]
    val_acc = history.history["val_accuracy"]
    loss = history.history["loss"]
    val_loss = history.history["val_loss"]
    graph_range = range(len(acc))
    print(acc)

    # Compare training accuracy with validation accuracy to see how well the model genralizes
    plt.figure(figsize=(8, 8))
    plt.subplot(1, 2, 1)
    plt.plot(graph_range, acc, label="Training Accuracy")
    plt.plot(graph_range, val_acc, label="Validation Accuracy")
    plt.legend(loc="lower right")
    plt.title("Training and Validation Accuracy")
    plt.savefig("training/visualization/accuracy.png")

    # Same with loss
    plt.figure(figsize=(8, 8))
    plt.subplot(1, 2, 1)
    plt.plot(graph_range, loss, label="Training Loss")
    plt.plot(graph_range, val_loss, label="Validation Loss")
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


def test_big(model, img_array, class_names):
    predictions = model.predict(img_array)
    score = tf.nn.softmax(predictions[0])

    print_output(score, class_names)

def test_image(class_names):
    picture_url = input("Please enter an image url: ")
    converted_image = convert_image(picture_url)
    test_small(converted_image, compressed_model_load(), class_names)

def main():
    if retrain:
        epochs = 25
        train_ds, val_ds_by_name, num_classes, class_names = load_data()


        # Store class_names in a seperate file so they can be reused, and be present without retraining
        with open(CLASS_NAMES_PATH, "w") as f:
            json.dump(class_names, f)
        model, history = train_model(num_classes, train_ds, val_ds_by_name, epochs)
        statistics(model, history, epochs)
        compressed_model_save(model)
    else:
        # Read the class names from latest training during testing
        with open(CLASS_NAMES_PATH, "r") as f:
            class_names = json.load(f)
        test_image(class_names)




if __name__ == "__main__":
    main()
