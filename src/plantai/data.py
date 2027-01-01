import json
from pathlib import Path
from zipfile import ZipFile
import shutil
from huggingface_hub import HfApi
import tensorflow as tf
import tensorflow_datasets as tfds
import keras

download_path = Path(__file__).resolve().parent / "data"
folder = download_path / "leaves"

batch_size: int = 32
img_height: int = 256
img_width: int = 256
CLASS_NAMES_PATH = "training/model/class_names.json"


# Tensorflow's builtin algorithm to optimize the memory allocation
AUTOTUNE = tf.data.AUTOTUNE


# Convert all images to 180x180
def preprocess(image, label):
    return tf.image.resize(image, (img_height, img_width)), label


def huggingFace():
    hfapi = HfApi()

    path = hfapi.hf_hub_download(
        repo_id="chrisandrei/MegaPlant",
        repo_type="dataset",
        filename="leaves.zip",
        local_dir=download_path,
    )
    return path


def load_local(directory: Path):
    class_folders = sorted(  # Sort all folder names in the path recursively
        folder.name for folder in directory.iterdir() if folder.is_dir()
    )
    options = dict(
        directory=directory,
        class_names=class_folders,  # Use the folder names defined above, excluding bg w/o leaves
        validation_split=0.2,
        seed=123,
        batch_size=None,
        shuffle=True,
        image_size=(img_height, img_width),
    )
    train = keras.utils.image_dataset_from_directory(
        subset="training",
        **options,
    )
    val = keras.utils.image_dataset_from_directory(
        subset="validation",
        **options,
    )

    class_names: list[str] = train.class_names

    # train = train.map(preprocess, num_parallel_calls=AUTOTUNE)
    # val = val.map(preprocess, num_parallel_calls=AUTOTUNE)
    return train, val, class_names


def load_data():
    directory = run()
    train, val, class_names = load_local(directory)

    train = train.shuffle(2000, seed=123).batch(batch_size).prefetch(AUTOTUNE)
    val = val.batch(batch_size).prefetch(AUTOTUNE)
    val_ds_by_name = {"megaplants": val}
    # Return the batched training dataset so model.fit() can use it
    return train, val_ds_by_name, len(class_names), class_names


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


def extract(folder):
    with ZipFile(folder) as zipfile:
        zipfile.extractall(path=download_path)


def flatten(folder):
    if Path(folder / "unhealthy").is_dir():
        for class_dir in Path(folder / "unhealthy").iterdir():
            if not Path(folder / class_dir.name).exists():
                shutil.move(class_dir, folder)
        Path(folder / "unhealthy").rmdir()


def save_classes(class_names):

    with open(CLASS_NAMES_PATH, "w") as f:
        json.dump(class_names, f)

    return class_names


def run():
    if not Path(folder).is_dir():
        leaves_folder = huggingFace()
        extract(leaves_folder)
    flatten(folder)

    return folder


if __name__ == "__main__":
    print(run())
