"""Run the locally downloaded Iris plant classifier on one or more photos.

When the Iris 10 encoder and reference files are present, this runs Iris 10's
documented fusion. The public Hugging Face repository currently supplies the
Iris 9 classifier files only, so the script can also run that classifier as a
clearly labelled fallback.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps
from ai_edge_litert.interpreter import Interpreter


MODEL_DIR = Path(__file__).parent / "models/iris10"
IRIS9_FILES = ("plants.tflite", "labels.txt", "model.json")
IRIS10_FILES = IRIS9_FILES + ("iris10.tflite", "iris10-references.bin", "iris10.json")


def load_metadata() -> tuple[dict, list[str]]:
    with (MODEL_DIR / "model.json").open(encoding="utf-8") as file:
        meta9 = json.load(file)
    labels = (MODEL_DIR / "labels.txt").read_text(encoding="utf-8").split()
    if len(labels) != meta9["classes"]:
        raise ValueError("labels.txt does not match model.json class count")
    return meta9, labels


def make_interpreter(filename: str) -> Interpreter:
    interpreter = Interpreter(model_path=str(MODEL_DIR / filename))
    interpreter.allocate_tensors()
    return interpreter


def infer(interpreter: Interpreter, pixels: np.ndarray) -> np.ndarray:
    input_info = interpreter.get_input_details()[0]
    output_info = interpreter.get_output_details()[0]
    interpreter.set_tensor(input_info["index"], pixels.astype(input_info["dtype"]))
    interpreter.invoke()
    return interpreter.get_tensor(output_info["index"])[0].astype(np.float32)


def center_square(image: Image.Image) -> Image.Image:
    side = min(image.size)
    left = (image.width - side) // 2
    top = (image.height - side) // 2
    return image.crop((left, top, left + side, top + side))


def prepare_iris9(path: Path, meta: dict) -> np.ndarray:
    image = ImageOps.exif_transpose(Image.open(path)).convert("RGB")
    image = center_square(image)
    load_size = meta["load_size"]
    source_size = meta.get("source_size", load_size)
    size = meta["input_size"]
    if image.width > source_size > load_size:
        image = image.resize((source_size, source_size), Image.Resampling.BOX)
    image = image.resize((load_size, load_size), Image.Resampling.BILINEAR)
    offset = (load_size - size) // 2
    image = image.crop((offset, offset, offset + size, offset + size))
    return np.asarray(image, dtype=np.float32)[None, ...]


def prepare_iris10(path: Path) -> np.ndarray:
    image = ImageOps.exif_transpose(Image.open(path)).convert("RGB")
    scale = 384 / max(image.size)
    if scale < 1:
        image = image.resize(
            (round(image.width * scale), round(image.height * scale)),
            Image.Resampling.LANCZOS,
        )
    image = center_square(image).resize((320, 320), Image.Resampling.BICUBIC)
    return np.asarray(image, dtype=np.float32)[None, ...] / 255.0


def predict_iris9(paths: list[Path], meta9: dict, labels: list[str], top: int) -> None:
    interpreter = make_interpreter("plants.tflite")
    scores = np.mean(
        [infer(interpreter, prepare_iris9(path, meta9)) for path in paths], axis=0
    )
    names = meta9["species"]
    print(f"Iris 9 fallback — {meta9['classes']} species")
    for rank, index in enumerate(np.argsort(scores)[::-1][:top], start=1):
        name = names.get(labels[index], labels[index])
        print(f"{rank}. {name}: {scores[index]:.2%}")


def predict_iris10(
    paths: list[Path], meta9: dict, labels: list[str], meta10: dict, top: int
) -> None:
    refs = np.fromfile(MODEL_DIR / "iris10-references.bin", dtype="<f2")
    refs = refs.astype(np.float32).reshape(-1, meta10["dim"])
    rows = np.asarray(meta10["lignes"], dtype=np.int64)
    iris9_to = np.asarray(meta10["iris9"], dtype=np.int64)
    encoder = make_interpreter("iris10.tflite")
    classifier = make_interpreter("plants.tflite")
    fused = []

    for path in paths:
        p9 = infer(classifier, prepare_iris9(path, meta9))
        vector = infer(encoder, prepare_iris10(path))
        vector /= max(float(np.linalg.norm(vector)), 1e-12)

        best = np.full(len(meta10["especes"]), -np.inf, dtype=np.float32)
        np.maximum.at(best, rows, refs @ vector)
        p10 = np.exp(meta10["temperature"] * (best - best.max()))
        p10 /= p10.sum()

        p9_by_species = np.zeros_like(p10)
        np.add.at(p9_by_species, iris9_to, p9)
        weight = meta10["fusion"]["poids_iris9"]
        floor = meta10["fusion"]["plancher"]
        logp = weight * np.log(np.maximum(p9_by_species, floor))
        logp += (1 - weight) * np.log(np.maximum(p10, floor))
        scores = np.exp(logp - logp.max())
        fused.append(scores / scores.sum())

    scores = np.mean(fused, axis=0)
    names = meta9["species"]
    print(f"Iris 10 fusion — {len(meta10['especes'])} species")
    for rank, index in enumerate(np.argsort(scores)[::-1][:top], start=1):
        species_id = meta10["especes"][index]
        print(f"{rank}. {names.get(species_id, species_id)}: {scores[index]:.2%}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", nargs="+", type=Path, help="plant photo(s)")
    parser.add_argument("--top", type=int, default=5, help="number of results")
    args = parser.parse_args()

    missing9 = [name for name in IRIS9_FILES if not (MODEL_DIR / name).is_file()]
    if missing9:
        raise FileNotFoundError(
            "Missing Iris classifier files in " + str(MODEL_DIR) + ": " + ", ".join(missing9)
        )
    for path in args.image:
        if not path.is_file():
            raise FileNotFoundError(f"Image not found: {path}")

    meta9, labels = load_metadata()
    missing10 = [name for name in IRIS10_FILES if not (MODEL_DIR / name).is_file()]
    if missing10:
        print("Iris 10 files are not all published/available; running Iris 9 classifier.")
        print("Missing: " + ", ".join(missing10) + "\n")
        predict_iris9(args.image, meta9, labels, args.top)
    else:
        with (MODEL_DIR / "iris10.json").open(encoding="utf-8") as file:
            meta10 = json.load(file)
        predict_iris10(args.image, meta9, labels, meta10, args.top)


if __name__ == "__main__":
    main()
