"""Print ONNX predictions for every JPEG or PNG file in a folder."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import onnxruntime as ort
from PIL import Image, UnidentifiedImageError

from app import CLASSES, ROOT_DIR, preprocess, softmax

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png"}


def main() -> None:
    parser = argparse.ArgumentParser(description="Classify images in a folder")
    parser.add_argument("folder", type=Path, help="Folder containing JPEG or PNG images")
    args = parser.parse_args()
    if not args.folder.is_dir():
        parser.error(f"Not a directory: {args.folder}")

    session = ort.InferenceSession(str(ROOT_DIR / "model.onnx"), providers=["CPUExecutionProvider"])
    for image_path in sorted(args.folder.iterdir()):
        if not image_path.is_file() or image_path.suffix.lower() not in IMAGE_SUFFIXES:
            continue
        try:
            with Image.open(image_path) as image:
                logits = session.run(["logits"], {"image": preprocess(image)})[0][0]
        except (UnidentifiedImageError, OSError) as error:
            print(json.dumps({"filename": image_path.name, "error": str(error)}))
            continue

        probabilities = softmax(logits)
        probability_map = {name: float(probability) for name, probability in zip(CLASSES, probabilities)}
        print(json.dumps({"filename": image_path.name, "predicted_class": CLASSES[int(probabilities.argmax())], "probabilities": probability_map}))


if __name__ == "__main__":
    main()
