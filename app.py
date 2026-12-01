"""HTTP interface for the exported skin-lesion ONNX model."""

from __future__ import annotations

from contextlib import asynccontextmanager
import io
import json
import os
from pathlib import Path

import numpy as np
import onnxruntime as ort
from fastapi import FastAPI, File, Header, HTTPException, UploadFile
from pydantic import BaseModel
from PIL import Image, UnidentifiedImageError

ROOT_DIR = Path(__file__).resolve().parent
MAX_UPLOAD_BYTES = 5 * 1024 * 1024
ALLOWED_CONTENT_TYPES = {"image/jpeg", "image/png"}
ALLOWED_IMAGE_FORMATS = {"JPEG", "PNG"}

with (ROOT_DIR / "preprocessing_config.json").open(encoding="utf-8") as config_file:
    CONFIG = json.load(config_file)

CLASSES: list[str] = CONFIG["classes"]
MEAN = np.asarray(CONFIG["normalize_mean"], dtype=np.float32).reshape(3, 1, 1)
STD = np.asarray(CONFIG["normalize_std"], dtype=np.float32).reshape(3, 1, 1)


class PredictionResponse(BaseModel):
    probabilities: dict[str, float]


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load one CPU inference session for the service lifetime."""
    app.state.session = ort.InferenceSession(
        str(ROOT_DIR / "model.onnx"), providers=["CPUExecutionProvider"]
    )
    yield


app = FastAPI(lifespan=lifespan)


def preprocess(image: Image.Image) -> np.ndarray:
    """Convert a PIL image into the NCHW tensor expected by the model."""
    size = CONFIG["img_size"]
    # Training used torchvision Resize's PIL bilinear interpolation; changing it breaks parity.
    rgb_image = image.convert("RGB").resize((size, size), Image.BILINEAR)
    pixels = np.asarray(rgb_image, dtype=np.float32) / 255.0
    channels_first = pixels.transpose(2, 0, 1)
    return ((channels_first - MEAN) / STD)[None, ...].astype(np.float32)


def softmax(logits: np.ndarray) -> np.ndarray:
    shifted_logits = logits - np.max(logits)
    exponentials = np.exp(shifted_logits)
    return exponentials / np.sum(exponentials)


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/predict", response_model=PredictionResponse)
async def predict(
    file: UploadFile = File(...), authorization: str | None = Header(default=None)
) -> PredictionResponse:
    api_key = os.environ.get("MODEL_API_KEY")
    if api_key and authorization != f"Bearer {api_key}":
        raise HTTPException(status_code=401, detail="Missing or invalid bearer token")
    if file.content_type not in ALLOWED_CONTENT_TYPES:
        raise HTTPException(status_code=415, detail="Only JPEG and PNG images are supported")

    contents = await file.read(MAX_UPLOAD_BYTES + 1)
    if len(contents) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="Uploaded image must not exceed 5 MB")
    try:
        image = Image.open(io.BytesIO(contents))
        if image.format not in ALLOWED_IMAGE_FORMATS:
            raise HTTPException(status_code=415, detail="Only JPEG and PNG images are supported")
        image.load()
    except UnidentifiedImageError as error:
        raise HTTPException(status_code=422, detail="Uploaded file is not a valid image") from error
    except OSError as error:
        raise HTTPException(status_code=422, detail="Unable to read uploaded image") from error

    logits = app.state.session.run(["logits"], {"image": preprocess(image)})[0][0]
    probabilities = softmax(logits)
    return PredictionResponse(
        probabilities={name: float(probability) for name, probability in zip(CLASSES, probabilities)}
    )
