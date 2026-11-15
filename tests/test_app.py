import io
import json
import subprocess
import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from PIL import Image

import app as service


def image_bytes(image_format: str = "PNG") -> bytes:
    buffer = io.BytesIO()
    Image.new("RGB", (8, 8), color="red").save(buffer, format=image_format)
    return buffer.getvalue()


@pytest.fixture
def client(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.delenv("MODEL_API_KEY", raising=False)
    with TestClient(service.app) as test_client:
        yield test_client


def test_health(client: TestClient) -> None:
    assert client.get("/health").json() == {"status": "ok"}


def test_predict_requires_valid_bearer_token(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MODEL_API_KEY", "test-key")
    with TestClient(service.app) as client:
        response = client.post("/predict", files={"file": ("lesion.png", image_bytes(), "image/png")})
    assert response.status_code == 401


def test_predict_rejects_non_image_upload(client: TestClient) -> None:
    response = client.post("/predict", files={"file": ("notes.txt", b"not an image", "text/plain")})
    assert response.status_code == 415


def test_predict_rejects_oversized_upload(client: TestClient) -> None:
    response = client.post("/predict", files={"file": ("large.png", b"x" * (service.MAX_UPLOAD_BYTES + 1), "image/png")})
    assert response.status_code == 413


def test_predict_returns_all_configured_probabilities(client: TestClient) -> None:
    response = client.post("/predict", files={"file": ("lesion.png", image_bytes(), "image/png")})
    assert response.status_code == 200
    probabilities = response.json()["probabilities"]
    assert list(probabilities) == service.CLASSES
    assert sum(probabilities.values()) == pytest.approx(1.0)


def test_predict_folder_prints_one_prediction_per_image(tmp_path: Path) -> None:
    image_path = tmp_path / "lesion.png"
    image_path.write_bytes(image_bytes())
    result = subprocess.run(
        [sys.executable, "predict_folder.py", str(tmp_path)],
        check=True,
        capture_output=True,
        text=True,
    )
    prediction = json.loads(result.stdout)
    assert prediction["filename"] == "lesion.png"
    assert prediction["predicted_class"] in service.CLASSES
    assert list(prediction["probabilities"]) == service.CLASSES
