# Health-Assistence-Service

A small FastAPI service that accepts an image and returns class probabilities
from an ONNX image-classification model. The seven output labels are configured
in [`preprocessing_config.json`](./preprocessing_config.json).

> **Important:** This service returns model predictions, not a medical
> diagnosis. Do not use it to make clinical decisions.

## Requirements

- Python 3
- The packages listed in [`requirements.txt`](./requirements.txt)

The ONNX model (`model.onnx`) and preprocessing configuration must be available
in the working directory when the service starts.

## Run locally

From the repository root:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
# Optional: enable Bearer-token authentication
export SPACE_API_KEY='your-secret'
uvicorn app:app --host 0.0.0.0 --port 8000
```

The API is then available at `http://localhost:8000`. Interactive API
documentation is available at `http://localhost:8000/docs`.

## API

### `GET /health`

Returns a basic service health response:

```json
{"status": "ok"}
```

### `POST /predict`

Submit an image as multipart form data in a field named `file`:

```bash
curl -X POST http://localhost:8000/predict \
  -H "Authorization: Bearer $SPACE_API_KEY" \
  -F "file=@image.jpg"
```

Set `SPACE_API_KEY` in the service environment to require the matching Bearer
token. If the variable is unset or empty, prediction requests are not
authenticated. `/health` is public either way.

A successful response contains probabilities keyed by the configured labels:

```json
{
  "probabilities": {
    "akiec": 0.01,
    "bcc": 0.02,
    "bkl": 0.03,
    "df": 0.01,
    "mel": 0.04,
    "nv": 0.87,
    "vasc": 0.02
  }
}
```

The probabilities are model outputs and are not, by themselves, a measure of
clinical certainty.

## Image preprocessing

The service converts uploaded images to RGB, resizes them to the configured
square image size (224 pixels), scales pixel values to `[0, 1]`, then applies
the configured per-channel mean and standard deviation. It sends the resulting
batch-first, channel-first tensor to the ONNX model using the input name
`image`.

## Audit notes

- Authentication is opt-in: deployments exposed to untrusted networks should
  set `SPACE_API_KEY` and use HTTPS.
- Upload size and image format are not explicitly restricted in the application.
  Apply appropriate request-size limits at the hosting layer.
- Invalid image data is not converted into a consistent client error response
  and may result in a server error.
- The model and configuration are loaded from relative paths at startup, so
  launch the service with the repository root as its working directory.
- Dependency versions are not pinned in `requirements.txt`.
