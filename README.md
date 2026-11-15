# Health-Assistence-Service

CPU-only FastAPI service for an ONNX ResNet18 skin-lesion screening model. It is an academic screening aid, not a medical device or diagnosis.

## Setup

```bash
python -m venv .venv
# Windows PowerShell: .venv\Scripts\Activate.ps1
pip install -r requirements.txt
uvicorn app:app --host 0.0.0.0 --port 8001
```

The checked-in `model.onnx` and `preprocessing_config.json` must remain together. The service loads one CPU ONNX session when it starts.

To require authentication, set `MODEL_API_KEY` in the service environment. Do not commit it.

```bash
curl -X POST http://localhost:8001/predict \
  -H "Authorization: Bearer $MODEL_API_KEY" \
  -F "file=@lesion.jpg"
```

## API

`GET /health` returns `{"status": "ok"}`.

`POST /predict` accepts a JPEG or PNG in multipart field `file`, up to 5 MB. If `MODEL_API_KEY` is set, it requires `Authorization: Bearer <MODEL_API_KEY>`. It returns configured class probabilities in this fixed order: `akiec`, `bcc`, `bkl`, `df`, `mel`, `nv`, `vasc`.

```json
{"probabilities":{"akiec":0.01,"bcc":0.02,"bkl":0.03,"df":0.01,"mel":0.04,"nv":0.87,"vasc":0.02}}
```

Images are converted to RGB, resized and normalized using values from `preprocessing_config.json`, then sent as float32 NCHW tensors. No uploaded images are stored.

## Batch predictions

```bash
python predict_folder.py path/to/images
```

It prints one JSON object per JPEG/PNG with the filename, predicted class, and all probabilities.

## Testing

```bash
pytest
```

## Baseline performance

On a held-out test set of 1,503 images, the baseline ResNet18 achieved about 85.7% accuracy. Recall: akiec 73.5%, bcc 85.7%, bkl 74.5%, df 76.5%, mel 71.3%, nv 90.5%, vasc 95.5%. In particular, roughly one in three melanomas were missed, often classified as benign `nv`; do not use outputs for clinical decisions.

## Render

Use build command `pip install -r requirements.txt`, start command `uvicorn app:app --host 0.0.0.0 --port $PORT`, and Python 3.11. Configure `MODEL_API_KEY` in Render's dashboard. The free tier may take 30–60 seconds to wake on its first request.
