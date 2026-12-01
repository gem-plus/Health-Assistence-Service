# AGENTS.md (lesion-model-service repo)

Instructions for AI coding agents (Codex) working in this repository.
Read this fully before making changes. If something here conflicts with a
direct instruction from the user in a session, the user's instruction wins,
but flag the conflict rather than silently overriding a safety/data boundary.

## What this repo is

A small, CPU-only HTTP service that classifies skin-lesion images using a
fine-tuned ResNet18 exported to ONNX. It is one half of a final-year
multimodal health-screening project; the other half (React frontend +
FastAPI orchestrator) lives in a separate app repo that calls this service.
This is an academic screening aid, not a certified medical device.

This repo owns: the model file, preprocessing, the serving code, training
notebooks (reference only), evaluation, and model history.

## Architecture

```
app repo (orchestrator) --HTTP--> this service (Render web service)
                                       |
                                  onnxruntime (CPU) + model.onnx
```

- FastAPI app (`app.py`) loads ONE `onnxruntime` InferenceSession at startup.
- **No PyTorch here.** Free-tier memory is small. Dependencies are limited to
  fastapi, uvicorn, python-multipart, onnxruntime, numpy, pillow (plus pytest
  and httpx for tests).
- Training happens in Colab/Kaggle, never locally. The trained model is
  exported to ONNX and committed here.
- Hugging Face Spaces is NOT used.

## Model contract (must stay in sync with training)

- Input: RGB image resized to `img_size` x `img_size` (224), scaled to
  [0,1], normalized with `normalize_mean`/`normalize_std`, layout NCHW,
  float32. All values come from `preprocessing_config.json`. Never hardcode
  these numbers; always read the config. ONNX input name `image`, output
  `logits`.
- Classes, in this exact order: `akiec, bcc, bkl, df, mel, nv, vasc`
  (from `classes` in the config). Never reorder or rename.
- Endpoints:
  - `GET /health` -> `{"status": "ok"}`
  - `POST /predict` (multipart field `file`; header
    `Authorization: Bearer <MODEL_API_KEY>` required when the env var is set)
    -> `{"probabilities": {"<class>": <float>, ...}}` (softmax, sums to ~1)
- Upload validation: JPEG/PNG only, 5 MB cap, clear 4xx errors.
- The API contract is consumed by the app repo. Do not change response
  shape, field names, or class order without telling the user: the app repo
  must be changed at the same time.

## Known baseline performance (do not overstate)

Held-out test set (1,503 images), baseline ResNet18: overall accuracy about
85.7%; recall by class: akiec 73.5%, bcc 85.7%, bkl 74.5%, df 76.5%,
**mel 71.3%**, nv 90.5%, vasc 95.5%. About 1 in 3 melanomas are missed, many
predicted as benign `nv`. Docs and README must match real measured numbers.

## Directory layout (keep to this)

```
app.py                        FastAPI service
model.onnx                    exported model (keep under 100 MB)
preprocessing_config.json     preprocessing + class order (source of truth)
requirements.txt              hand-curated, no torch
predict_folder.py             prints predictions for a folder of images
tests/                        pytest
training/                     Colab notebooks/scripts (reference, not run here)
eval/                         evaluation scripts + saved metrics (JSON)
CHANGELOG.md                  model/preprocessing/eval history
README.md
```

## Setup / common commands

```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
uvicorn app:app --reload --port 8001
pytest
python predict_folder.py path/to/images
```

Never generate requirements with a bare `pip freeze` from a shared
environment (it pulls in Jupyter and everything else). Keep the file short
and hand-curated.

## Deployment

Render web service from this repo. Build: `pip install -r requirements.txt`.
Start: `uvicorn app:app --host 0.0.0.0 --port $PORT`. Set `MODEL_API_KEY` in
Render's dashboard. Free tier sleeps when idle, so the first request can take
30-60 seconds. Pin `PYTHON_VERSION` in Render to a version onnxruntime
supports (3.11).

## Boundaries and constraints

### Hard constraints: do not do these without explicit user confirmation

- **Never commit secrets** (`MODEL_API_KEY`, tokens). Use `.env.example`
  placeholders only.
- **Never add torch, torchvision, transformers, or other heavy ML
  libraries** to requirements.
- **Never train or fine-tune models locally.** Training is in Colab/Kaggle.
- **Never change preprocessing or class order** without flagging that the
  model must be re-validated against the training pipeline. Preprocessing
  drift between training and serving silently breaks accuracy.
- **Never replace or modify `model.onnx` or `preprocessing_config.json`**
  yourself. The user exports these from Colab.
- **Never fabricate metrics.** If no eval has been run, say so.
- **Never use real patient data** or log/persist uploaded images.
- **Never commit large binaries** other than `model.onnx` (under 100 MB).
  Ignore `*.pt`, `*.pth`, datasets, and notebook checkpoints.
- **Never deploy to a production-facing URL without confirmation.**

### Soft constraints

- Load the ONNX session once at startup, not per request.
- Small, reviewable diffs. Add tests alongside changes.
- Do not add a dependency if an existing one covers the need.

## Coding conventions

- Python 3.11, type hints, `black`, `ruff`. Pydantic models for schemas.
- Commit messages: short imperative summary; body explains *why*.

## Testing and evaluation expectations

- Tests cover: `/health`, auth failure, bad file type, oversized file, and a
  valid image returning probabilities for all 7 classes summing to about 1.
- Any change to `model.onnx` requires running `/eval` and reporting:
  per-class precision/recall/F1, recall on `mel` and `bcc`, macro ROC-AUC,
  and inference latency (mean + p95). Overall accuracy alone is not
  sufficient evidence a model change is safe.
- Any change to preprocessing code requires running `predict_folder.py` on
  sample images so outputs can be compared against the training notebook.

## Changelog

Every change to model weights, architecture, preprocessing, or evaluation
results must add an entry to `CHANGELOG.md`: date, what changed, and new eval
numbers (per-class recall, `mel`/`bcc` recall, ROC-AUC, latency). Newest on
top. Routine refactors and bug fixes do not need an entry.

## When uncertain

Prefer the option that keeps the service lightweight, keeps training and
serving preprocessing identical, and is easiest to explain in a viva. If
blocked or a task conflicts with a boundary above, stop and ask.

## Git & Github

- Always give a detailed commit msg after changing / updating any file .
- Never commit your self . Commit is to be done by Human if any uncommited file be changing by agent always stop and warn about potential erasure of uncommited changes.