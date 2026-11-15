import io, json, os
import numpy as np
import onnxruntime as ort
from fastapi import FastAPI, File, UploadFile, HTTPException, Header
from PIL import Image

cfg = json.load(open("preprocessing_config.json"))
classes = cfg["classes"]
mean = np.array(cfg["normalize_mean"], dtype=np.float32).reshape(3, 1, 1)
std = np.array(cfg["normalize_std"], dtype=np.float32).reshape(3, 1, 1)
sess = ort.InferenceSession("model.onnx", providers=["CPUExecutionProvider"])

app = FastAPI()
API_KEY = os.environ.get("MODEL_API_KEY")

def preprocess(img: Image.Image) -> np.ndarray:
    size = cfg["img_size"]
    img = img.convert("RGB").resize((size, size))
    arr = np.asarray(img, dtype=np.float32).transpose(2, 0, 1) / 255.0
    return ((arr - mean) / std)[None]

@app.get("/health")
def health():
    return {"status": "ok"}

@app.post("/predict")
async def predict(file: UploadFile = File(...), authorization: str = Header(None)):
    if API_KEY and authorization != f"Bearer {API_KEY}":
        raise HTTPException(401, "Unauthorized")
    img = Image.open(io.BytesIO(await file.read()))
    logits = sess.run(None, {"image": preprocess(img)})[0][0]
    e = np.exp(logits - logits.max())
    probs = e / e.sum()
    return {"probabilities": {c: float(p) for c, p in zip(classes, probs)}}