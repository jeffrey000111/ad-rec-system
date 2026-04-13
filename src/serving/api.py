"""
FastAPI serving endpoint for CTR prediction.

Usage:
    python -m uvicorn src.serving.api:app --host 0.0.0.0 --port 8000
"""
from contextlib import asynccontextmanager
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from typing import List, Dict
import torch
import pickle
import numpy as np
import time
import os

model = None
encoders = None
encoder_dicts = {}
scaler = None
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

NUMERIC_COLS = [f"I{i}" for i in range(1, 14)]
CATEGORICAL_COLS = [f"C{i}" for i in range(1, 27)]


@asynccontextmanager
async def lifespan(app: FastAPI):
    global model, encoders, scaler
    model_path = os.getenv("MODEL_PATH", "checkpoints/deepfm_best.pt")
    artifacts_dir = os.getenv("ARTIFACTS_DIR", "data/processed")
    if not os.path.exists(model_path):
        print(f"Warning: Model not found at {model_path}. Running without model.")
    else:
        with open(f"{artifacts_dir}/encoders.pkl", "rb") as f:
            encoders = pickle.load(f)
        with open(f"{artifacts_dir}/scaler.pkl", "rb") as f:
            scaler = pickle.load(f)
        with open(f"{artifacts_dir}/feature_dims.pkl", "rb") as f:
            feature_dims = pickle.load(f)
        import sys
        sys.path.append(".")
        from src.models.deepfm import DeepFM
        model = DeepFM(feature_dims=feature_dims).to(device)
        model.load_state_dict(torch.load(model_path, map_location=device))
        model.eval()
        # precompute dict lookups for fast inference
        global encoder_dicts
        encoder_dicts = {}
        for col, le in encoders.items():
            encoder_dicts[col] = {v: i for i, v in enumerate(le.classes_)}
        print(f"Model loaded from {model_path} on {device}")
    yield
    model = None


app = FastAPI(title="Ad CTR Prediction API", version="1.0.0", lifespan=lifespan)


class AdFeatures(BaseModel):
    numeric: List[float]
    categorical: Dict[str, str]

class PredictionResponse(BaseModel):
    ctr_score: float
    latency_ms: float

class BatchRequest(BaseModel):
    samples: List[AdFeatures]

class BatchResponse(BaseModel):
    ctr_scores: List[float]
    latency_ms: float
    throughput_qps: float


def preprocess_sample(sample: AdFeatures):
    numeric = np.array(sample.numeric, dtype=np.float32).reshape(1, -1)
    numeric = scaler.transform(numeric)
    numeric_tensor = torch.FloatTensor(numeric).to(device)
    cat_tensors = {}
    for col in CATEGORICAL_COLS:
        val = sample.categorical.get(col, "__MISSING__")
        d = encoder_dicts[col]
        val = val if val in d else "__MISSING__"
        idx = d.get(val, 0)
        cat_tensors[col] = torch.LongTensor([idx]).to(device)
    return numeric_tensor, cat_tensors


def preprocess_batch(samples: List[AdFeatures]):
    numerics = np.stack([s.numeric for s in samples], axis=0).astype(np.float32)
    numerics = scaler.transform(numerics)
    numeric_tensor = torch.FloatTensor(numerics).to(device)
    cat_tensors = {}
    for col in CATEGORICAL_COLS:
        d = encoder_dicts[col]
        vals = []
        for s in samples:
            v = s.categorical.get(col, "__MISSING__")
            v = v if v in d else "__MISSING__"
            vals.append(d.get(v, 0))
        cat_tensors[col] = torch.LongTensor(vals).to(device)
    return numeric_tensor, cat_tensors


@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": model is not None, "device": str(device)}


@app.post("/predict", response_model=PredictionResponse)
def predict(request: AdFeatures):
    if model is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    t0 = time.time()
    numeric, categorical = preprocess_sample(request)
    with torch.no_grad():
        logit = model(numeric, categorical)
        score = torch.sigmoid(logit).item()
    return PredictionResponse(ctr_score=score, latency_ms=(time.time()-t0)*1000)


@app.post("/predict/batch", response_model=BatchResponse)
def predict_batch(request: BatchRequest):
    if model is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    if not request.samples:
        raise HTTPException(status_code=400, detail="Empty batch")
    t0 = time.time()
    numeric, categorical = preprocess_batch(request.samples)
    with torch.no_grad():
        logits = model(numeric, categorical)
        scores_list = torch.sigmoid(logits).squeeze(-1).cpu().tolist()
    elapsed = time.time() - t0
    return BatchResponse(
        ctr_scores=scores_list,
        latency_ms=elapsed*1000,
        throughput_qps=len(scores_list)/elapsed
    )
