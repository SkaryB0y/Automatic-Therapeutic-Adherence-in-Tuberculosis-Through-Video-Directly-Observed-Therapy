"""
docker/ingestion/app/classify_main.py

Ingestion (intake) classification FastAPI service.

Loads the model architecture specified by the INGESTION_MODEL environment
variable and the checkpoint at MODEL_PATH (defaults to that model's binary
"intake" stage checkpoint). Reads landmark sequences produced by the
landmark extraction service (port 8020) and classifies them as
background / intake.

All logic lives in:
  src/ingestion_classification/inference/model_loader.py   (model construction + checkpoint loading)
  src/ingestion_classification/inference/classifier.py     (sliding-window inference)

One generic app shared by three services (ports 8021/8022/8023), one per
model — mirrors docker/pill_pytorch/app/embedding_main.py's
EMBEDDING_MODEL pattern.

Endpoints:
  POST /classify   JSON body with "landmarks" (T x 27 x 3) -> classification
  GET  /health     liveness + model status

Environment variables:
  INGESTION_MODEL       stgcnpp | agcn2s | posec3d  (required)
  MODEL_PATH            path to the .pth checkpoint
                        default: /workspace/weights/{INGESTION_MODEL}_mediapipe_intake_binary.pth
  CONFIDENCE_THRESHOLD  minimum intake_prob to set ingestion_detected=true
                        default: 0.5
"""

from __future__ import annotations

import os
import time
from pathlib import Path
from typing import List

import numpy as np
import torch
from fastapi import FastAPI, HTTPException
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from ingestion_classification.graph import N_NODES, IN_CH
from ingestion_classification.inference.model_loader import load_ingestion_model
from ingestion_classification.inference.classifier import (
    sliding_window_classify, WINDOW_SIZE, STRIDE,
)

CLASSES = ["background", "intake"]

# ── Configuration ─────────────────────────────────────────────────────────────
MODEL_NAME  = os.getenv("INGESTION_MODEL", "")
MODEL_PATH  = Path(os.getenv(
    "MODEL_PATH",
    f"/workspace/weights/{MODEL_NAME}_mediapipe_intake_binary.pth",
))
CONF_THRESH = float(os.getenv("CONFIDENCE_THRESHOLD", "0.5"))

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

print(f"\n[classify_main] Model:      {MODEL_NAME}")
print(f"[classify_main] Model path: {MODEL_PATH}")
print(f"[classify_main] Device:     {DEVICE}\n")

# ── Model loading (best-effort at startup) ────────────────────────────────────
_model = None
_forward_fn = None
_model_loaded = False

if not MODEL_NAME:
    print("[classify_main] WARNING: INGESTION_MODEL not set — starting in mock mode.")
elif not MODEL_PATH.exists():
    print(f"[classify_main] WARNING: no weights at {MODEL_PATH} — starting in mock mode.")
else:
    try:
        _model, _forward_fn = load_ingestion_model(
            MODEL_NAME, MODEL_PATH, num_classes=len(CLASSES), device=DEVICE,
        )
        _model_loaded = True
        print(f"[classify_main] Loaded {MODEL_NAME} weights from {MODEL_PATH} on {DEVICE}")
    except Exception as exc:
        print(f"[classify_main] WARNING: weights found but failed to load: {exc}")
        print("[classify_main] Starting in mock mode.")

app = FastAPI(title=f"Ingestion Classification Service ({MODEL_NAME or 'unset'})", version="1.0")


# ── Request schema ─────────────────────────────────────────────────────────────

class ClassifyRequest(BaseModel):
    landmarks:  List[List[List[float]]] = Field(
        ...,
        description=f"Landmark array of shape (T, {N_NODES}, {IN_CH}) — (norm_x, norm_y, conf) per node."
    )
    video_name: str = Field("", description="Optional filename for logging.")


# ── Endpoints ─────────────────────────────────────────────────────────────────

@app.get("/health")
def health():
    return {
        "status":         "ok",
        "service":        "ingestion-classify",
        "model":          MODEL_NAME,
        "model_loaded":   _model_loaded,
        "model_path":     str(MODEL_PATH),
        "device":         str(DEVICE),
        "classes":        CLASSES,
        "conf_threshold": CONF_THRESH,
    }


@app.post("/classify")
async def classify(req: ClassifyRequest):
    """
    Classify a landmark sequence as background / intake.

    In mock mode (no weights loaded) returns a placeholder response instantly.
    In real mode runs sliding-window inference.

    Returns
    -------
    {
        "status":            "ok",
        "model":             str,
        "model_loaded":      bool,
        "prediction":        str,
        "confidence":        float,
        "ingestion_detected":bool,
        "intake_prob":       float,
        "class_probs":       {class: prob, ...},
        "frame_scores":      [float, ...],   # length T
        "num_frames":        int,
        "num_windows":       int,
        "inference_ms":      float
    }
    """
    landmarks_list = req.landmarks
    T = len(landmarks_list)

    if T == 0:
        raise HTTPException(status_code=400, detail="landmarks list is empty")

    try:
        landmarks_np = np.array(landmarks_list, dtype=np.float32)
    except Exception as exc:
        raise HTTPException(status_code=422, detail=f"Could not parse landmarks: {exc}")

    if landmarks_np.ndim != 3 or landmarks_np.shape[1] != N_NODES \
            or landmarks_np.shape[2] != IN_CH:
        raise HTTPException(
            status_code=422,
            detail=f"landmarks must be (T, {N_NODES}, {IN_CH}), "
                   f"got {list(landmarks_np.shape)}"
        )

    if not _model_loaded:
        return JSONResponse({
            "status":             "ok",
            "model":              MODEL_NAME,
            "model_loaded":       False,
            "prediction":         "background",
            "confidence":         0.0,
            "ingestion_detected": False,
            "intake_prob":        0.0,
            "class_probs":        {c: 0.0 for c in CLASSES},
            "frame_scores":       [0.0] * T,
            "num_frames":         T,
            "num_windows":        0,
            "inference_ms":       0.0,
        })

    try:
        t0 = time.time()
        avg_probs, frame_scores = sliding_window_classify(
            landmarks_np, _model, DEVICE,
            forward_fn=_forward_fn,
            intake_class_indices=[1],
        )
        ms = (time.time() - t0) * 1000
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Inference failed: {exc}")

    pred_idx = int(np.argmax(avg_probs))
    intake   = float(avg_probs[1])
    conf     = float(avg_probs[pred_idx])

    if T <= WINDOW_SIZE:
        n_windows = 1
    else:
        n_windows = len(range(0, T - WINDOW_SIZE + 1, STRIDE))
        if (T - WINDOW_SIZE) % STRIDE != 0:
            n_windows += 1

    return JSONResponse({
        "status":             "ok",
        "model":              MODEL_NAME,
        "model_loaded":       True,
        "prediction":         CLASSES[pred_idx],
        "confidence":         round(conf, 4),
        "ingestion_detected": intake >= CONF_THRESH,
        "intake_prob":        round(intake, 4),
        "class_probs":        {c: round(float(p), 4) for c, p in zip(CLASSES, avg_probs)},
        "frame_scores":       [round(float(s), 4) for s in frame_scores],
        "num_frames":         T,
        "num_windows":        n_windows,
        "inference_ms":       round(ms, 1),
    })
