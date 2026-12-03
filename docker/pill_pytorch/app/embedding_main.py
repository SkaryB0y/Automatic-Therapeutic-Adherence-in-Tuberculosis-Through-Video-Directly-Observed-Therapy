"""
docker/pill_pytorch/app/embedding_main.py

Embedding + retrieval FastAPI service — port 8013.

Loads the embedding model specified by the EMBEDDING_MODEL environment
variable (default: mobilenetv4) and the gallery specified by GALLERY_CSV.
Accepts a cropped pill image, returns the top-K gallery matches.

All logic lives in:
  src/medication_classification/inference/embedder.py

Endpoints:
  POST /embed     cropped image → top-K retrieval results
  GET  /health    liveness check
  GET  /metadata  model + gallery info

Environment variables:
  EMBEDDING_MODEL   efficientnetv2 | mobilenetv4 | swin  (default: mobilenetv4)
  GALLERY_CSV       path to gallery CSV (default: test 2-shot gallery)
  TOP_K             number of results to return (default: 5)
"""

import io
import os
import time

import cv2
import numpy as np
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import JSONResponse
from PIL import Image

from medication_classification.inference.embedder import Embedder

# ── Configuration from environment ────────────────────────────────────────
MODEL_NAME  = os.getenv("EMBEDDING_MODEL", "mobilenetv4")
GALLERY_CSV = os.getenv(
    "GALLERY_CSV",
    "/workspace/data/medication_classification/classification/"
    "ePillID_data/retrieval/test/gallery_2shot.csv",
)
TOP_K = int(os.getenv("TOP_K", "5"))

print(f"\n[embedding_main] Model:   {MODEL_NAME}")
print(f"[embedding_main] Gallery: {GALLERY_CSV}")
print(f"[embedding_main] Top-K:   {TOP_K}\n")

# ── Load model + build gallery index at startup ────────────────────────────
embedder = Embedder(
    model_name  = MODEL_NAME,
    gallery_csv = GALLERY_CSV,
)

app = FastAPI(title=f"Pill Embedding Service ({MODEL_NAME})", version="1.0")


@app.get("/health")
def health():
    return {"status": "ok", "model": MODEL_NAME}


@app.get("/metadata")
def metadata():
    return embedder.metadata()


@app.post("/embed")
async def embed(image: UploadFile = File(...), top_k: int = TOP_K):
    """
    Embed a cropped pill image and retrieve top-K gallery matches.

    The image should be a single-pill crop (output of the detection service).

    Returns:
        {
            "status":       "ok",
            "model":        str,
            "inference_ms": float,
            "top_k": [
                {
                    "rank":       int,
                    "score":      float,
                    "class_id":   int,
                    "label":      str,
                    "image_path": str
                },
                ...
            ]
        }
    """
    raw = await image.read()
    if not raw:
        raise HTTPException(status_code=400, detail="Empty image file")

    try:
        pil_img = Image.open(io.BytesIO(raw)).convert("RGB")
        img_rgb = np.asarray(pil_img)
        img_bgr = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR)
    except Exception as e:
        raise HTTPException(status_code=422, detail=f"Could not decode image: {e}")

    t0      = time.time()
    results = embedder.retrieve(img_bgr, top_k=top_k)
    ms      = (time.time() - t0) * 1000

    return JSONResponse({
        "status":       "ok",
        "model":        MODEL_NAME,
        "inference_ms": round(ms, 1),
        "top_k":        results,
    })
