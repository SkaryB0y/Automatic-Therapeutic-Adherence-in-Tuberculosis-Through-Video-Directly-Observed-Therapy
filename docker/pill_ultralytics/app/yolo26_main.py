"""
docker/pill_ultralytics/app/yolo26_main.py

YOLOv8-M detection FastAPI service — port 8010.

Intentionally thin. All logic lives in:
  src/medication_classification/models/yolo26.py

Endpoints:
  POST /detect    image → bounding boxes
  GET  /health    liveness check
  GET  /metadata  model info
"""

import io
import time

import cv2
import numpy as np
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import JSONResponse
from PIL import Image

from medication_classification.models.yolo26 import YOLOv26Model

app   = FastAPI(title="YOLOv8-M Pill Detection", version="1.0")
model = YOLOv26Model()


@app.get("/health")
def health():
    return {"status": "ok", "model": "yolo26"}


@app.get("/metadata")
def metadata():
    return model.metadata()


@app.post("/detect")
async def detect(image: UploadFile = File(...)):
    """
    Detect pills in an uploaded image.

    Returns:
        {
            "status":       "ok" | "no_detections" | "error",
            "n_detections": int,
            "boxes": [
                {"bbox": [x1,y1,x2,y2], "confidence": float, "class_id": int},
                ...
            ],
            "inference_ms": float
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

    t0    = time.time()
    boxes = model.detect_dict(img_bgr)
    ms    = (time.time() - t0) * 1000

    return JSONResponse({
        "status":       "ok" if boxes else "no_detections",
        "n_detections": len(boxes),
        "boxes":        boxes,
        "inference_ms": round(ms, 1),
    })