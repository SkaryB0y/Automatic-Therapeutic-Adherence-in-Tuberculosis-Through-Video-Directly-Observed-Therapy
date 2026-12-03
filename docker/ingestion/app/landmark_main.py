"""
docker/ingestion/app/landmark_main.py

MediaPipe Holistic landmark extraction service — port 8020.

Endpoints:
  POST /extract               video file → (T, 23, 3) landmark array (normalized)
  POST /extract_with_pixels   video file → normalized + raw pixel coordinates
  GET  /health                liveness check
"""

import time

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import JSONResponse

from app.landmark_extractor import CONF_THRESHOLD, LandmarkExtractor

app = FastAPI(title="Ingestion Landmark Extraction Service", version="1.0")

extractor = LandmarkExtractor()


@app.get("/health")
def health():
    return {
        "status":    "ok",
        "service":   "ingestion-landmarks",
        "port":      8020,
        "endpoints": ["/extract", "/extract_with_pixels"],
    }


@app.post("/extract")
async def extract(video: UploadFile = File(...)):
    """
    Extract 23 upper-body landmarks per frame from a video file.

    The video is processed with MediaPipe Holistic. Coordinates are
    normalised relative to the shoulder midpoint and shoulder width.
    Landmarks with confidence < 0.3 are zeroed out.

    Returns:
        {
            "status":            "ok",
            "num_frames":        int,
            "landmarks":         list[list[list[float]]],  # (T, 23, 3)
            "valid_frame_ratio": float,
            "inference_ms":      float
        }
    """
    raw = await video.read()
    if not raw:
        raise HTTPException(status_code=400, detail="Empty video file")

    try:
        t0 = time.time()
        landmarks, valid_ratio = extractor.extract(raw, filename=video.filename or "")
        ms = (time.time() - t0) * 1000
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc))
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Extraction failed: {exc}")

    return JSONResponse({
        "status":            "ok",
        "num_frames":        landmarks.shape[0],
        "landmarks":         landmarks.tolist(),
        "valid_frame_ratio": round(float(valid_ratio), 4),
        "inference_ms":      round(ms, 1),
    })


@app.post("/extract_with_pixels")
async def extract_with_pixels(
    video: UploadFile = File(...),
    conf_threshold: float = CONF_THRESHOLD,
):
    """
    Extract 23 upper-body landmarks per frame, returning both normalized
    coordinates (same format as /extract) and raw pixel coordinates.

    Pixel coordinates are in the original video's pixel space (0..frame_width,
    0..frame_height).  The caller is responsible for scaling them if the frame
    is resized before drawing.

    conf_threshold overrides the default per-landmark visibility gate
    (0.3) for this request only — callers with a downstream use that
    tolerates a less-confident position estimate (e.g. a padded ROI) can
    pass a lower value to trade precision for yield.

    Returns:
        {
            "status":               "ok",
            "num_frames":           int,
            "landmarks_normalized": list[list[list[float]]],  # (T, 23, 3)
            "landmarks_pixels":     list[list[list[float]]],  # (T, 23, 2)
            "frame_width":          int,
            "frame_height":         int,
            "valid_frame_ratio":    float,
            "inference_ms":         float
        }
    """
    raw = await video.read()
    if not raw:
        raise HTTPException(status_code=400, detail="Empty video file")

    try:
        t0 = time.time()
        norm_lm, pixel_lm, valid_ratio, fw, fh = extractor.extract_with_pixels(
            raw, filename=video.filename or "", conf_threshold=conf_threshold
        )
        ms = (time.time() - t0) * 1000
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc))
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Extraction failed: {exc}")

    return JSONResponse({
        "status":               "ok",
        "num_frames":           norm_lm.shape[0],
        "landmarks_normalized": norm_lm.tolist(),
        "landmarks_pixels":     pixel_lm.tolist(),
        "frame_width":          fw,
        "frame_height":         fh,
        "valid_frame_ratio":    round(float(valid_ratio), 4),
        "inference_ms":         round(ms, 1),
    })
