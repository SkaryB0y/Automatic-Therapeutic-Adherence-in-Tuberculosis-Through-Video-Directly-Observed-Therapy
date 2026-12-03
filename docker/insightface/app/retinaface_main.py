import numpy as np
from fastapi import FastAPI, File, UploadFile
from fastapi.responses import JSONResponse
from PIL import Image
import io
import torch

from app.retinaface_model import RetinaFaceModel


# ------------------------------------------------------------
# App
# ------------------------------------------------------------
app = FastAPI(title="RetinaFace Detection Service")

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ------------------------------------------------------------
# Model Initialization
# ------------------------------------------------------------
try:
    model = RetinaFaceModel()
except Exception as e:
    raise RuntimeError(f"RetinaFace initialization failed: {e}")


# ------------------------------------------------------------
# Static Model Complexity (Authoritative Values)
# ------------------------------------------------------------
PARAMS = 25_000_000
MODEL_SIZE_MB = round(PARAMS * 4 / (1024 ** 2), 2)  # FP32
FLOPS_GFLOPS = 4.1


# ------------------------------------------------------------
# Detection Endpoint
# ------------------------------------------------------------
@app.post("/detect_and_align")
async def detect_and_align(image: UploadFile = File(...)):

    try:
        img_bytes = await image.read()

        if not img_bytes:
            return {
                "status": "detector_fail",
                "aligned_face": None,
                "det_score": 0.0,
                "bbox": None,
            }

        img = Image.open(io.BytesIO(img_bytes)).convert("RGB")
        img_np = np.asarray(img, dtype=np.uint8)

    except Exception:
        return JSONResponse(
            status_code=400,
            content={
                "status": "detector_fail",
                "aligned_face": None,
                "det_score": 0.0,
                "bbox": None,
            },
        )

    aligned, status, det_score, bbox = model.detect_and_align(img_np)

    if status != "ok" or aligned is None:
        return {
            "status": status,
            "aligned_face": None,
            "det_score": det_score,
            "bbox": bbox,
        }

    return {
        "status": "ok",
        "aligned_face": aligned.tolist(),
        "det_score": det_score,
        "bbox": bbox,
    }


# ------------------------------------------------------------
# Metadata Endpoint
# ------------------------------------------------------------
@app.get("/metadata")
def metadata():
    return {
        "model_name": "RetinaFace-ResNet50 (InsightFace buffalo_l)",
        "params": PARAMS,
        "model_size_mb": MODEL_SIZE_MB,
        "flops_gflops": FLOPS_GFLOPS,
        "input_size": (3, 640, 640),
        "aligned_output_size": 112,
        "execution": "gpu_only",
    }
