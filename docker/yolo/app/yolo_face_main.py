import io
import torch
import numpy as np
from PIL import Image
from fastapi import FastAPI, File, UploadFile
from fastapi.responses import JSONResponse
from typing import Optional

from thop import profile
from app.yolo_face_model import YOLOFaceModel


# ------------------------------------------------------------
# App
# ------------------------------------------------------------
app = FastAPI(title="YOLOv5-Face Detection Service")


# ------------------------------------------------------------
# Model Initialization
# ------------------------------------------------------------
try:
    model = YOLOFaceModel()
except Exception as e:
    raise RuntimeError(f"YOLOFace initialization failed: {e}")


# ------------------------------------------------------------
# Compute Model Complexity (Startup Only)
# ------------------------------------------------------------
PARAMS: Optional[int] = None
MODEL_SIZE_MB: Optional[float] = None
FLOPS_GFLOPS: Optional[float] = None

try:
    if hasattr(model, "model") and isinstance(model.model, torch.nn.Module):

        model.model.eval()

        dummy_input = torch.randn(
            1, 3, 640, 640, device=model.device
        )

        result = profile(
            model.model,
            inputs=(dummy_input,),
            verbose=False,
        )

        if not isinstance(result, tuple) or len(result) < 2:
            raise RuntimeError("Invalid THOP output")

        flops_raw = float(result[0])
        params = int(result[1])

        PARAMS = params
        MODEL_SIZE_MB = float(params * 4 / (1024 ** 2))
        FLOPS_GFLOPS = float(flops_raw / 1e9)

except Exception:
    PARAMS = None
    MODEL_SIZE_MB = None
    FLOPS_GFLOPS = None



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
            }

        img = Image.open(io.BytesIO(img_bytes)).convert("RGB")
        img_np = np.asarray(img, dtype=np.uint8)

    except Exception:
        return JSONResponse(
            status_code=400,
            content={
                "status": "detector_fail",
                "aligned_face": None,
            },
        )

    aligned, status = model.detect_and_align(img_np)

    if status != "ok" or aligned is None:
        return {
            "status": status,
            "aligned_face": None,
        }

    return {
        "status": "ok",
        "aligned_face": aligned.tolist(),
    }


# ------------------------------------------------------------
# Metadata Endpoint
# ------------------------------------------------------------
@app.get("/metadata")
def metadata():
    return {
        "model_name": "YOLOv5m-Face (Landmark Aligned)",
        "confidence_threshold": model.conf_threshold,
        "aligned_output_size": model.output_size,
        #"margin_ratio": model.margin_ratio,
        "params": PARAMS,
        "model_size_mb": MODEL_SIZE_MB,
        "flops_gflops": FLOPS_GFLOPS,
        "input_resolution": [1, 3, 640, 640],
        "execution": "gpu_only",
    }
