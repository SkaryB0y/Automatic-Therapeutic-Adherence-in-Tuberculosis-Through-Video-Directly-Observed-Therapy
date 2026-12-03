import io
import torch
from PIL import Image
from fastapi import FastAPI, UploadFile, File
from fastapi.responses import JSONResponse

from common.utils.complexity import compute_model_complexity
from app.mtcnn_model import MTCNNServiceModel

# ------------------------------------------------------------
# App init
# ------------------------------------------------------------
app = FastAPI(title="MTCNN Detection Service")

model = MTCNNServiceModel()

# ------------------------------------------------------------
# Compute complexity (PNet, RNet, ONet)
# ------------------------------------------------------------
def compute_mtcnn_complexity():

    total_params = 0
    total_flops = 0.0

    networks = [
        model.mtcnn.pnet,
        model.mtcnn.rnet,
        model.mtcnn.onet,
    ]

    for net in networks:

        params, size_mb, flops = compute_model_complexity(
            model=net,
            input_shape=(3, 112, 112),
            device=model.device,
        )

        if params is not None:
            total_params += params

        if flops is not None:
            total_flops += flops

    model_size_mb = total_params * 4 / (1024 ** 2)

    return total_params, model_size_mb, total_flops


MODEL_PARAMS, MODEL_SIZE_MB, MODEL_FLOPS_GFLOPS = compute_mtcnn_complexity()

# ------------------------------------------------------------
# Utilities
# ------------------------------------------------------------
def load_image(file: UploadFile) -> Image.Image:
    image_bytes = file.file.read()
    return Image.open(io.BytesIO(image_bytes)).convert("RGB")


# ------------------------------------------------------------
# Detection Endpoint
# ------------------------------------------------------------
@app.post("/detect_and_align")
async def detect_and_align(image: UploadFile = File(...)):

    try:
        img = load_image(image)
        face, status = model.detect_and_align(img)

        if status != "ok" or face is None:
            return {"status": status, "aligned_face": None}

        return {
            "status": "ok",
            "aligned_face": face.cpu().numpy().tolist(),
        }

    except Exception as e:
        return JSONResponse(
            status_code=500,
            content={"status": "service_error", "error": str(e)},
        )


# ------------------------------------------------------------
# Metadata Endpoint
# ------------------------------------------------------------
@app.get("/metadata")
def metadata():
    return {
        "model_name": "MTCNN",
        "params": MODEL_PARAMS,
        "model_size_mb": MODEL_SIZE_MB,
        "flops_gflops": MODEL_FLOPS_GFLOPS,
    }
