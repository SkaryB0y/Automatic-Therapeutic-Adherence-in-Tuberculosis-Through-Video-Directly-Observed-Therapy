import numpy as np
from fastapi import FastAPI
from pydantic import BaseModel
from typing import List, Optional

from app.mobileface_model import MobileFaceNetModel


# ------------------------------------------------------------
# App
# ------------------------------------------------------------
app = FastAPI(title="MobileFaceNet Embedding Service")

# Initialize model once at startup (GPU-only inside model)
model = MobileFaceNetModel()


# ------------------------------------------------------------
# Static Model Complexity (Authoritative Values)
# ------------------------------------------------------------
PARAMS = 990_000
MODEL_SIZE_MB = round(PARAMS * 4 / (1024 ** 2), 2)  # FP32
FLOPS_GFLOPS = 0.22


# ------------------------------------------------------------
# Schemas
# ------------------------------------------------------------
class FaceRequest(BaseModel):
    face: List[List[List[float]]]  # CHW format [3][112][112]


class EmbeddingResponse(BaseModel):
    status: str
    embedding: Optional[List[float]]


# ------------------------------------------------------------
# Embedding Endpoint
# ------------------------------------------------------------
@app.post("/extract_embedding", response_model=EmbeddingResponse)
def extract_embedding(req: FaceRequest):

    try:
        face_np = np.asarray(req.face, dtype=np.float32)

        if face_np.shape != (3, 112, 112):
            return {"status": "embedding_fail", "embedding": None}

        face_np = np.ascontiguousarray(face_np)

        # Convert CHW → HWC (InsightFace expects HWC)
        face_np = np.transpose(face_np, (1, 2, 0))

        emb, status = model.extract_embedding(face_np)

        if status != "ok" or emb is None:
            return {"status": status, "embedding": None}

        emb = np.asarray(emb, dtype=np.float32).reshape(-1)

        return {
            "status": "ok",
            "embedding": emb.tolist(),
        }

    except Exception:
        return {"status": "service_error", "embedding": None}


# ------------------------------------------------------------
# Metadata Endpoint
# ------------------------------------------------------------
@app.get("/metadata")
def metadata():
    return {
        "model_name": "MobileFaceNet (InsightFace buffalo_s)",
        "embedding_dim": 512,
        "params": PARAMS,
        "model_size_mb": MODEL_SIZE_MB,
        "flops_gflops": FLOPS_GFLOPS,
        "input_size": (3, 112, 112),
        "execution": "gpu_only",
    }
