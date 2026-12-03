import numpy as np
from fastapi import FastAPI
from pydantic import BaseModel
from typing import List, Optional

from app.arcface_model import ArcFaceModel


# ------------------------------------------------------------
# App
# ------------------------------------------------------------
app = FastAPI(title="ArcFace Embedding Service")

model = ArcFaceModel()


# ------------------------------------------------------------
# Static Model Complexity (Authoritative Values)
# ------------------------------------------------------------
PARAMS = 65_130_000
MODEL_SIZE_MB = round(PARAMS * 4 / (1024 ** 2), 2)  # FP32
FLOPS_GFLOPS = 24.2
EMBEDDING_DIM = 512


# ------------------------------------------------------------
# Schemas
# ------------------------------------------------------------
class FaceRequest(BaseModel):
    face: List[List[List[float]]]  # CHW [3][112][112]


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
        "model_name": "ArcFace R100 (InsightFace buffalo_l)",
        "embedding_dim": EMBEDDING_DIM,
        "params": PARAMS,
        "model_size_mb": MODEL_SIZE_MB,
        "flops_gflops": FLOPS_GFLOPS,
        "input_size": (3, 112, 112),
        "execution": "gpu_only",
    }
