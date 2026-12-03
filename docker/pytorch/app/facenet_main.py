import torch
import numpy as np
from fastapi import FastAPI
from pydantic import BaseModel
from typing import List, Optional

from common.utils.complexity import compute_model_complexity
from app.facenet_model import FaceNetModel

# ------------------------------------------------------------
# App & model
# ------------------------------------------------------------
app = FastAPI(title="FaceNet Embedding Service")

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"[FaceNet] Using device: {device}")

model = FaceNetModel(device)

if hasattr(model, "model"):
    model.model.eval()
    print("[FaceNet] Inner model set to eval()")

# ------------------------------------------------------------
# Compute complexity once at startup
# ------------------------------------------------------------
PARAMS, MODEL_SIZE_MB, FLOPS_GFLOPS = compute_model_complexity(
    model=model.model,
    input_shape=(3, 112, 112),
    device=device,
)

# ------------------------------------------------------------
# Schemas
# ------------------------------------------------------------
class FaceRequest(BaseModel):
    face: List[List[List[float]]]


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

        face_tensor = torch.from_numpy(face_np).float()
        face_tensor = (
            face_tensor.unsqueeze(0)
            .contiguous()
            .to(device)
        )

        face_tensor = face_tensor * 2.0 - 1.0

        with torch.no_grad():
            emb = model.extract_embedding(face_tensor)

        if emb is None or not isinstance(emb, torch.Tensor):
            return {"status": "embedding_fail", "embedding": None}

        if emb.ndim == 2 and emb.shape[0] == 1:
            emb = emb.squeeze(0)

        if emb.ndim != 1:
            return {"status": "embedding_fail", "embedding": None}

        return {
            "status": "ok",
            "embedding": emb.detach().cpu().numpy().astype(np.float32).tolist(),
        }

    except Exception:
        return {"status": "service_error", "embedding": None}


# ------------------------------------------------------------
# Metadata Endpoint
# ------------------------------------------------------------
@app.get("/metadata")
def metadata():
    return {
        "model_name": "FaceNet (InceptionResnetV1)",
        "params": PARAMS,
        "model_size_mb": MODEL_SIZE_MB,
        "flops_gflops": FLOPS_GFLOPS,
    }
