import numpy as np
import onnxruntime as ort
from insightface.app import FaceAnalysis


class MobileFaceNetModel:
    """
    MobileFaceNet recognizer using InsightFace (glint360k_mbf).

    GPU-only execution.
    ONNXRuntime CUDA provider required.
    """

    def __init__(self):

        # ------------------------------------------------------------
        # Hard GPU check (no silent CPU fallback)
        # ------------------------------------------------------------
        providers = ort.get_available_providers()
        if "CUDAExecutionProvider" not in providers:
            raise RuntimeError(
                f"CUDAExecutionProvider not available. Found: {providers}"
            )

        # ------------------------------------------------------------
        # Load ONLY recognition model (avoid unnecessary detection)
        # ------------------------------------------------------------
        self.app = FaceAnalysis(
            name="buffalo_s",
            providers=["CUDAExecutionProvider"],
        )

        # ctx_id=0 → first GPU
        self.app.prepare(ctx_id=0)

        # Recognition ONNX model
        self.rec_model = self.app.models["recognition"]

        if self.rec_model is None:
            raise RuntimeError("Recognition model not loaded")

        # ------------------------------------------------------------
        # Infer embedding dimension safely
        # ------------------------------------------------------------
        dummy = np.zeros((112, 112, 3), dtype=np.uint8)
        feat = self.rec_model.get_feat(dummy)

        if feat is None or len(feat.shape) != 2:
            raise RuntimeError("Failed to infer MobileFaceNet embedding dimension")

        self.embedding_dim = feat.shape[1]

    # ------------------------------------------------------------
    # Embedding Extraction
    # ------------------------------------------------------------
    def extract_embedding(self, face_np: np.ndarray):
        
        if face_np is None or face_np.shape != (112, 112, 3):
            return None, "embedding_fail"

        try:
            # Convert to uint8 [0,255]
            if face_np.dtype != np.uint8:
                if face_np.max() <= 1.0:
                    face_np = face_np * 255.0
                face_np = np.clip(face_np, 0, 255).astype(np.uint8)

            # RGB → BGR
            face_bgr = face_np[:, :, ::-1]

            emb = self.rec_model.get_feat(face_bgr)

        except Exception:
            return None, "embedding_fail"

        if emb is None or emb.ndim != 2:
            return None, "embedding_fail"

        return emb.squeeze(0).astype(np.float32), "ok"


    # ------------------------------------------------------------
    # Metadata
    # ------------------------------------------------------------
    def get_metadata(self):

        param_count = None
        model_size_mb = None

        try:
            graph = self.rec_model.session._sess.model.graph
            param_count = sum(
                np.prod(np.array(init.dims))
                for init in graph.initializer
            )
        except Exception:
            param_count = None

        return {
            "model_name": "MobileFaceNet (InsightFace glint360k_mbf)",
            "embedding_dim": self.embedding_dim,
            "params": param_count,
            "model_size_mb": model_size_mb,
            "flops_gflops": None,
            "execution": "gpu_only",
        }
