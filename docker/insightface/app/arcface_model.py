import numpy as np
import onnxruntime as ort
from insightface.app import FaceAnalysis


class ArcFaceModel:
    """
    ArcFace recognizer (InsightFace buffalo_l).

    GPU-only execution.
    Uses ONNXRuntime CUDA provider.

    Input contract:
        face_np: (112,112,3)
                 RGB
                 float32 [0,1] OR uint8 [0,255]

    Output:
        embedding: (512,) float32 L2-normalized
    """

    def __init__(self):

        # ------------------------------------------------------------
        # HARD GPU CHECK
        # ------------------------------------------------------------
        providers = ort.get_available_providers()
        if "CUDAExecutionProvider" not in providers:
            raise RuntimeError(
                f"CUDAExecutionProvider not available. Found: {providers}"
            )

        # ------------------------------------------------------------
        # Load InsightFace model zoo
        # ------------------------------------------------------------
        self.app = FaceAnalysis(
            name="buffalo_l",
            providers=["CUDAExecutionProvider"],
        )

        self.app.prepare(ctx_id=0)

        # Recognition model (ArcFace ONNX)
        self.rec_model = self.app.models["recognition"]

        # ------------------------------------------------------------
        # Infer embedding dimension safely
        # ------------------------------------------------------------
        dummy = np.zeros((112, 112, 3), dtype=np.uint8)
        dummy_feat = self.rec_model.get_feat(dummy)

        if dummy_feat is None or dummy_feat.ndim != 2:
            raise RuntimeError("Failed to infer ArcFace embedding dimension")

        self.embedding_dim = int(dummy_feat.shape[1])

    # ------------------------------------------------------------
    # Internal preprocessing
    # ------------------------------------------------------------
    def _prepare_input(self, face_np: np.ndarray):

        if face_np is None:
            return None

        if face_np.shape != (112, 112, 3):
            return None

        # If float [0,1] → convert to uint8 [0,255]
        if face_np.dtype == np.float32 or face_np.dtype == np.float64:
            if face_np.max() <= 1.5:
                face_np = (face_np * 255.0).clip(0, 255)
            face_np = face_np.astype(np.uint8)

        elif face_np.dtype != np.uint8:
            face_np = face_np.astype(np.uint8)

        # Convert RGB → BGR (InsightFace requirement)
        face_bgr = face_np[:, :, ::-1]

        return face_bgr

    # ------------------------------------------------------------
    # Embedding Extraction
    # ------------------------------------------------------------
    def extract_embedding(self, face_np: np.ndarray):
        """
        Returns:
            embedding (np.ndarray | None)
            status (str)
        """

        face_bgr = self._prepare_input(face_np)
        if face_bgr is None:
            return None, "embedding_fail"

        try:
            emb = self.rec_model.get_feat(face_bgr)
        except Exception:
            return None, "embedding_fail"

        if emb is None or emb.ndim != 2:
            return None, "embedding_fail"

        if emb.shape[1] != self.embedding_dim:
            return None, "embedding_fail"

        emb = emb.astype(np.float32)

        # Defensive L2 normalization (InsightFace already does this,
        # but we enforce consistency across pipelines)
        norm = np.linalg.norm(emb, axis=1, keepdims=True) + 1e-8
        emb = emb / norm

        return emb.squeeze(0), "ok"

    # ------------------------------------------------------------
    # Metadata
    # ------------------------------------------------------------
    def get_metadata(self):

        param_count = None
        model_size_mb = None

        try:
            # ONNX parameter count from initializers
            session = self.rec_model.session
            graph = session.get_modelmeta()  # safe call to ensure session exists

            # Proper parameter counting via ONNX model
            onnx_model = session._model  # available in ORT 1.16+
            param_count = sum(
                np.prod(init.dims)
                for init in onnx_model.graph.initializer
            )

        except Exception:
            param_count = None

        return {
            "model_name": "ArcFace (InsightFace buffalo_l)",
            "embedding_dim": self.embedding_dim,
            "params": param_count,
            "model_size_mb": model_size_mb,
            "flops_gflops": None,
            "execution": "gpu_only",
        }
