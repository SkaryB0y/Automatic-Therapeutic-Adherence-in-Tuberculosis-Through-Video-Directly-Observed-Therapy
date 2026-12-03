import torch
import torch.nn.functional as F
import numpy as np


class FaceVerificationPipeline:
    def __init__(self, detector, recognizer, log_failures: bool = True):
        self.detector = detector
        self.recognizer = recognizer
        self.log_failures = log_failures

    def process_image(self, image):
        """
        Returns:
            emb (torch.Tensor | None)
            failure_reason (str | None)
        """

        # ----------------------------
        # Detection + alignment
        # ----------------------------
        face, status = self.detector.detect_and_align(image)

        if status != "ok" or face is None:
            return None, status or "detector_fail"

        # ----------------------------
        # 🔧 NORMALIZATION FIX (CRITICAL)
        # ----------------------------
        try:
            if isinstance(face, np.ndarray):
                # HWC → CHW
                face = torch.from_numpy(face).permute(2, 0, 1)

            if not isinstance(face, torch.Tensor):
                return None, "embedding_fail"

            face = face.float()

        except Exception:
            return None, "embedding_fail"

        # ----------------------------
        # Embedding extraction
        # ----------------------------
        emb, status = self.recognizer.extract_embedding(face)

        if status != "ok" or emb is None:
            return None, status or "embedding_fail"

        return emb, None

    def compare(self, emb1: torch.Tensor, emb2: torch.Tensor) -> float:
        return F.cosine_similarity(
            emb1.unsqueeze(0),
            emb2.unsqueeze(0),
        ).item()
