import requests
import numpy as np
import torch


class ArcFaceRecognizer:
    """
    Service-based ArcFace recognizer (InsightFace).

    Expected input:
        torch.Tensor [3, 112, 112] float32 in [0, 1]

    Returns:
        embedding (torch.Tensor | None)
        status (str):
            - "ok"
            - "embedding_fail"
            - "service_error"
    """

    def __init__(
        self,
        service_url: str = "http://localhost:8004",
        timeout: float = 10.0,
    ):
        self.service_url = service_url.rstrip("/")
        self.timeout = timeout

    # ------------------------------------------------------------
    # Metadata
    # ------------------------------------------------------------
    def get_metadata(self):
        try:
            r = requests.get(
                f"{self.service_url}/metadata",
                timeout=self.timeout,
            )
            if r.status_code == 200:
                return r.json()
        except requests.RequestException:
            pass

        return None

    # ------------------------------------------------------------
    # Embedding Extraction
    # ------------------------------------------------------------
    def extract_embedding(self, face_tensor: torch.Tensor):
        """
        Args:
            face_tensor: torch.Tensor [3,112,112] float32 in [0,1]

        Returns:
            embedding (torch.Tensor | None)
            status (str)
        """

        # ------------------------------------------------------------
        # Strict validation
        # ------------------------------------------------------------
        if not isinstance(face_tensor, torch.Tensor):
            return None, "embedding_fail"

        if face_tensor.dtype != torch.float32:
            return None, "embedding_fail"

        if face_tensor.shape != (3, 112, 112):
            return None, "embedding_fail"

        # Ensure value range sanity
        if face_tensor.min() < 0.0 or face_tensor.max() > 1.0:
            return None, "embedding_fail"

        try:
            face_np = (
                face_tensor
                .detach()
                .cpu()
                .numpy()
                .astype(np.float32)
            )

            r = requests.post(
                f"{self.service_url}/extract_embedding",
                json={"face": face_np.tolist()},
                timeout=self.timeout,
            )

        except requests.RequestException:
            return None, "service_error"

        if r.status_code != 200:
            return None, "service_error"

        try:
            data = r.json()
        except ValueError:
            return None, "service_error"

        if data.get("status") != "ok":
            return None, data.get("status", "embedding_fail")

        embedding = torch.tensor(
            data.get("embedding", []),
            dtype=torch.float32,
        )

        # Defensive check
        if embedding.ndim != 1 or embedding.numel() != 512:
            return None, "embedding_fail"

        # ------------------------------------------------------------
        # L2 Normalization (ArcFace uses cosine space)
        # ------------------------------------------------------------
        norm = torch.norm(embedding)
        if norm > 0:
            embedding = embedding / norm

        return embedding, "ok"
