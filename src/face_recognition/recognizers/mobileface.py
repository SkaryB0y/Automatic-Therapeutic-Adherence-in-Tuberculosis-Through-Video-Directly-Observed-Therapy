import requests
import numpy as np
import torch


class MobileFaceRecognizer:
    """
    Service-based MobileFaceNet recognizer (InsightFace).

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
        service_url: str = "http://localhost:8005",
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
        # Strict input validation
        # ------------------------------------------------------------
        if not isinstance(face_tensor, torch.Tensor):
            return None, "embedding_fail"

        if face_tensor.ndim != 3 or face_tensor.shape != (3, 112, 112):
            return None, "embedding_fail"

        if face_tensor.dtype != torch.float32:
            face_tensor = face_tensor.float()

        # Allow small floating tolerance
        if face_tensor.min().item() < -1e-6 or face_tensor.max().item() > 1.0 + 1e-6:
            return None, "embedding_fail"

        try:
            face_np = (
                face_tensor
                .detach()
                .cpu()
                .contiguous()
                .numpy()
                .astype(np.float32)
            )

            response = requests.post(
                f"{self.service_url}/extract_embedding",
                json={"face": face_np.tolist()},
                timeout=self.timeout,
            )

        except requests.RequestException:
            return None, "service_error"

        if response.status_code != 200:
            return None, "service_error"

        try:
            data = response.json()
        except ValueError:
            return None, "service_error"

        if data.get("status") != "ok":
            return None, data.get("status", "embedding_fail")

        embedding_list = data.get("embedding")
        if embedding_list is None:
            return None, "embedding_fail"

        embedding = torch.tensor(
            embedding_list,
            dtype=torch.float32,
        )

        # ------------------------------------------------------------
        # Defensive embedding validation
        # ------------------------------------------------------------
        if embedding.ndim != 1:
            return None, "embedding_fail"

        if embedding.numel() < 128:  # sanity lower bound
            return None, "embedding_fail"

        # ------------------------------------------------------------
        # L2 normalization (defensive)
        # ------------------------------------------------------------
        norm = torch.norm(embedding) + 1e-8
        embedding = embedding / norm

        return embedding.contiguous(), "ok"
