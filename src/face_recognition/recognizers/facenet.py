import requests
import numpy as np
import torch


class FaceNetRecognizer:

    def __init__(self, service_url="http://localhost:8003", timeout=10.0):
        self.service_url = service_url.rstrip("/")
        self.timeout = timeout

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

    def extract_embedding(self, face_tensor: torch.Tensor):

        if not isinstance(face_tensor, torch.Tensor):
            return None, "embedding_fail"

        if face_tensor.shape != (3, 112, 112):
            return None, "embedding_fail"

        try:
            face_np = face_tensor.detach().cpu().numpy().astype(np.float32)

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

        embedding = torch.tensor(data["embedding"], dtype=torch.float32)

        return embedding, "ok"
