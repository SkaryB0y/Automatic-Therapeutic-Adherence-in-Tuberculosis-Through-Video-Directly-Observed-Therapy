import io
import requests
import numpy as np
import torch
from PIL import Image


class MTCNNDetector:

    def __init__(self, service_url="http://localhost:8002", timeout=5.0):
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

    def _image_to_bytes(self, image: Image.Image) -> bytes:
        buf = io.BytesIO()
        image.save(buf, format="JPEG")
        return buf.getvalue()

    def detect_and_align(self, image):

        try:
            img_bytes = self._image_to_bytes(image)

            r = requests.post(
                f"{self.service_url}/detect_and_align",
                files={"image": img_bytes},
                timeout=self.timeout,
            )

        except requests.RequestException:
            return None, "service_error"

        if r.status_code != 200:
            return None, "service_error"

        try:
            payload = r.json()
        except ValueError:
            return None, "service_error"

        status = payload.get("status", "service_error")
        if status != "ok":
            return None, status

        face_np = np.asarray(payload["aligned_face"], dtype=np.float32)
        face = torch.from_numpy(face_np)

        if face.ndim != 3:
            return None, "detector_fail"

        if face.shape[2] == 3:
            face = face.permute(2, 0, 1)

        if face.shape != (3, 112, 112):
            return None, "detector_fail"

        # Normalize to [0,1]
        min_val, max_val = face.min(), face.max()

        if min_val < 0:
            face = (face + 1.0) / 2.0
        elif max_val > 1.0:
            face = face / 255.0

        face = face.clamp(0.0, 1.0).contiguous()

        return face, "ok"
