import requests
import torch
import numpy as np
from PIL import Image
from typing import Tuple, Optional


class YOLOFaceDetector:
    """
    Service-based YOLOv8 Face detector.

    Expected input:
        PIL.Image (RGB)

    Returns:
        face_tensor (torch.Tensor | None) → [3,112,112] float32 [0,1]
        status (str):
            - "ok"
            - "detector_fail"
            - "alignment_fail"
            - "service_error"
    """

    def __init__(
        self,
        service_url: str = "http://localhost:8006",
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
    # Detection + Alignment
    # ------------------------------------------------------------
    def detect_and_align(
        self,
        image: Image.Image
    ) -> Tuple[Optional[torch.Tensor], str]:

        if not isinstance(image, Image.Image):
            return None, "detector_fail"

        try:
            # Convert image to bytes
            import io
            buffer = io.BytesIO()
            image.save(buffer, format="JPEG")
            buffer.seek(0)

            files = {
                "image": ("image.jpg", buffer, "image/jpeg")
            }

            r = requests.post(
                f"{self.service_url}/detect_and_align",
                files=files,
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

        status = data.get("status")

        if status != "ok":
            return None, status

        aligned = data.get("aligned_face")

        if aligned is None:
            return None, "alignment_fail"

        # Convert to tensor
        face_np = np.asarray(aligned, dtype=np.float32)

        if face_np.shape != (112, 112, 3):
            return None, "alignment_fail"

        # HWC → CHW
        face_np = np.transpose(face_np, (2, 0, 1))

        face_tensor = torch.tensor(face_np, dtype=torch.float32)

        return face_tensor, "ok"
