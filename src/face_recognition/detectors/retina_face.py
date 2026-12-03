import io
import requests
import numpy as np
import torch
from PIL import Image
import os


class RetinaFaceDetector:
    """
    Service-based RetinaFace detector client.

    Calls InsightFace FastAPI service for:
      - detection
      - landmark-based alignment

    Returns:
      aligned_face (torch.Tensor | None)
      status (str):
        - "ok"
        - "detector_fail"
        - "alignment_fail"
        - "service_error"
    """

    import os

    def __init__(
        self,
        service_url: str | None = None,
        timeout: float = 5.0,
    ):
        self.service_url = (
            service_url
            or os.getenv("RETINAFACE_SERVICE_URL", "http://localhost:8001")
        ).rstrip("/")
        self.timeout = timeout

    def _image_to_bytes(self, image: Image.Image) -> bytes:
        buf = io.BytesIO()
        image.save(buf, format="JPEG")
        return buf.getvalue()

    def _call_detect_and_align(self, image):
        """
        Shared implementation backing detect_and_align(), detect_and_align_scored()
        and detect_and_align_boxed() — the HTTP call and response parsing are
        identical across all three; only the fields callers care about differ.

        Returns:
          aligned_face (torch.Tensor | None), status (str), det_score (float),
          bbox (list[float, 4] | None) — original-image pixel space, as
          returned by the service. None when detection itself failed; still
          populated (with the real det_score) when detection succeeded but
          alignment subsequently failed.
        """
        try:
            img_bytes = self._image_to_bytes(image)

            response = requests.post(
                f"{self.service_url}/detect_and_align",
                files={"image": img_bytes},
                timeout=self.timeout,
            )

        except requests.RequestException:
            return None, "service_error", 0.0, None

        if response.status_code != 200:
            return None, "service_error", 0.0, None

        try:
            payload = response.json()
        except ValueError:
            return None, "service_error", 0.0, None

        det_score = float(payload.get("det_score", 0.0))
        bbox = payload.get("bbox")
        status = payload.get("status", "service_error")
        if status != "ok":
            return None, status, det_score, bbox

        face_np = np.asarray(payload["aligned_face"], dtype=np.float32)
        face = torch.from_numpy(face_np)

        # Ensure CHW layout
        if face.ndim != 3:
            return None, "detector_fail", det_score, bbox

        if face.shape[0] == 3:
            pass
        elif face.shape[2] == 3:
            face = face.permute(2, 0, 1)
        else:
            return None, "detector_fail", det_score, bbox

        # Ensure correct shape
        if face.shape != (3, 112, 112):
            return None, "detector_fail", det_score, bbox

        # Ensure [0,1] range (service already divides by 255)
        face = face.clamp(0.0, 1.0).contiguous()

        return face, "ok", det_score, bbox

    def detect_and_align(self, image):
        face, status, _, _ = self._call_detect_and_align(image)
        return face, status

    def detect_and_align_scored(self, image):
        """
        Same as detect_and_align(), but also returns the service's detection
        confidence (det_score, 0.0 on failure) — used by the
        adherence-confirmation frame-selection stage to rank candidate video
        frames. Not used by the pairwise-verification path (detect_and_align
        is unchanged and still the one FaceVerificationPipeline calls).

        Returns:
          aligned_face (torch.Tensor | None), status (str), det_score (float)
        """
        face, status, det_score, _ = self._call_detect_and_align(image)
        return face, status, det_score

    def detect_and_align_boxed(self, image):
        """
        Same as detect_and_align_scored(), but also returns the raw face
        bbox (original-image pixel space) — used only by
        adherence_confirmation.diagnostics.annotate_video, which draws boxes
        on the un-cropped frame rather than the aligned 112x112 crop.

        Returns:
          aligned_face (torch.Tensor | None), status (str), det_score (float),
          bbox (list[float, 4] | None)
        """
        return self._call_detect_and_align(image)

    def get_metadata(self):
        try:
            response = requests.get(
                f"{self.service_url}/metadata",
                timeout=self.timeout,
            )
            if response.status_code == 200:
                return response.json()
        except:
            pass
        return None

