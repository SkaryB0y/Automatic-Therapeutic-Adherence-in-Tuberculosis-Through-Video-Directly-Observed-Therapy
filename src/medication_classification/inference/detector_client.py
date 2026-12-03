"""
src/medication_classification/inference/detector_client.py

Service-based pill detector client — calls the already-running
yolo26_pill_service (port 8010) or rt_detr_pill_service (port 8011) over
HTTP, mirroring face_recognition.detectors.retina_face.RetinaFaceDetector's
shape (service_url param/env fallback, requests, no local model weights).

Distinct from medication_classification.inference.detector.Detector, which
loads a detection model in-process (used by the standalone Pipeline/
embedding_main.py path) — this one talks to a running container instead, for
callers (like adherence_confirmation) that want to reuse the already-running
detection services rather than load another copy of the model.

Usage:
    client = PillDetectorClient(service_url="http://yolo26_pill_service:8010")
    boxes  = client.detect(image_bgr)
    # [{"bbox": [x1,y1,x2,y2], "confidence": float, "class_id": int}, ...]
"""

from __future__ import annotations

import io
import os
from typing import Dict, List

import cv2
import numpy as np
import requests
from PIL import Image


class PillDetectorClient:
    """
    Service-based pill detector client.

    Returns:
      boxes (list[dict]): [{"bbox": [x1,y1,x2,y2], "confidence": float, "class_id": int}, ...]
                           Empty list on failure or no detections — check
                           get_last_error() for the reason.
    """

    def __init__(
        self,
        service_url: str | None = None,
        timeout: float = 10.0,
    ):
        self.service_url = (
            service_url
            or os.getenv("PILL_DETECTOR_SERVICE_URL", "http://localhost:8010")
        ).rstrip("/")
        self.timeout = timeout
        self._last_error: str | None = None

    def _image_to_bytes(self, image_bgr: np.ndarray) -> bytes:
        img_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        pil_img = Image.fromarray(img_rgb)
        buf = io.BytesIO()
        pil_img.save(buf, format="JPEG")
        return buf.getvalue()

    def detect(self, image_bgr: np.ndarray) -> List[Dict]:
        """Detect pills in a BGR image. Returns [] on any failure."""
        self._last_error = None
        try:
            img_bytes = self._image_to_bytes(image_bgr)
            response = requests.post(
                f"{self.service_url}/detect",
                files={"image": img_bytes},
                timeout=self.timeout,
            )
        except requests.RequestException as exc:
            self._last_error = f"service_error: {exc}"
            return []

        if response.status_code != 200:
            self._last_error = f"service_error: HTTP {response.status_code}"
            return []

        try:
            payload = response.json()
        except ValueError:
            self._last_error = "service_error: invalid JSON"
            return []

        if payload.get("status") not in ("ok", "no_detections"):
            self._last_error = payload.get("status", "unknown_error")
            return []

        return payload.get("boxes", [])

    def get_last_error(self) -> str | None:
        return self._last_error

    def get_metadata(self):
        try:
            response = requests.get(f"{self.service_url}/metadata", timeout=self.timeout)
            if response.status_code == 200:
                return response.json()
        except requests.RequestException:
            pass
        return None
