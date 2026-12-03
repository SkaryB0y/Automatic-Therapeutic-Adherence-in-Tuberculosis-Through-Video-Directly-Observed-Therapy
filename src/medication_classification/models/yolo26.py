"""
src/medication_classification/models/yolo26.py

YOLOv26-M pill detection model wrapper — inference only.

RESPONSIBILITIES
─────────────────────────────────────────────────────────────────────────────
  - Load a trained YOLOv26-M checkpoint
  - Run inference on a single BGR numpy image
  - Return structured Detection results
  - Report model metadata

WHAT THIS FILE DOES NOT DO
─────────────────────────────────────────────────────────────────────────────
  - Training      → docker/pill_ultralytics/app/train_yolo26.py
  - FastAPI       → docker/pill_ultralytics/app/yolo26_main.py
  - Cropping      → src/medication_classification/inference/detector.py
  - Retrieval     → src/medication_classification/inference/embedder.py
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch

PRETRAINED_MODEL = "yolo26m.pt"   # downloaded by Ultralytics on first run
DEFAULT_WEIGHTS  = Path("/workspace/weights/yolo26/best.pt")
DEFAULT_CONF     = 0.25
DEFAULT_IOU      = 0.45
DEFAULT_IMGSZ    = 512


@dataclass
class Detection:
    bbox:       List[float]   # [x1, y1, x2, y2] pixel coords
    confidence: float
    class_id:   int           # always 0 — single-class pill detector


class YOLOv26Model:
    """
    Inference wrapper for a trained 26-M checkpoint.

    Args:
        weights_path:  Path to trained best.pt.
        conf:          Confidence threshold. Default 0.25.
        iou:           NMS IoU threshold. Default 0.45.
        imgsz:         Inference resolution. Must match training (512).
        device:        GPU device index or "cpu". Default 0.
    """

    def __init__(
        self,
        weights_path: str | Path = DEFAULT_WEIGHTS,
        conf:    float    = DEFAULT_CONF,
        iou:     float    = DEFAULT_IOU,
        imgsz:   int      = DEFAULT_IMGSZ,
        device:  int | str = 0,
    ) -> None:
        from ultralytics import YOLO

        self.weights_path = Path(weights_path)
        self.conf  = conf
        self.iou   = iou
        self.imgsz = imgsz
        self.device = device

        if not self.weights_path.exists():
            raise FileNotFoundError(
                f"YOLOv26 weights not found: {self.weights_path}\n"
                "Train first:  docker compose run --rm yolo26_train"
            )
        if not torch.cuda.is_available() and device != "cpu":
            raise RuntimeError("CUDA not available — pass device='cpu' for CPU inference.")

        self._model = YOLO(str(self.weights_path), task="detect")
        print(f"[YOLOv26-M] Loaded: {self.weights_path}")

    def detect(self, image_bgr: np.ndarray) -> List[Detection]:
        """
        Run inference on a BGR image (OpenCV format).

        Returns list of Detection objects sorted by confidence descending.
        Returns empty list on failure or no detections.
        """
        if image_bgr is None or image_bgr.ndim != 3:
            return []
        try:
            results = self._model.predict(
                source  = image_bgr,
                conf    = self.conf,
                iou     = self.iou,
                imgsz   = self.imgsz,
                device  = self.device,
                verbose = False,
            )
        except Exception as e:
            print(f"[YOLOv26-M] Inference error: {e}")
            return []

        if not results or results[0].boxes is None:
            return []

        r = results[0]
        assert r.boxes is not None
        import torch as _torch
        xyxy   = _torch.as_tensor(r.boxes.xyxy).cpu().numpy()
        confs  = _torch.as_tensor(r.boxes.conf).cpu().numpy()
        clss   = _torch.as_tensor(r.boxes.cls).cpu().numpy()
        detections = [
            Detection(
                bbox       = box.tolist(),
                confidence = float(score),
                class_id   = int(cls),
            )
            for box, score, cls in zip(xyxy, confs, clss)
        ]
        return sorted(detections, key=lambda d: d.confidence, reverse=True)

    def detect_dict(self, image_bgr: np.ndarray) -> List[Dict]:
        """detect() returning plain dicts for JSON serialisation."""
        return [
            {"bbox": d.bbox, "confidence": d.confidence, "class_id": d.class_id}
            for d in self.detect(image_bgr)
        ]

    def metadata(self) -> Dict:
        return {
            "model_name":   "YOLOv26-M Pill Detector",
            "architecture": "YOLOv26m",
            "weights":      str(self.weights_path),
            "conf":         self.conf,
            "iou":          self.iou,
            "imgsz":        self.imgsz,
            "n_classes":    1,
            "class_names":  ["pill"],
        }