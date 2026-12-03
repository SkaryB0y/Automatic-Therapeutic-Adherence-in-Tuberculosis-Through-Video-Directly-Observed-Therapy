"""
src/medication_classification/models/rt_detr.py

RT-DETR-L pill detection model wrapper — inference only.

RESPONSIBILITIES
─────────────────────────────────────────────────────────────────────────────
  - Load a trained RT-DETR-L checkpoint
  - Run inference on a single BGR numpy image
  - Return structured Detection results identical to yolo26.py's format
  - Report model metadata

WHAT THIS FILE DOES NOT DO
─────────────────────────────────────────────────────────────────────────────
  - Training      → docker/pill_ultralytics/app/train_rt_detr.py
  - FastAPI       → docker/pill_ultralytics/app/rt_detr_main.py
  - Cropping      → src/medication_classification/inference/detector.py
  - Retrieval     → src/medication_classification/inference/embedder.py

NOTE ON INTERFACE COMPATIBILITY
─────────────────────────────────────────────────────────────────────────────
RTDETRModel and YOLOv8Model expose identical public APIs:
  .detect(image_bgr) → List[Detection]
  .detect_dict(image_bgr) → List[Dict]
  .metadata() → Dict

This allows detector.py to use either model interchangeably without
branching on model type.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List

import numpy as np
import torch

from medication_classification.models.yolo26 import Detection

PRETRAINED_MODEL = "rtdetr-l.pt"
DEFAULT_WEIGHTS  = Path("/workspace/weights/rt_detr/best.pt")
DEFAULT_CONF     = 0.25
DEFAULT_IOU      = 0.45
DEFAULT_IMGSZ    = 768


class RTDETRModel:
    """
    Inference wrapper for a trained RT-DETR-L checkpoint.

    Ultralytics exposes RT-DETR through the same YOLO class —
    the model architecture is determined by the checkpoint, not the class.

    Args:
        weights_path:  Path to trained best.pt.
        conf:          Confidence threshold. Default 0.25.
        iou:           NMS IoU threshold. Default 0.45.
        imgsz:         Inference resolution. Must match training (768).
        device:        GPU device index or "cpu". Default 0.
    """

    def __init__(
        self,
        weights_path: str | Path = DEFAULT_WEIGHTS,
        conf:    float     = DEFAULT_CONF,
        iou:     float     = DEFAULT_IOU,
        imgsz:   int       = DEFAULT_IMGSZ,
        device:  int | str = 0,
    ) -> None:
        from ultralytics import YOLO

        self.weights_path = Path(weights_path)
        self.conf   = conf
        self.iou    = iou
        self.imgsz  = imgsz
        self.device = device

        if not self.weights_path.exists():
            raise FileNotFoundError(
                f"RT-DETR weights not found: {self.weights_path}\n"
                "Train first:  docker compose run --rm rt_detr_train"
            )
        if not torch.cuda.is_available() and device != "cpu":
            raise RuntimeError("CUDA not available — pass device='cpu' for CPU inference.")

        self._model = YOLO(str(self.weights_path), task="detect")
        print(f"[RT-DETR-L] Loaded: {self.weights_path}")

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
            print(f"[RT-DETR-L] Inference error: {e}")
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
            "model_name":   "RT-DETR-L Pill Detector",
            "architecture": "RT-DETR-L",
            "weights":      str(self.weights_path),
            "conf":         self.conf,
            "iou":          self.iou,
            "imgsz":        self.imgsz,
            "n_classes":    1,
            "class_names":  ["pill"],
        }