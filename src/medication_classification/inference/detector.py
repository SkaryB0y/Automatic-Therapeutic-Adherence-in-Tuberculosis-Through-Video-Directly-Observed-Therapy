"""
src/medication_classification/inference/detector.py

Detector factory + crop utility.

Loads either YOLOv8Model or RTDETRModel by name, runs detection on an image,
and crops the detected bounding boxes into individual pill images ready for
the embedding model.

This is the only file that needs to know about both detector types.
Everything above (FastAPI services, pipeline script) deals with this file
and never imports yolo26.py or rt_detr.py directly.

USAGE
─────────────────────────────────────────────────────────────────────────────
  from medication_classification.inference.detector import Detector

  det = Detector(model_name="yolo26", weights_path="/workspace/weights/yolo26/best.pt")
  crops = det.detect_and_crop(image_bgr)
  # crops: list of {"crop": np.ndarray, "bbox": [...], "confidence": float}
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Literal

import cv2
import numpy as np

# Supported detector names
DetectorName = Literal["yolo26", "rt_detr"]

DETECTOR_DEFAULTS = {
    "yolo26": {
        "weights": Path("/workspace/weights/yolo26/best.pt"),
        "imgsz":   512,
    },
    "rt_detr": {
        "weights": Path("/workspace/weights/rt_detr/best.pt"),
        "imgsz":   768,
    },
}

# Minimum crop size — crops smaller than this are likely noise
MIN_CROP_PX = 16


class Detector:
    """
    Unified interface for pill detection + cropping.

    Args:
        model_name:    "yolo26" or "rt_detr".
        weights_path:  Override default weights path.
        conf:          Detection confidence threshold.
        iou:           NMS IoU threshold.
        device:        GPU device index or "cpu".
    """

    def __init__(
        self,
        model_name:   DetectorName,
        weights_path: str | Path | None = None,
        conf:         float = 0.25,
        iou:          float = 0.45,
        device:       int | str = 0,
    ) -> None:
        if model_name not in DETECTOR_DEFAULTS:
            raise ValueError(
                f"Unknown detector: '{model_name}'. "
                f"Choose from: {list(DETECTOR_DEFAULTS.keys())}"
            )

        defaults = DETECTOR_DEFAULTS[model_name]
        wp       = Path(weights_path) if weights_path else defaults["weights"]
        imgsz    = defaults["imgsz"]

        if model_name == "yolo26":
            from medication_classification.models.yolo26 import YOLOv26Model
            self._model = YOLOv26Model(
                weights_path=wp, conf=conf, iou=iou,
                imgsz=imgsz, device=device,
            )
        else:
            from medication_classification.models.rt_detr import RTDETRModel
            self._model = RTDETRModel(
                weights_path=wp, conf=conf, iou=iou,
                imgsz=imgsz, device=device,
            )

        self.model_name = model_name

    def detect(self, image_bgr: np.ndarray) -> List[Dict]:
        """
        Run detection. Returns list of detection dicts.

        Each dict: {"bbox": [x1,y1,x2,y2], "confidence": float, "class_id": int}
        """
        return self._model.detect_dict(image_bgr)

    def detect_and_crop(
        self,
        image_bgr: np.ndarray,
        pad_px: int = 4,
    ) -> List[Dict]:
        """
        Run detection and return cropped pill images.

        Args:
            image_bgr: Source image in BGR format.
            pad_px:    Optional padding around each bounding box (pixels).

        Returns list of dicts:
            {
                "crop":       np.ndarray  BGR crop, ready for embedding,
                "bbox":       [x1,y1,x2,y2],
                "confidence": float,
                "class_id":   int,
            }

        Crops smaller than MIN_CROP_PX in either dimension are skipped.
        """
        detections = self._model.detect_dict(image_bgr)
        h, w       = image_bgr.shape[:2]
        results    = []

        for det in detections:
            x1, y1, x2, y2 = det["bbox"]

            # Apply padding, clamped to image bounds
            x1c = max(0,  int(x1) - pad_px)
            y1c = max(0,  int(y1) - pad_px)
            x2c = min(w,  int(x2) + pad_px)
            y2c = min(h,  int(y2) + pad_px)

            if (x2c - x1c) < MIN_CROP_PX or (y2c - y1c) < MIN_CROP_PX:
                continue

            crop = image_bgr[y1c:y2c, x1c:x2c]
            results.append({
                "crop":       crop,
                "bbox":       [x1c, y1c, x2c, y2c],
                "confidence": det["confidence"],
                "class_id":   det["class_id"],
            })

        return results

    def metadata(self) -> Dict:
        return self._model.metadata()
