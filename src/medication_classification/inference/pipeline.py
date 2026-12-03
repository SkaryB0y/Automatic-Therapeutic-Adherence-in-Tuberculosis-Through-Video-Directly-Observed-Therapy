"""
src/medication_classification/inference/pipeline.py

Full pill identification pipeline: image → detect → crop → embed → retrieve.

Chains Detector and Embedder into a single callable. Used by:
  - docker/pill_pytorch/app/embedding_main.py (HTTP service)
  - scripts/evaluate_pipeline.py (batch evaluation)

USAGE
─────────────────────────────────────────────────────────────────────────────
  from medication_classification.inference.pipeline import Pipeline

  pipe = Pipeline(
      detector_name  = "yolo26",
      embedder_name  = "mobilenetv4",
      gallery_csv    = "/workspace/data/.../gallery_2shot.csv",
  )
  result = pipe.run(image_bgr, top_k=5)
  # result["detections"]: list of detected + retrieved pills
  # result["n_detections"]: int
  # result["det_ms"]: float
  # result["emb_ms"]: float
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

from medication_classification.inference.detector import Detector, DetectorName
from medication_classification.inference.embedder import Embedder, EmbedderName


class Pipeline:
    """
    End-to-end pill identification pipeline.

    Args:
        detector_name:  "yolo26" or "rt_detr".
        embedder_name:  "efficientnetv2", "mobilenetv4", or "swin".
        gallery_csv:    Path to gallery CSV for retrieval index.
        detector_weights: Override detector weights path.
        embedder_weights: Override embedder weights path.
        conf:           Detection confidence threshold.
        iou:            Detection NMS IoU threshold.
        top_k:          Default number of retrieval results.
        device:         "cuda" or "cpu".
    """

    def __init__(
        self,
        detector_name:    DetectorName,
        embedder_name:    EmbedderName,
        gallery_csv:      str | Path,
        detector_weights: str | Path | None = None,
        embedder_weights: str | Path | None = None,
        conf:             float = 0.25,
        iou:              float = 0.45,
        top_k:            int   = 5,
        device:           str   = "cuda",
    ) -> None:
        self.detector_name = detector_name
        self.embedder_name = embedder_name
        self.default_top_k = top_k

        print(f"\n[Pipeline] Initialising: {detector_name} + {embedder_name}")

        self._detector = Detector(
            model_name   = detector_name,
            weights_path = detector_weights,
            conf         = conf,
            iou          = iou,
            device       = 0 if device == "cuda" else "cpu",
        )

        self._embedder = Embedder(
            model_name   = embedder_name,
            gallery_csv  = gallery_csv,
            weights_path = embedder_weights,
            device       = device,
        )

        print(f"[Pipeline] Ready: {detector_name} + {embedder_name}\n")

    def run(
        self,
        image_bgr: np.ndarray,
        top_k: Optional[int] = None,
        pad_px: int = 4,
    ) -> Dict:
        """
        Run the full pipeline on a single BGR image.

        Args:
            image_bgr: Input image in BGR format (OpenCV).
            top_k:     Number of retrieval results per detection.
            pad_px:    Bounding box padding before cropping.

        Returns:
            {
                "n_detections": int,
                "det_ms":       float,   detection inference time
                "emb_ms":       float,   total embedding + retrieval time
                "detections": [
                    {
                        "bbox":       [x1,y1,x2,y2],
                        "confidence": float,
                        "retrievals": [{"rank","score","class_id","label","image_path"}, ...]
                    },
                    ...
                ]
            }
        """
        k = top_k if top_k is not None else self.default_top_k

        # ── Detection ──────────────────────────────────────────────────────
        t0    = time.time()
        crops = self._detector.detect_and_crop(image_bgr, pad_px=pad_px)
        det_ms = (time.time() - t0) * 1000

        # ── Embedding + Retrieval ──────────────────────────────────────────
        t0 = time.time()
        detections = []
        for item in crops:
            retrievals = self._embedder.retrieve(item["crop"], top_k=k)
            detections.append({
                "bbox":       item["bbox"],
                "confidence": item["confidence"],
                "retrievals": retrievals,
            })
        emb_ms = (time.time() - t0) * 1000

        return {
            "n_detections": len(detections),
            "det_ms":       round(det_ms,  1),
            "emb_ms":       round(emb_ms,  1),
            "detections":   detections,
        }

    def metadata(self) -> Dict:
        return {
            "detector":  self._detector.metadata(),
            "embedder":  self._embedder.metadata(),
        }
