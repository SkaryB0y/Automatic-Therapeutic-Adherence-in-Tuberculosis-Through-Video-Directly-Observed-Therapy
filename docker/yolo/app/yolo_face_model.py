import sys
from pathlib import Path
from typing import Tuple

import numpy as np
import torch
import torch.nn as nn
import cv2


# ------------------------------------------------------------------
# Deterministic container paths
# ------------------------------------------------------------------

PROJECT_ROOT = Path("/workspace")
YOLO_ROOT = PROJECT_ROOT / "yolov5-face"
WEIGHTS_PATH = PROJECT_ROOT / "weights" / "yolov5m-face.pt"

if not YOLO_ROOT.exists():
    raise RuntimeError(f"YOLO repo not found at {YOLO_ROOT}")

if not WEIGHTS_PATH.exists():
    raise RuntimeError(f"Weights not found at {WEIGHTS_PATH}")

if str(YOLO_ROOT) not in sys.path:
    sys.path.insert(0, str(YOLO_ROOT))


# ------------------------------------------------------------------
# YOLO imports
# ------------------------------------------------------------------

from models.experimental import attempt_load
from utils.torch_utils import select_device
from utils.general import non_max_suppression_face
from utils.datasets import letterbox


class YOLOFaceModel:

    ARCFACE_TEMPLATE = np.array(
        [
            [38.2946, 51.6963],
            [73.5318, 51.5014],
            [56.0252, 71.7366],
            [41.5493, 92.3655],
            [70.7299, 92.2041],
        ],
        dtype=np.float32,
    )

    def __init__(self) -> None:

        if not torch.cuda.is_available():
            raise RuntimeError("CUDA not available — YOLO requires GPU")

        self.device = select_device("0")

        self.model: nn.Module = attempt_load(
            str(WEIGHTS_PATH),
            map_location=self.device,
        )

        self.model.eval()

        self.img_size = 640
        self.conf_threshold = 0.5
        self.iou_threshold = 0.45
        self.output_size = 112

    # ------------------------------------------------------------------

    def _align_face(self, image: np.ndarray, src_landmarks: np.ndarray):

        M, _ = cv2.estimateAffinePartial2D(
            src_landmarks.astype(np.float32),
            self.ARCFACE_TEMPLATE,
            method=cv2.LMEDS,
        )

        if M is None:
            return None

        aligned = cv2.warpAffine(
            image,
            M,
            (self.output_size, self.output_size),
            borderValue=0.0,
        )

        return aligned

    # ------------------------------------------------------------------

    def detect_and_align(
        self,
        image_np: np.ndarray,
    ) -> Tuple[np.ndarray | None, str]:

        if image_np is None or image_np.ndim != 3:
            return None, "detector_fail"

        img0 = image_np.copy()

        # ------------------------------------------------------------
        # Letterbox resize (IMPORTANT: keep ratio + padding)
        # ------------------------------------------------------------
        img, ratio, pad = letterbox(
            img0,
            new_shape=self.img_size,
            auto=False
        )

        # BGR -> RGB, HWC -> CHW
        img = img[:, :, ::-1].transpose(2, 0, 1)
        img = np.ascontiguousarray(img)

        img_tensor = torch.from_numpy(img).to(self.device)
        img_tensor = img_tensor.float() / 255.0
        img_tensor = img_tensor.unsqueeze(0)

        try:
            with torch.no_grad():
                pred = self.model(img_tensor)[0]

            pred = non_max_suppression_face(
                pred,
                self.conf_threshold,
                self.iou_threshold,
            )[0]

        except Exception as e:
            return None, f"detector_fail: {e}"

        if pred is None or len(pred) == 0:
            return None, "detector_fail"

        pred = pred.cpu().numpy()

        # YOLOv5-Face output format:
        # x1,y1,x2,y2,conf,l1x,l1y,...,l5x,l5y,cls
        scores = pred[:, 4]

        # Landmarks are columns 5:15
        landmarks = pred[:, 5:15].reshape(-1, 5, 2)

        best_idx = int(np.argmax(scores))
        src_landmarks = landmarks[best_idx]

        # ------------------------------------------------------------
        # Scale landmarks back to original image
        # ------------------------------------------------------------
        gain = ratio[0]
        pad_x, pad_y = pad

        src_landmarks[:, 0] -= pad_x
        src_landmarks[:, 1] -= pad_y
        src_landmarks /= gain

        # ------------------------------------------------------------
        # Align face
        # ------------------------------------------------------------
        aligned = self._align_face(img0, src_landmarks)

        if aligned is None:
            return None, "alignment_fail"

        # ------------------------------------------------------------
        # Convert to float [0,1] for MobileFace
        # ------------------------------------------------------------
        aligned = aligned.astype(np.float32) / 255.0

        return aligned, "ok"