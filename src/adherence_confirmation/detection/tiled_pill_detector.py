"""
src/adherence_confirmation/detection/tiled_pill_detector.py

Tiled ("SAHI-style") pill detection: slices a frame into overlapping tiles,
runs the existing pill detector service on each tile plus the full frame,
and merges the results with NMS.

Motivation: the pill detector (YOLOv26-M, imgsz=512) was trained on images
where the labeled pill occupies ~15% of the frame (median normalized box
width/height across a 200-file sample of Kaggle_1's NIH-Pill-rximage
labels). A small object like a tictac pinched between fingers, filmed at
arm's length, occupies only a few percent of the frame — once the whole
frame is resized to fit imgsz=512, it shrinks to roughly 10-20px, well
below what the detector was trained to resolve. Running detection on tiles
(crops of the frame, each resized independently to imgsz=512) keeps the
object's apparent size much closer to the training distribution, without
retraining the model.

Usage:
    from medication_classification.inference.detector_client import PillDetectorClient
    from adherence_confirmation.detection.tiled_pill_detector import detect_tiled

    boxes = detect_tiled(frame_bgr, PillDetectorClient())
"""

from __future__ import annotations

from typing import Dict, List, Tuple

import numpy as np

DEFAULT_TILE_SIZE = 384
DEFAULT_OVERLAP = 0.2
DEFAULT_IOU_MERGE = 0.5


def _make_tiles(
    width: int,
    height: int,
    tile_size: int,
    overlap: float,
) -> List[Tuple[int, int, int, int]]:
    """Cover a width x height frame with overlapping tile_size x tile_size boxes."""
    tw = min(tile_size, width)
    th = min(tile_size, height)

    stride_x = max(1, int(tw * (1 - overlap)))
    stride_y = max(1, int(th * (1 - overlap)))

    xs = sorted(set(list(range(0, max(width - tw, 0) + 1, stride_x)) + [max(0, width - tw)]))
    ys = sorted(set(list(range(0, max(height - th, 0) + 1, stride_y)) + [max(0, height - th)]))

    return [(x, y, x + tw, y + th) for y in ys for x in xs]


def _iou(a: List[float], b: List[float]) -> float:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0:
        return 0.0
    area_a = (ax2 - ax1) * (ay2 - ay1)
    area_b = (bx2 - bx1) * (by2 - by1)
    return inter / (area_a + area_b - inter)


def _nms(boxes: List[Dict], iou_threshold: float) -> List[Dict]:
    """Greedy NMS across merged tile detections — needed because a physical
    object sitting in a tile-overlap region gets detected once per tile it
    appears in."""
    boxes = sorted(boxes, key=lambda b: b["confidence"], reverse=True)
    kept: List[Dict] = []
    for box in boxes:
        if all(_iou(box["bbox"], k["bbox"]) < iou_threshold for k in kept):
            kept.append(box)
    return kept


def detect_tiled(
    frame_bgr: np.ndarray,
    pill_detector,
    tile_size: int = DEFAULT_TILE_SIZE,
    overlap: float = DEFAULT_OVERLAP,
    iou_merge: float = DEFAULT_IOU_MERGE,
    roi: Tuple[float, float, float, float] | None = None,
) -> List[Dict]:
    """
    Detect pills in frame_bgr by running pill_detector.detect() on the full
    frame (or, when roi is given, just that region) plus a grid of
    overlapping tiles, then merging all candidate boxes (translated back to
    full-frame coordinates) with NMS.

    Args:
        frame_bgr:     Full-resolution BGR frame.
        pill_detector: Anything exposing detect(image_bgr) -> list of
                       {"bbox", "confidence", "class_id"} dicts (e.g.
                       medication_classification.inference.detector_client.PillDetectorClient).
        tile_size:     Tile width/height in source pixels (capped to frame size).
        overlap:       Fractional overlap between adjacent tiles (0-1), so
                       objects spanning a tile boundary still appear whole
                       in at least one tile.
        iou_merge:     IoU threshold for de-duplicating the same physical
                       object detected in multiple overlapping tiles.
        roi:           Optional (x1,y1,x2,y2) to restrict tiling to — e.g.
                       from adherence_confirmation.detection.wrist_roi — so
                       fixed background objects outside the region a hand
                       could plausibly be in are never even scanned. None
                       (the default) scans the whole frame, unchanged from
                       before this parameter existed.

    Returns:
        [{"bbox": [x1,y1,x2,y2], "confidence": float, "class_id": int}, ...]
        in full-frame pixel coordinates, sorted by confidence descending.
    """
    height, width = frame_bgr.shape[:2]

    if roi is not None:
        rx1, ry1, rx2, ry2 = (int(v) for v in roi)
        rx1, ry1 = max(0, rx1), max(0, ry1)
        rx2, ry2 = min(width, rx2), min(height, ry2)
        if rx2 <= rx1 or ry2 <= ry1:
            roi = None  # degenerate region, ignore and fall back to whole frame

    if roi is not None:
        rx1, ry1, rx2, ry2 = (int(v) for v in roi)
        local_tiles = _make_tiles(rx2 - rx1, ry2 - ry1, tile_size, overlap)
        tiles = [(x1 + rx1, y1 + ry1, x2 + rx1, y2 + ry1) for x1, y1, x2, y2 in local_tiles]
        tiles.append((rx1, ry1, rx2, ry2))
    else:
        tiles = _make_tiles(width, height, tile_size, overlap)
        tiles.append((0, 0, width, height))  # full frame too, catches larger pills

    all_boxes: List[Dict] = []
    for x1, y1, x2, y2 in tiles:
        crop = frame_bgr[y1:y2, x1:x2]
        if crop.size == 0:
            continue  # degenerate tile (rounding, corrupt frame, etc.) — skip, don't crash
        for box in pill_detector.detect(crop):
            bx1, by1, bx2, by2 = box["bbox"]
            all_boxes.append({
                "bbox": [bx1 + x1, by1 + y1, bx2 + x1, by2 + y1],
                "confidence": box["confidence"],
                "class_id": box.get("class_id"),
            })

    return _nms(all_boxes, iou_merge)
