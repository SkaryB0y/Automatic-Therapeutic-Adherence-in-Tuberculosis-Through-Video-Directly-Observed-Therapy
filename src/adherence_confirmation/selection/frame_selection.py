"""
src/adherence_confirmation/selection/frame_selection.py

Sparse-sampled, confidence-ranked frame selection for the identity and
medication legs of the adherence pipeline.

Both are single-instant recognition tasks (unlike action recognition, which
needs the full clip): sample the video sparsely, run only the cheap
detector on each sampled frame, and only run the expensive embedding step
once — on whichever sampled frame had the highest detection confidence.

Usage:
    from face_recognition.detectors.retina_face import RetinaFaceDetector
    from medication_classification.inference.detector_client import PillDetectorClient
    from adherence_confirmation.selection.frame_selection import (
        select_best_face_frame, select_best_pill_crop,
    )

    face_result = select_best_face_frame(video_path, RetinaFaceDetector())
    pill_result = select_best_pill_crop(video_path, PillDetectorClient())
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import cv2
import numpy as np
from PIL import Image

from adherence_confirmation.video.frame_sampling import sample_frames
from adherence_confirmation.detection.tiled_pill_detector import (
    DEFAULT_OVERLAP, DEFAULT_TILE_SIZE, detect_tiled,
)
from adherence_confirmation.detection.wrist_roi import WristROITracker

# Padding/min-size convention mirrors
# medication_classification.inference.detector.Detector.detect_and_crop()
# exactly, so crops selected here look like what the rest of the pill
# pipeline already expects.
PAD_PX      = 4
MIN_CROP_PX = 16

# Minimum bbox IoU between a new detection and a track's last detection to
# count as the same person, for select_best_face_frame's duration check.
FACE_TRACK_IOU_THRESHOLD = 0.3


def _iou(a, b) -> float:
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


def select_best_face_frame(
    video_path: str | Path,
    retina_detector,
    stride: int = 5,
    track_iou_threshold: float = FACE_TRACK_IOU_THRESHOLD,
    start_frame: int = 0,
    end_frame: int | None = None,
) -> Optional[dict]:
    """
    Sample frames from the video and return the highest-confidence detection
    from whichever face was tracked for the longest duration — not simply
    the single highest-confidence detection across the whole video.

    RetinaFace only ever returns its single most confident face per frame
    (see retinaface_model.py), so a person passing through the background
    (e.g. the SOP's "Dynamic" background condition) can occasionally score
    higher in an individual frame than the actual subject, and get selected
    instead — a real misidentification observed in testing (a background
    person in one patient's clips got picked as "the" face and matched to
    their own enrolled identity). Tracking bbox position across sampled
    frames and picking the longest-duration track fixes this: the actual
    subject is continuously in frame for nearly the whole clip, while a
    background passerby only forms a short-lived track.

    Args:
        video_path:          Path to the video file.
        retina_detector:     A face_recognition.detectors.retina_face.RetinaFaceDetector
                             (or anything exposing detect_and_align_boxed()).
        stride:              Frame sampling interval (see frame_sampling.sample_frames).
        track_iou_threshold: Minimum bbox IoU between a new detection and a
                             track's most recent detection to count as the
                             same person appearing again.

    Returns:
        {"face_tensor": torch.Tensor [3,112,112], "det_score": float, "frame_idx": int}
        or None if no sampled frame yielded a successful detection.
    """
    tracks: list[list[dict]] = []

    for frame_idx, frame_bgr in sample_frames(video_path, stride=stride,
                                               start_frame=start_frame, end_frame=end_frame):
        frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        pil_image = Image.fromarray(frame_rgb)

        face_tensor, status, det_score, bbox = retina_detector.detect_and_align_boxed(pil_image)
        if status != "ok" or face_tensor is None or bbox is None:
            continue

        entry = {"face_tensor": face_tensor, "det_score": det_score, "frame_idx": frame_idx, "bbox": bbox}

        track = next(
            (t for t in tracks if _iou(t[-1]["bbox"], bbox) >= track_iou_threshold), None,
        )
        if track is not None:
            track.append(entry)
        else:
            tracks.append([entry])

    if not tracks:
        return None

    longest_track = max(tracks, key=len)
    best_entry = max(longest_track, key=lambda e: e["det_score"])

    return {
        "face_tensor": best_entry["face_tensor"],
        "det_score":   best_entry["det_score"],
        "frame_idx":   best_entry["frame_idx"],
    }


def select_best_pill_crop(
    video_path: str | Path,
    pill_detector,
    stride: int = 5,
    tile_size: int = DEFAULT_TILE_SIZE,
    tile_overlap: float = DEFAULT_OVERLAP,
    use_wrist_roi: bool = True,
    landmark_url: str | None = None,
) -> Optional[dict]:
    """
    Sample frames from the video and return the highest-confidence pill
    detection crop across all sampled frames.

    Detection runs via detect_tiled() (see
    adherence_confirmation.detection.tiled_pill_detector) rather than a
    single whole-frame call — a handheld pill/tictac at arm's length is
    often too small, relative to the whole frame, for the detector to
    resolve after it's resized to the model's imgsz; tiling keeps the
    object's apparent size closer to what the detector was trained on.

    When use_wrist_roi is True, detection on each sampled frame is further
    restricted to a region around the tracked wrist (see
    adherence_confirmation.detection.wrist_roi.WristROITracker) when one is
    confidently tracked that frame — this excludes fixed background objects
    a hand could never plausibly be near (observed in testing: a detector
    trained on pill-only crops can mistake round upholstered furniture for
    a pill). Falls back to the whole frame when no wrist is tracked, so it
    only ever removes false positives, never recall.

    Args:
        video_path:    Path to the video file.
        pill_detector: A medication_classification.inference.detector_client.PillDetectorClient
                       (or anything exposing detect(image_bgr) -> list of boxes).
        stride:        Frame sampling interval (see frame_sampling.sample_frames).
        tile_size:     Tile width/height in source pixels, passed to detect_tiled().
        tile_overlap:  Fractional overlap between adjacent tiles, passed to detect_tiled().
        use_wrist_roi: Restrict pill detection to a wrist-relative ROI when tracked.
        landmark_url:  ingestion_landmark_service URL, passed to WristROITracker.

    Returns:
        {"crop": np.ndarray BGR, "bbox": [x1,y1,x2,y2], "confidence": float,
         "class_id": int, "frame_idx": int}
        or None if no sampled frame yielded a detection.
    """
    best = None
    tracker = WristROITracker(video_path, landmark_url) if use_wrist_roi else None

    for frame_idx, frame_bgr in sample_frames(video_path, stride=stride):
        roi = tracker.get_roi(frame_idx) if tracker is not None else None
        boxes = detect_tiled(frame_bgr, pill_detector, tile_size=tile_size, overlap=tile_overlap, roi=roi)
        if not boxes:
            continue

        top_box = max(boxes, key=lambda b: b["confidence"])
        if best is not None and top_box["confidence"] <= best["confidence"]:
            continue

        h, w = frame_bgr.shape[:2]
        x1, y1, x2, y2 = top_box["bbox"]
        x1c = max(0, int(x1) - PAD_PX)
        y1c = max(0, int(y1) - PAD_PX)
        x2c = min(w, int(x2) + PAD_PX)
        y2c = min(h, int(y2) + PAD_PX)

        if (x2c - x1c) < MIN_CROP_PX or (y2c - y1c) < MIN_CROP_PX:
            continue

        best = {
            "crop":       frame_bgr[y1c:y2c, x1c:x2c],
            "bbox":       [x1c, y1c, x2c, y2c],
            "confidence": top_box["confidence"],
            "class_id":   top_box.get("class_id"),
            "frame_idx":  frame_idx,
        }

    return best


def _crop_box(frame_bgr, bbox) -> Optional[np.ndarray]:
    h, w = frame_bgr.shape[:2]
    x1, y1, x2, y2 = bbox
    x1c = max(0, int(x1) - PAD_PX)
    y1c = max(0, int(y1) - PAD_PX)
    x2c = min(w, int(x2) + PAD_PX)
    y2c = min(h, int(y2) + PAD_PX)
    if (x2c - x1c) < MIN_CROP_PX or (y2c - y1c) < MIN_CROP_PX:
        return None
    return frame_bgr[y1c:y2c, x1c:x2c]


def select_pill_candidates(
    video_path: str | Path,
    pill_detector,
    stride: int = 5,
    tile_size: int = DEFAULT_TILE_SIZE,
    tile_overlap: float = DEFAULT_OVERLAP,
    use_wrist_roi: bool = True,
    landmark_url: str | None = None,
    top_frames: int = 5,
    boxes_per_frame: int = 3,
    start_frame: int = 0,
    end_frame: int | None = None,
) -> list[dict]:
    """
    Sample frames, run tiled(+ROI) pill detection, and return candidate crops
    from the highest-confidence frames — keeping up to `boxes_per_frame` boxes
    from each of the `top_frames` frames, rather than collapsing every frame
    to its single best box the way select_best_pill_crop() does.

    Why this exists: a frame can contain more than one pill-like object at
    once (the SOP's C04-C06 clips show a target pill plus 2 decoys
    simultaneously; N03 shows 3 wrong-type items). select_best_pill_crop()
    discards every box but the frame's single highest-*detection*-confidence
    one before any identity check ever happens — so if a decoy's detection
    score edges out the real target's, the target is gone before retrieval
    gets a chance to tell them apart. This returns multiple candidates so a
    caller (e.g. AdherencePipeline) can re-rank them by retrieval similarity
    to the patient's gallery instead of by detection confidence.

    Returns:
        List of {"crop", "bbox", "confidence", "class_id", "frame_idx"}
        dicts, sorted by detection confidence descending. Empty list if no
        sampled frame yielded a detection.
    """
    tracker = WristROITracker(video_path, landmark_url) if use_wrist_roi else None

    # (max_confidence_in_frame, frame_idx, boxes, frame_bgr) per frame that
    # had at least one detection.
    frame_hits: list[tuple] = []

    for frame_idx, frame_bgr in sample_frames(video_path, stride=stride,
                                               start_frame=start_frame, end_frame=end_frame):
        roi = tracker.get_roi(frame_idx) if tracker is not None else None
        boxes = detect_tiled(frame_bgr, pill_detector, tile_size=tile_size, overlap=tile_overlap, roi=roi)
        if not boxes:
            continue
        max_conf = max(b["confidence"] for b in boxes)
        frame_hits.append((max_conf, frame_idx, boxes, frame_bgr))

    frame_hits.sort(key=lambda x: x[0], reverse=True)

    candidates: list[dict] = []
    for _, frame_idx, boxes, frame_bgr in frame_hits[:top_frames]:
        top_boxes = sorted(boxes, key=lambda b: b["confidence"], reverse=True)[:boxes_per_frame]
        for box in top_boxes:
            crop = _crop_box(frame_bgr, box["bbox"])
            if crop is None:
                continue
            candidates.append({
                "crop":       crop,
                "bbox":       box["bbox"],
                "confidence": box["confidence"],
                "class_id":   box.get("class_id"),
                "frame_idx":  frame_idx,
            })

    return candidates
