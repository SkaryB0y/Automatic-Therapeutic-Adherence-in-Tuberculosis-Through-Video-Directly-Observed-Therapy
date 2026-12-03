"""
src/adherence_confirmation/diagnostics/annotate_video.py

Standalone visual-QA tool: draw bounding boxes + confidence labels wherever
the face and pill detectors fire across a whole video, and write an
annotated output video a human can watch.

Deliberately separate from adherence_confirmation.selection.frame_selection
(which picks a single best frame efficiently for the production pipeline) —
the goal here is density and visibility for debugging detection quality
across a whole clip, not efficiency. Every frame is written (annotated when
sampled, passthrough otherwise), so output duration always matches the
source regardless of --stride.

Usage:
    from face_recognition.detectors.retina_face import RetinaFaceDetector
    from medication_classification.inference.detector_client import PillDetectorClient
    from adherence_confirmation.diagnostics.annotate_video import annotate_video

    stats = annotate_video(
        video_path, output_path,
        RetinaFaceDetector(), PillDetectorClient(),
    )
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import cv2
import numpy as np
from PIL import Image

from adherence_confirmation.detection.landmark_tracker import (
    DEFAULT_CONF_THRESHOLD as DEFAULT_LANDMARK_CONF_THRESHOLD, LandmarkTracker,
)
from adherence_confirmation.detection.tiled_pill_detector import (
    DEFAULT_OVERLAP, DEFAULT_TILE_SIZE, detect_tiled,
)
from adherence_confirmation.detection.wrist_roi import WristROITracker
from common.utils.video_rotation import apply_rotation, get_rotation_degrees
from ingestion_classification.graph import EDGES

SKELETON_COLOR = (255, 0, 255)


def draw_face_box(frame_bgr: np.ndarray, bbox, det_score: float) -> None:
    """Draw a face bbox + det_score label on frame_bgr, in-place."""
    x1, y1, x2, y2 = (int(v) for v in bbox)
    cv2.rectangle(frame_bgr, (x1, y1), (x2, y2), (0, 255, 0), 2)
    cv2.putText(
        frame_bgr, f"face {det_score:.2f}", (x1, max(0, y1 - 8)),
        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2,
    )


def draw_pill_box(frame_bgr: np.ndarray, bbox, confidence: float, class_id=None) -> None:
    """Draw a pill bbox + confidence label on frame_bgr, in-place."""
    x1, y1, x2, y2 = (int(v) for v in bbox)
    cv2.rectangle(frame_bgr, (x1, y1), (x2, y2), (0, 128, 255), 2)
    label = f"pill {confidence:.2f}" if class_id is None else f"pill[{class_id}] {confidence:.2f}"
    cv2.putText(
        frame_bgr, label, (x1, max(0, y1 - 8)),
        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 128, 255), 2,
    )


def draw_roi_box(frame_bgr: np.ndarray, roi) -> None:
    """Draw the wrist-relative search ROI (thin, unlabeled) so it's visible
    alongside the pill/face boxes for diagnostic comparison."""
    x1, y1, x2, y2 = (int(v) for v in roi)
    cv2.rectangle(frame_bgr, (x1, y1), (x2, y2), (255, 255, 0), 1)


def draw_skeleton(frame_bgr: np.ndarray, points_px, confidences, conf_threshold: float = 0.0) -> None:
    """
    Draw the 27-node MediaPipe skeleton graph on frame_bgr, in-place —
    the same EDGES (src/ingestion_classification/graph.py) the ingestion
    models themselves train on, so this shows exactly what movement they
    see, not an approximation. An edge/point is only drawn when its
    landmark(s) cleared conf_threshold that frame.
    """
    for i, j in EDGES:
        if confidences[i] <= conf_threshold or confidences[j] <= conf_threshold:
            continue
        pt1 = (int(points_px[i][0]), int(points_px[i][1]))
        pt2 = (int(points_px[j][0]), int(points_px[j][1]))
        cv2.line(frame_bgr, pt1, pt2, SKELETON_COLOR, 2)

    for idx in range(len(confidences)):
        if confidences[idx] <= conf_threshold:
            continue
        pt = (int(points_px[idx][0]), int(points_px[idx][1]))
        cv2.circle(frame_bgr, pt, 3, SKELETON_COLOR, -1)


def annotate_video(
    video_path: str | Path,
    output_path: str | Path,
    retina_detector,
    pill_detector,
    stride: int = 1,
    face_conf_threshold: float = 0.0,
    pill_conf_threshold: float = 0.0,
    use_tiled_pill_detection: bool = True,
    tile_size: int = DEFAULT_TILE_SIZE,
    tile_overlap: float = DEFAULT_OVERLAP,
    use_wrist_roi: bool = True,
    landmark_url: str | None = None,
    draw_roi: bool = True,
    roi_radius_scale: float | None = None,
    draw_skeleton_graph: bool = True,
    skeleton_conf_threshold: float = 0.0,
    landmark_conf_threshold: float = DEFAULT_LANDMARK_CONF_THRESHOLD,
) -> dict:
    """
    Read video_path frame by frame, run the face and pill detectors on every
    `stride`-th frame, draw all boxes clearing their threshold, and write
    every frame (annotated or passthrough) to output_path.

    Args:
        video_path:           Source video.
        output_path:          Destination video (created/overwritten).
        retina_detector:      Anything exposing detect_and_align_boxed(image).
        pill_detector:        Anything exposing detect(image_bgr) -> list of boxes.
        stride:               Run detectors every Nth frame (default 1 = every frame).
        face_conf_threshold:  Minimum det_score to draw a face box.
        pill_conf_threshold:  Minimum confidence to draw a pill box.
        use_tiled_pill_detection: Run the pill leg through detect_tiled() (see
                                  adherence_confirmation.detection.tiled_pill_detector)
                                  instead of a single whole-frame call — helps
                                  detect small handheld objects. Set False to
                                  fall back to a plain whole-frame call, e.g.
                                  for A/B comparison.
        tile_size:            Passed to detect_tiled() when use_tiled_pill_detection is True.
        tile_overlap:         Passed to detect_tiled() when use_tiled_pill_detection is True.
        use_wrist_roi:        Restrict pill detection to a wrist-relative ROI (see
                               adherence_confirmation.detection.wrist_roi.WristROITracker)
                               when one is confidently tracked that frame; falls back
                               to the whole frame otherwise. Only applies when
                               use_tiled_pill_detection is also True.
        landmark_url:         ingestion_landmark_service URL, passed to WristROITracker.
        draw_roi:             Draw the wrist ROI itself (thin cyan box) for visual
                               comparison against the pill detections.
        roi_radius_scale:     Overrides WristROITracker's default ROI half-width/height
                               (a multiple of shoulder width). None uses its default.
        draw_skeleton_graph:  Draw the 27-node MediaPipe skeleton graph (see
                               ingestion_classification.graph.EDGES) — the same
                               landmarks/topology the ingestion/action models
                               themselves consume — so it's possible to see what
                               movement they see, not just the face/pill boxes.
        skeleton_conf_threshold: Minimum per-landmark confidence to draw a joint/edge.
        landmark_conf_threshold: Passed to LandmarkTracker's underlying
                               ingestion_landmark_service call (shared by both the
                               wrist ROI and the skeleton overlay when both are enabled).

    Returns:
        {"frames_total", "frames_sampled", "frames_with_face", "frames_with_pill"}

    Raises:
        FileNotFoundError: if the source video can't be opened.
    """
    src_path = Path(video_path)
    cap = cv2.VideoCapture(str(src_path))
    if not cap.isOpened():
        raise FileNotFoundError(f"Cannot open video file: {src_path}")

    rotation = get_rotation_degrees(src_path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    if rotation in (90, 270):
        width, height = height, width  # decoder reports pre-rotation dims

    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(out_path), fourcc, fps, (width, height))

    frames_total = 0
    frames_sampled = 0
    frames_with_face = 0
    frames_with_pill = 0

    need_wrist_roi = use_tiled_pill_detection and use_wrist_roi
    landmark_tracker = (
        LandmarkTracker(src_path, landmark_url, conf_threshold=landmark_conf_threshold)
        if (need_wrist_roi or draw_skeleton_graph) else None
    )

    tracker_kwargs = {} if roi_radius_scale is None else {"radius_scale": roi_radius_scale}
    tracker = (
        WristROITracker(landmark_tracker=landmark_tracker, **tracker_kwargs)
        if need_wrist_roi else None
    )

    try:
        frame_idx = 0
        while True:
            ok, frame_bgr = cap.read()
            if not ok:
                break
            frame_bgr = apply_rotation(frame_bgr, rotation)
            frames_total += 1

            if frame_idx % stride == 0:
                frames_sampled += 1

                if draw_skeleton_graph and landmark_tracker is not None:
                    points_px, confidences = landmark_tracker.get_frame(frame_idx)
                    if points_px is not None:
                        draw_skeleton(frame_bgr, points_px, confidences, skeleton_conf_threshold)

                frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
                pil_image = Image.fromarray(frame_rgb)
                _, status, det_score, bbox = retina_detector.detect_and_align_boxed(pil_image)
                if status == "ok" and bbox is not None and det_score >= face_conf_threshold:
                    draw_face_box(frame_bgr, bbox, det_score)
                    frames_with_face += 1

                if use_tiled_pill_detection:
                    roi = tracker.get_roi(frame_idx) if tracker is not None else None
                    if roi is not None and draw_roi:
                        draw_roi_box(frame_bgr, roi)
                    boxes = detect_tiled(frame_bgr, pill_detector, tile_size=tile_size, overlap=tile_overlap, roi=roi)
                else:
                    boxes = pill_detector.detect(frame_bgr)
                frame_had_pill = False
                for box in boxes:
                    if box["confidence"] < pill_conf_threshold:
                        continue
                    draw_pill_box(frame_bgr, box["bbox"], box["confidence"], box.get("class_id"))
                    frame_had_pill = True
                if frame_had_pill:
                    frames_with_pill += 1

            writer.write(frame_bgr)
            frame_idx += 1
    finally:
        cap.release()
        writer.release()

    return {
        "frames_total": frames_total,
        "frames_sampled": frames_sampled,
        "frames_with_face": frames_with_face,
        "frames_with_pill": frames_with_pill,
    }
