"""
Holistic landmark extractor — 27 upper-body landmarks per frame.

Output layout per frame (27 × 3):
  Slot   Source      Description
  ─────────────────────────────────────────────────────────────────
  0      Pose        Nose
  1      Pose        Left eye
  2      Pose        Right eye
  3      Pose        Left ear
  4      Pose        Right ear
  5      Pose        Left shoulder
  6      Pose        Right shoulder
  7      Pose        Left elbow
  8      Pose        Right elbow
  9      Pose        Left wrist
  10     Pose        Right wrist
  11     FaceMesh    Upper lip center  (index 13)
  12     FaceMesh    Lower lip center  (index 14)
  13     FaceMesh    Mouth left corner (index 61)
  14     FaceMesh    Mouth right corner(index 291)
  15     Left hand   Wrist
  16     Left hand   Thumb tip
  17     Left hand   Index tip
  18     Left hand   Middle tip
  19     Left hand   Ring tip
  20     Left hand   Pinky tip
  21     Right hand  Wrist
  22     Right hand  Thumb tip
  23     Right hand  Index tip
  24     Right hand  Middle tip
  25     Right hand  Ring tip
  26     Right hand  Pinky tip

Channel layout per landmark: (norm_x, norm_y, confidence)
  norm_x/y — centred on shoulder midpoint, divided by shoulder width
  confidence — landmark.visibility for Pose; 1.0 / 0.0 for Face & Hands
  Landmarks with confidence < CONF_THRESHOLD are zeroed out entirely.
"""

import os
import tempfile

import cv2
from mediapipe.python.solutions.holistic import Holistic as _Holistic  # type: ignore[import]
import numpy as np

from common.utils.video_rotation import apply_rotation, get_rotation_degrees

# ── Indices ───────────────────────────────────────────────────────────────────
_POSE_FACE = [0, 2, 5, 7, 8]            # nose, L-eye, R-eye, L-ear, R-ear
_POSE_ARMS = [11, 12, 13, 14, 15, 16]  # L-shoulder, R-shoulder, L-elbow, R-elbow, L-wrist, R-wrist
_L_SHOULDER = 11
_R_SHOULDER = 12

_FACE_MOUTH = [13, 14, 61, 291]    # upper-lip, lower-lip, L-corner, R-corner

_HAND_POINTS = [0, 4, 8, 12, 16, 20]  # wrist, thumb, index, middle, ring, pinky

CONF_THRESHOLD = 0.3
N_LANDMARKS = 27


class LandmarkExtractor:
    def __init__(self):
        self._holistic = _Holistic(
            static_image_mode=False,
            model_complexity=1,
            smooth_landmarks=True,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5,
        )

    def extract(self, video_bytes: bytes, filename: str = "") -> tuple:
        """
        Process a video and return landmarks and validity ratio.

        Args:
            video_bytes: Raw video file content.
            filename:    Original filename (used to preserve extension for
                         codec detection via FFmpeg).

        Returns:
            landmarks (np.ndarray): shape (T, 23, 3), dtype float32
            valid_frame_ratio (float): fraction of frames with good pose
        """
        ext = os.path.splitext(filename)[1] if filename else ".mp4"
        with tempfile.NamedTemporaryFile(suffix=ext, delete=False) as tmp:
            tmp.write(video_bytes)
            tmp_path = tmp.name
        try:
            return self._process_video(tmp_path)
        finally:
            os.unlink(tmp_path)

    # ── Internal ──────────────────────────────────────────────────────────────

    def _process_video(self, path: str) -> tuple:
        cap = cv2.VideoCapture(path)
        if not cap.isOpened():
            raise ValueError(f"Cannot open video file: {path}")

        rotation = get_rotation_degrees(path)

        frame_list = []
        valid_count = 0

        while True:
            ok, frame = cap.read()
            if not ok:
                break
            frame = apply_rotation(frame, rotation)
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = self._holistic.process(rgb)
            lm, is_valid = self._extract_frame(results)
            frame_list.append(lm)
            if is_valid:
                valid_count += 1

        cap.release()

        T = len(frame_list)
        if T == 0:
            return np.zeros((0, N_LANDMARKS, 3), dtype=np.float32), 0.0

        landmarks = np.stack(frame_list, axis=0)          # (T, 23, 3)
        return landmarks, valid_count / T

    def _extract_frame(self, results, conf_threshold: float = CONF_THRESHOLD) -> tuple:
        """
        Extract 23 landmarks from a single MediaPipe Holistic result.

        Args:
            conf_threshold: Overrides the module default CONF_THRESHOLD for
                this call only — used by callers that want to trade position
                accuracy for higher yield (e.g. a padded downstream ROI that
                can tolerate a less-confident estimate).

        Returns:
            lm (np.ndarray): shape (23, 3)
            is_valid (bool): True if pose + both shoulders were confidently detected
        """
        lm = np.zeros((N_LANDMARKS, 3), dtype=np.float32)

        pose  = results.pose_landmarks
        face  = results.face_landmarks
        lhand = results.left_hand_landmarks
        rhand = results.right_hand_landmarks

        # Pose is required for coordinate normalisation.
        if pose is None:
            return lm, False

        pl = pose.landmark
        ls, rs = pl[_L_SHOULDER], pl[_R_SHOULDER]

        if ls.visibility < conf_threshold or rs.visibility < conf_threshold:
            return lm, False

        mid_x = (ls.x + rs.x) * 0.5
        mid_y = (ls.y + rs.y) * 0.5
        sw = float(np.hypot(ls.x - rs.x, ls.y - rs.y))
        if sw < 1e-6:
            return lm, False

        def _norm(x, y):
            return (x - mid_x) / sw, (y - mid_y) / sw

        row = 0

        # ── Group 1: face landmarks from Pose (5) ─────────────────────────
        for idx in _POSE_FACE:
            p = pl[idx]
            conf = float(p.visibility)
            if conf >= conf_threshold:
                nx, ny = _norm(p.x, p.y)
                lm[row] = (nx, ny, conf)
            row += 1

        # ── Group 2: arm landmarks from Pose (6) ──────────────────────────
        for idx in _POSE_ARMS:
            p = pl[idx]
            conf = float(p.visibility)
            if conf >= conf_threshold:
                nx, ny = _norm(p.x, p.y)
                lm[row] = (nx, ny, conf)
            row += 1

        # ── Group 3: mouth from FaceMesh (4) ──────────────────────────────
        # FaceMesh landmarks carry no per-point visibility; detection itself
        # is the confidence signal (1.0 if detected, stays 0 if not).
        if face is not None:
            fl = face.landmark
            for i, idx in enumerate(_FACE_MOUTH):
                p = fl[idx]
                nx, ny = _norm(p.x, p.y)
                lm[row + i] = (nx, ny, 1.0)
        row += len(_FACE_MOUTH)

        # ── Group 4: left hand wrist + fingertips (6) ────────────────────
        if lhand is not None:
            hl = lhand.landmark
            for i, idx in enumerate(_HAND_POINTS):
                p = hl[idx]
                nx, ny = _norm(p.x, p.y)
                lm[row + i] = (nx, ny, 1.0)
        row += len(_HAND_POINTS)

        # ── Group 5: right hand wrist + fingertips (6) ───────────────────
        if rhand is not None:
            hl = rhand.landmark
            for i, idx in enumerate(_HAND_POINTS):
                p = hl[idx]
                nx, ny = _norm(p.x, p.y)
                lm[row + i] = (nx, ny, 1.0)

        return lm, True

    # ── Pixel-coordinate extraction ───────────────────────────────────────────

    def _extract_pixel_coords(
        self, results, frame_w: int, frame_h: int
    ) -> np.ndarray:
        """
        Raw pixel (x, y) for all 23 landmarks from the same MediaPipe results
        object used by _extract_frame — no second MediaPipe call per frame.
        Returns (0, 0) for any landmark whose body part was not detected.
        The caller should gate drawing on the confidence channel from _extract_frame.
        """
        px = np.zeros((N_LANDMARKS, 2), dtype=np.float32)

        pose  = results.pose_landmarks
        face  = results.face_landmarks
        lhand = results.left_hand_landmarks
        rhand = results.right_hand_landmarks

        row = 0

        # Groups 1 & 2: Pose face + arms — same index order as _extract_frame
        if pose is not None:
            pl = pose.landmark
            for idx in _POSE_FACE:
                p = pl[idx]
                px[row] = (p.x * frame_w, p.y * frame_h)
                row += 1
            for idx in _POSE_ARMS:
                p = pl[idx]
                px[row] = (p.x * frame_w, p.y * frame_h)
                row += 1
        else:
            row += len(_POSE_FACE) + len(_POSE_ARMS)

        # Group 3: mouth from FaceMesh
        if face is not None:
            fl = face.landmark
            for i, idx in enumerate(_FACE_MOUTH):
                p = fl[idx]
                px[row + i] = (p.x * frame_w, p.y * frame_h)
        row += len(_FACE_MOUTH)

        # Group 4: left hand wrist + fingertips
        if lhand is not None:
            hl = lhand.landmark
            for i, idx in enumerate(_HAND_POINTS):
                p = hl[idx]
                px[row + i] = (p.x * frame_w, p.y * frame_h)
        row += len(_HAND_POINTS)

        # Group 5: right hand wrist + fingertips
        if rhand is not None:
            hl = rhand.landmark
            for i, idx in enumerate(_HAND_POINTS):
                p = hl[idx]
                px[row + i] = (p.x * frame_w, p.y * frame_h)

        return px

    def _process_video_with_pixels(self, path: str, conf_threshold: float = CONF_THRESHOLD) -> tuple:
        cap = cv2.VideoCapture(path)
        if not cap.isOpened():
            raise ValueError(f"Cannot open video file: {path}")

        rotation = get_rotation_degrees(path)
        frame_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        frame_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        if rotation in (90, 270):
            frame_w, frame_h = frame_h, frame_w  # decoder reports pre-rotation dims

        norm_list   = []
        pixel_list  = []
        valid_count = 0

        while True:
            ok, frame = cap.read()
            if not ok:
                break
            frame   = apply_rotation(frame, rotation)
            rgb     = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = self._holistic.process(rgb)
            norm_lm,  is_valid = self._extract_frame(results, conf_threshold)
            pixel_lm           = self._extract_pixel_coords(results, frame_w, frame_h)
            norm_list.append(norm_lm)
            pixel_list.append(pixel_lm)
            if is_valid:
                valid_count += 1

        cap.release()

        T = len(norm_list)
        if T == 0:
            empty_n = np.zeros((0, N_LANDMARKS, 3), dtype=np.float32)
            empty_p = np.zeros((0, N_LANDMARKS, 2), dtype=np.float32)
            return empty_n, empty_p, 0.0, frame_w, frame_h

        return (
            np.stack(norm_list,  axis=0),   # (T, 23, 3)
            np.stack(pixel_list, axis=0),   # (T, 23, 2)
            valid_count / T,
            frame_w,
            frame_h,
        )

    def extract_with_pixels(
        self, video_bytes: bytes, filename: str = "", conf_threshold: float = CONF_THRESHOLD
    ) -> tuple:
        """
        Process a video and return both normalized and raw-pixel landmark arrays.

        Args:
            conf_threshold: Overrides the module default CONF_THRESHOLD for
                this call only (see _extract_frame).

        Returns:
            norm_lm     (np.ndarray): shape (T, 23, 3) — normalized coords + conf
            pixel_lm    (np.ndarray): shape (T, 23, 2) — raw pixel (x, y)
            valid_ratio (float)
            frame_w     (int)
            frame_h     (int)
        """
        ext = os.path.splitext(filename)[1] if filename else ".mp4"
        with tempfile.NamedTemporaryFile(suffix=ext, delete=False) as tmp:
            tmp.write(video_bytes)
            tmp_path = tmp.name
        try:
            return self._process_video_with_pixels(tmp_path, conf_threshold)
        finally:
            os.unlink(tmp_path)

    def __del__(self):
        try:
            self._holistic.close()
        except Exception:
            pass
