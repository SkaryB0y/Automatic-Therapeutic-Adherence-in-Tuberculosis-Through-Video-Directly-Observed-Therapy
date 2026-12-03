"""
src/adherence_confirmation/video/frame_sampling.py

Sparse, strided frame extraction from a video file.

Distinct from ingestion_classification's landmark_extractor.py, which reads
every frame (the action-recognition model needs the full temporal
sequence) — face identity and pill identification are single-instant
recognition tasks, so only a sparse sample of frames needs to be examined
before picking the single best one (see
adherence_confirmation.selection.frame_selection).

Usage:
    from adherence_confirmation.video.frame_sampling import sample_frames

    for frame_idx, frame_bgr in sample_frames(video_path, stride=5):
        ...
"""

from __future__ import annotations

from pathlib import Path
from typing import Iterator, Tuple

import cv2
import numpy as np
from PIL import Image

from common.utils.video_rotation import apply_rotation, get_rotation_degrees


def read_frame_at(video_path: str | Path, frame_idx: int) -> Image.Image:
    """
    Read a single specific frame from a video file as a PIL Image (RGB).

    Used to re-read the raw frame a selection function (e.g.
    select_best_face_frame) already picked by index, for callers that need
    the original unaligned frame rather than a pre-processed tensor/crop —
    e.g. PatientGallery.identify(), which does its own fresh detect+align.

    Seeks by sequential grab() up to frame_idx rather than
    cap.set(CAP_PROP_POS_FRAMES, ...) — that positional seek was found to be
    unreliable for some real recordings (variable frame rate footage)
    depending on which Docker image's OpenCV/ffmpeg build is decoding it:
    the exact same file+frame_idx read fine via tese-insightface but failed
    via tese-pill-pytorch. Sequential grab() is what sample_frames() already
    uses to find frame_idx in the first place, so it's guaranteed reachable
    this way regardless of backend, at the cost of an O(frame_idx) scan
    instead of an O(1) seek — negligible for these short clips.

    Raises:
        FileNotFoundError: if the video can't be opened.
        ValueError: if frame_idx can't be reached/read (out of range, corrupt frame).
    """
    path = Path(video_path)
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise FileNotFoundError(f"Cannot open video file: {path}")

    try:
        rotation = get_rotation_degrees(path)
        for i in range(frame_idx + 1):
            ok = cap.grab()
            if not ok:
                raise ValueError(f"Could not reach frame {frame_idx} in {path} (stopped at {i})")
        ok, frame_bgr = cap.retrieve()
        if not ok:
            raise ValueError(f"Could not read frame {frame_idx} from {path}")
        frame_bgr = apply_rotation(frame_bgr, rotation)
        frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        return Image.fromarray(frame_rgb)
    finally:
        cap.release()


def sample_frames(
    video_path: str | Path,
    stride: int = 5,
    start_frame: int = 0,
    end_frame: int | None = None,
) -> Iterator[Tuple[int, np.ndarray]]:
    """
    Read every `stride`-th frame from a video file, optionally restricted to
    a [start_frame, end_frame) sub-range — e.g. for an experiment that
    restricts a leg to only the first/middle/last third of a clip. Default
    range is the whole video, matching prior behavior exactly.

    Args:
        video_path:  Path to the video file.
        stride:      Frame interval — 1 reads every frame, 5 reads every
                     5th frame (roughly 6 samples/second at 30fps).
        start_frame: First frame index to consider (inclusive).
        end_frame:   Stop before this frame index (exclusive). None = end of video.

    Yields:
        (frame_idx, frame_bgr) for each sampled frame in [start_frame, end_frame), in order.

    Raises:
        FileNotFoundError: if the video can't be opened.
    """
    path = Path(video_path)
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise FileNotFoundError(f"Cannot open video file: {path}")

    try:
        rotation = get_rotation_degrees(path)
        frame_idx = 0
        while True:
            ok = cap.grab()
            if not ok:
                break
            if end_frame is not None and frame_idx >= end_frame:
                break
            if frame_idx >= start_frame and (frame_idx - start_frame) % stride == 0:
                ok, frame = cap.retrieve()
                if not ok:
                    break
                yield frame_idx, apply_rotation(frame, rotation)
            frame_idx += 1
    finally:
        cap.release()
