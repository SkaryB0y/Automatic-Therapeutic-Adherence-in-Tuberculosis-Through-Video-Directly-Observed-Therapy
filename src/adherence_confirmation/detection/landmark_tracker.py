"""
src/adherence_confirmation/detection/landmark_tracker.py

Shared per-video MediaPipe landmark fetch + per-frame lookup, backing both
the wrist-relative pill-detection ROI (wrist_roi.py) and the skeleton-graph
diagnostic overlay (diagnostics/annotate_video.py) — both need the same
per-frame (27,) pixel + confidence data from ingestion_landmark_service, so
this factors out the one-shot whole-video HTTP fetch they'd otherwise each
make separately (a real cost: this call runs MediaPipe Holistic over every
frame of the video).

Usage:
    tracker = LandmarkTracker(video_path)
    points_px, confidences = tracker.get_frame(frame_idx)   # (27,2),(27,) | (None,None)
"""

from __future__ import annotations

from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np
import requests

DEFAULT_LANDMARK_URL = "http://localhost:8020"
DEFAULT_CONF_THRESHOLD = 0.15   # below the service's 0.3 production default


class LandmarkTracker:
    """
    Fetches per-frame MediaPipe landmarks for a whole video in one call
    (ingestion_landmark_service processes a full video per request, not a
    single frame), then answers get_frame(frame_idx) lookups cheaply.
    """

    def __init__(
        self,
        video_path: str | Path,
        landmark_url: str | None = None,
        conf_threshold: float = DEFAULT_CONF_THRESHOLD,
        timeout: float = 120.0,
    ):
        self.landmark_url = (landmark_url or DEFAULT_LANDMARK_URL).rstrip("/")
        self.conf_threshold = conf_threshold
        self.frame_w = 0
        self.frame_h = 0
        self._points: List[np.ndarray] = []       # per frame (27,2) pixel coords
        self._confidences: List[np.ndarray] = []  # per frame (27,)
        self._fetch(video_path, timeout)

    def _fetch(self, video_path: str | Path, timeout: float) -> None:
        with open(video_path, "rb") as f:
            response = requests.post(
                f"{self.landmark_url}/extract_with_pixels",
                files={"video": f},
                params={"conf_threshold": self.conf_threshold},
                timeout=timeout,
            )
        response.raise_for_status()
        payload = response.json()

        self.frame_w = payload["frame_width"]
        self.frame_h = payload["frame_height"]

        for norm_frame, pixel_frame in zip(payload["landmarks_normalized"], payload["landmarks_pixels"]):
            self._points.append(np.asarray(pixel_frame, dtype=np.float32))
            self._confidences.append(np.asarray([p[2] for p in norm_frame], dtype=np.float32))

    def get_frame(self, frame_idx: int) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
        """
        Returns (points_px (27,2), confidences (27,)) for frame_idx, or
        (None, None) if frame_idx is out of range.
        """
        if frame_idx < 0 or frame_idx >= len(self._points):
            return None, None
        return self._points[frame_idx], self._confidences[frame_idx]

    def num_frames(self) -> int:
        return len(self._points)
