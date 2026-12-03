"""
src/adherence_confirmation/detection/wrist_roi.py

Per-frame wrist-relative ROI for pill detection, derived from the
ingestion_classification module's already-running MediaPipe Holistic
landmark service (ingestion_landmark_service, port 8020) rather than a
fixed-proportion guess — since it returns real per-frame pixel
coordinates, the ROI naturally scales with however close or far the
person is filming, without per-video calibration.

Combines two independent wrist estimates per frame, using whichever
succeed:
  - Pose model wrist (rows 9/10) — measured across 4 real test videos to
    survive fast motion/occlusion noticeably better than Hands (e.g. 70.7%
    vs 35.4% coverage on one clip), since Pose needs less of a clear view.
  - Hands model wrist (rows 15/21) — lower coverage on its own, but fails
    independently of Pose (occasionally tracks a hand Pose's wrist joint
    missed, or vice versa), so unioning both raises combined coverage
    above either alone.
Also requests a lower per-landmark confidence threshold than this
service's 0.3 production default (see ingestion_landmark_service's
conf_threshold param) — a padded ROI can tolerate a less-confident
position estimate, trading precision for yield.

Soft filter, not a hard gate: when neither source confidently tracks a
wrist that frame (the same conditions that also tend to defeat pill
detection itself), get_roi() returns None for that frame, and callers
should fall back to whole-frame detection rather than skip the frame.

The actual per-video landmark fetch lives in
adherence_confirmation.detection.landmark_tracker.LandmarkTracker — this
class just derives an ROI from it. Pass an existing LandmarkTracker in via
the landmark_tracker param when a caller (e.g. the skeleton-graph
diagnostic overlay) already fetched one for the same video, to avoid a
second redundant whole-video MediaPipe pass.

Usage:
    from adherence_confirmation.detection.wrist_roi import WristROITracker

    tracker = WristROITracker(video_path)
    roi = tracker.get_roi(frame_idx)   # (x1,y1,x2,y2) | None
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional, Tuple

from adherence_confirmation.detection.landmark_tracker import LandmarkTracker

# Row indices into the 27-landmark array (see docker/ingestion/app/landmark_extractor.py)
L_SHOULDER, R_SHOULDER = 5, 6
L_WRIST_POSE, R_WRIST_POSE = 9, 10
L_WRIST_HAND, R_WRIST_HAND = 15, 21
WRIST_CANDIDATES = (L_WRIST_POSE, R_WRIST_POSE, L_WRIST_HAND, R_WRIST_HAND)

DEFAULT_RADIUS_SCALE = 0.5   # ROI half-width/height, as a multiple of shoulder width
DEFAULT_WRIST_CONF_THRESHOLD = 0.15   # below the service's 0.3 production default


class WristROITracker:
    def __init__(
        self,
        video_path: str | Path | None = None,
        landmark_url: str | None = None,
        radius_scale: float = DEFAULT_RADIUS_SCALE,
        wrist_conf_threshold: float = DEFAULT_WRIST_CONF_THRESHOLD,
        timeout: float = 120.0,
        landmark_tracker: Optional[LandmarkTracker] = None,
    ):
        self.radius_scale = radius_scale

        if landmark_tracker is not None:
            self._tracker = landmark_tracker
        else:
            if video_path is None:
                raise ValueError("video_path is required when landmark_tracker is not provided")
            self._tracker = LandmarkTracker(
                video_path, landmark_url, conf_threshold=wrist_conf_threshold, timeout=timeout,
            )

    def _frame_roi(self, points_px, confidences) -> Optional[Tuple[float, float, float, float]]:
        valid = [idx for idx in WRIST_CANDIDATES if confidences[idx] > 0.0]
        if not valid:
            return None

        sx1, sy1 = points_px[L_SHOULDER]
        sx2, sy2 = points_px[R_SHOULDER]
        shoulder_width = ((sx1 - sx2) ** 2 + (sy1 - sy2) ** 2) ** 0.5
        if shoulder_width < 1e-3:
            return None
        radius = self.radius_scale * shoulder_width

        boxes = []
        for idx in valid:
            wx, wy = points_px[idx]
            boxes.append((wx - radius, wy - radius, wx + radius, wy + radius))

        x1 = max(0.0, min(b[0] for b in boxes))
        y1 = max(0.0, min(b[1] for b in boxes))
        x2 = min(float(self._tracker.frame_w), max(b[2] for b in boxes))
        y2 = min(float(self._tracker.frame_h), max(b[3] for b in boxes))
        return (x1, y1, x2, y2)

    def get_roi(self, frame_idx: int) -> Optional[Tuple[float, float, float, float]]:
        """
        Returns (x1,y1,x2,y2) in source-frame pixel space, or None if no
        wrist was confidently tracked for this frame — callers should fall
        back to whole-frame detection in that case, not skip the frame.
        """
        points_px, confidences = self._tracker.get_frame(frame_idx)
        if points_px is None:
            return None
        return self._frame_roi(points_px, confidences)
