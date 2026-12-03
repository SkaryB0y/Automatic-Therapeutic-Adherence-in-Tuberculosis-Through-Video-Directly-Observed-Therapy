"""
src/adherence_confirmation/pipeline/adherence_pipeline.py

End-to-end orchestrator tying together the three legs of medication
adherence confirmation: face identity, medication identification, and
ingestion/action recognition. Each leg's detection/enrollment building
blocks already exist elsewhere in this repo — this module is purely the
glue that runs them against one video and combines the results into a
single verdict.

Usage:
    pipeline = AdherencePipeline(
        retina_detector, pill_detector,
        face_verification_pipeline, face_gallery_path,
        pill_embedder, ingestion_client,
    )
    result = pipeline.run(video_path, expected_patient_id="002")
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Optional

from adherence_confirmation.enrollment.face_patient_gallery import (
    DEFAULT_MATCH_THRESHOLD, PatientGallery,
)
from adherence_confirmation.selection.frame_selection import (
    select_best_face_frame, select_pill_candidates,
)
from adherence_confirmation.video.frame_sampling import read_frame_at

# Calibrated via scripts/adherence_confirmation/calibrate_pill_threshold.py
# against real genuine/impostor scores: 2 held-out TicTac reference photos
# (tictac_1.PNG=0.3464, tictac_3.PNG=0.5140 — patient 002's gallery only
# enrolls tictac_2.PNG) vs. 150 random real NIH pill images (impostor max
# 0.3472, 95th pct 0.2453). The mathematically-best split (Youden's J) is
# 0.34 — right at the impostor ceiling, a fragile margin given only 2
# genuine examples — so this uses 0.30 instead, trading a small ~2% false-
# positive rate (3/150 impostors) for more headroom below the lower genuine
# score against real-world score jitter. Re-run the calibration script as
# more genuine examples (more reference photos, confirmed-correct video
# crops) become available — this is a data-limited starting point, not an
# LFW-scale validated number.
DEFAULT_PILL_MATCH_THRESHOLD = 0.30


class AdherencePipeline:
    """
    Runs all three adherence-confirmation legs against a video and combines
    them into one verdict. Every leg is None-safe: if a leg finds nothing
    (no face/pill detected anywhere in the video, or the action classifier
    errors), that leg's result defaults to a non-match rather than raising,
    so one failing leg doesn't crash the whole run.
    """

    def __init__(
        self,
        retina_detector,
        pill_detector,
        face_verification_pipeline,
        face_gallery_path: str | Path,
        pill_embedder,
        ingestion_client,
        face_match_threshold: float = DEFAULT_MATCH_THRESHOLD,
        pill_match_threshold: float = DEFAULT_PILL_MATCH_THRESHOLD,
        frame_stride: int = 5,
    ):
        self.retina_detector = retina_detector
        self.pill_detector = pill_detector
        self.pill_embedder = pill_embedder
        self.ingestion_client = ingestion_client
        self.pill_match_threshold = pill_match_threshold
        self.frame_stride = frame_stride

        self.face_gallery = PatientGallery.load(
            face_gallery_path, face_verification_pipeline, threshold=face_match_threshold,
        )

    def _check_identity(self, video_path: str | Path, expected_patient_id: str) -> Dict:
        result = {"checked": False, "match": False, "patient_id": None, "score": None}

        face = select_best_face_frame(video_path, self.retina_detector, stride=self.frame_stride)
        if face is None:
            return result

        raw_frame = read_frame_at(video_path, face["frame_idx"])
        matches = self.face_gallery.identify(raw_frame, top_k=1)
        if not matches:
            return result

        top = matches[0]
        result["checked"] = True
        result["patient_id"] = top["patient_id"]
        result["score"] = top["score"]
        result["match"] = top["match"] and top["patient_id"] == expected_patient_id
        return result

    def _check_medication(self, video_path: str | Path) -> Dict:
        """
        Re-ranks pill candidates by retrieval similarity to the patient's
        gallery, rather than by detection confidence — a scene with a target
        pill plus decoys (or, in N03, only wrong-type items) needs the
        embedding model, not the detector's objectness score, to pick which
        candidate is actually a match. See select_pill_candidates()'s
        docstring for why detection-confidence-only selection fails here.
        """
        result = {"checked": False, "match": False, "score": None, "label": None}

        candidates = select_pill_candidates(
            video_path, self.pill_detector, stride=self.frame_stride,
            landmark_url=self.ingestion_client.landmark_url,
        )
        if not candidates:
            return result

        best = None
        for candidate in candidates:
            retrieved = self.pill_embedder.retrieve(candidate["crop"], top_k=1)
            if not retrieved:
                continue
            top = retrieved[0]
            if best is None or top["score"] > best["score"]:
                best = top

        if best is None:
            return result

        result["checked"] = True
        result["score"] = best["score"]
        result["label"] = best["ndc"]
        result["match"] = best["score"] >= self.pill_match_threshold
        return result

    def run(self, video_path: str | Path, expected_patient_id: str) -> Dict:
        identity = self._check_identity(video_path, expected_patient_id)
        medication = self._check_medication(video_path)
        ingestion = self.ingestion_client.classify_video(video_path)

        adherence_confirmed = (
            identity["match"]
            and medication["match"]
            and bool(ingestion.get("ingestion_detected", False))
        )

        return {
            "identity": identity,
            "medication": medication,
            "ingestion": ingestion,
            "adherence_confirmed": adherence_confirmed,
        }
