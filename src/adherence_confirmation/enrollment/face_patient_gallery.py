"""
src/adherence_confirmation/enrollment/face_patient_gallery.py

1:N patient identification gallery for the adherence-confirmation pipeline.

Unlike face_recognition's own pairwise LFW/RFW verification ("are these two
photos the same person?"), this answers a different question: "which
enrolled patient, if any, is this photo?" — needed to confirm WHO is in an
adherence-check video before checking WHAT medication and WHETHER they took
it. No gallery/enrollment mechanism exists anywhere in face_recognition
itself — this lives here because it's specific to the adherence-confirmation
stage, not to face verification research.

Reuses FaceVerificationPipeline.process_image() for the detect+align+embed
step (the same RetinaFace + ArcFace services face_recognition already
calls — the winning pipeline on both LFW accuracy and RFW cross-race
fairness), so enrollment and query embeddings are produced identically —
enrolling from an unaligned reference photo and querying from an unaligned
video frame go through the exact same detect→align→embed path.

Match threshold recalibrated via
scripts/adherence_confirmation/calibrate_identity_threshold.py against the
VDOT v7 dataset (195 real clips, 15 enrolled patients, one identify() per
clip queried against all 15 galleries — 190 genuine + 2,660 impostor score
pairs, far more real data than the previous LFW-derived value): genuine
scores median 0.789 (min -0.043), impostor scores median 0.008 (99th
pct 0.197, one outlier at 0.798) — Youden's J and F1 both peak on a flat
0.27-0.35 band (TPR=0.995, FPR≈0.000), so 0.30 sits in the middle of that
plateau rather than at either edge. Previously 0.4, derived from LFW photo
pairs — a different domain (curated stills vs. phone-recorded video).

Note: this threshold governs the accept/reject decision on a genuine score;
it does not fix a same-clip misidentification where an impostor's score
happens to beat the genuine one in the top-1 FAISS search (rare — one
outlier aside, the bulk of impostor scores sit near zero) — that failure
mode needs better gallery quality (e.g. multiple reference photos per
patient), not a threshold change.

Usage:
    from face_recognition.detectors.retina_face import RetinaFaceDetector
    from face_recognition.recognizers.arcface import ArcFaceRecognizer
    from face_recognition.pipelines.verification import FaceVerificationPipeline
    from adherence_confirmation.enrollment.face_patient_gallery import PatientGallery

    pipeline = FaceVerificationPipeline(RetinaFaceDetector(), ArcFaceRecognizer())
    gallery  = PatientGallery(pipeline)
    gallery.enroll("p001", "Jane Doe", reference_photo)
    gallery.save("/workspace/weights/face_gallery/patients.faiss")

    matches = gallery.identify(query_frame)
    # [{"rank": 0, "patient_id": "p001", "name": "Jane Doe", "score": 0.71, "match": True}]
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List

from PIL import Image

from adherence_confirmation.enrollment.face_faiss_index import FaceGalleryIndex
from face_recognition.pipelines.verification import FaceVerificationPipeline

DEFAULT_MATCH_THRESHOLD = 0.30
EMB_DIM = 512


class PatientGallery:
    """
    Enrolls patient reference photos and identifies query photos against
    them via FAISS cosine-similarity search.
    """

    def __init__(
        self,
        pipeline:  FaceVerificationPipeline,
        emb_dim:   int   = EMB_DIM,
        threshold: float = DEFAULT_MATCH_THRESHOLD,
    ) -> None:
        self.pipeline  = pipeline
        self.threshold = threshold
        self._index    = FaceGalleryIndex(emb_dim=emb_dim)

    def enroll(self, patient_id: str, name: str, image: Image.Image) -> bool:
        """
        Embed a reference photo and add it to the gallery.

        Multiple reference photos per patient_id are supported — call this
        once per photo; identify() will report the closest match across all
        of them.

        Returns True on success, False if detection/embedding failed (e.g.
        no face found in the reference photo) — check the printed failure
        reason in that case.
        """
        emb, failure_reason = self.pipeline.process_image(image)
        if emb is None:
            print(f"[PatientGallery] Enrollment failed for '{patient_id}': {failure_reason}")
            return False

        self._index.add(emb.numpy(), patient_id=patient_id, name=name)
        print(f"[PatientGallery] Enrolled '{patient_id}' ({name})")
        return True

    def identify(self, image: Image.Image, top_k: int = 1) -> List[Dict]:
        """
        Embed a query photo and return the top_k closest enrolled patients.

        Each result includes "match": bool — whether score clears
        self.threshold. An empty list means detection/embedding failed on
        the query image itself (not the same as "no match found" — check
        the printed failure reason in that case).
        """
        emb, failure_reason = self.pipeline.process_image(image)
        if emb is None:
            print(f"[PatientGallery] Identification failed: {failure_reason}")
            return []

        matches = self._index.search(emb.numpy(), k=top_k)
        return [
            {
                "rank":       m.rank,
                "patient_id": m.patient_id,
                "name":       m.name,
                "score":      m.score,
                "match":      m.score >= self.threshold,
            }
            for m in matches
        ]

    def save(self, path: str | Path) -> None:
        self._index.save(path)

    @classmethod
    def load(
        cls,
        path:      str | Path,
        pipeline:  FaceVerificationPipeline,
        threshold: float = DEFAULT_MATCH_THRESHOLD,
    ) -> "PatientGallery":
        instance        = cls(pipeline, threshold=threshold)
        instance._index = FaceGalleryIndex.load(path)
        return instance

    def __repr__(self) -> str:
        return f"PatientGallery(threshold={self.threshold}, {self._index!r})"
