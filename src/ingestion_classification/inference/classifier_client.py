"""
src/ingestion_classification/inference/classifier_client.py

Service-based ingestion/action classifier client — calls the already-running
landmark extraction service (ingestion_landmark_service, port 8020) and one
of the classify services (stgcnpp_service/agcn2s_service/posec3d_service,
ports 8021-8023) over HTTP, mirroring
medication_classification.inference.detector_client.PillDetectorClient's
shape (service_url param/env fallback, requests, no local model weights).

classify_main.py's /classify endpoint takes pre-extracted landmarks, not a
raw video — so a full classification requires two calls: extract landmarks
from the video, then classify them. This client wraps both into one method.

Also provides IngestionEnsembleClient, which calls all three classify
services against the same landmarks and combines them with weights validated
by a real grid-search sweep (see DEFAULT_ENSEMBLE_WEIGHTS below) — a single
model only classified 1 of 4 real test videos correctly, so this is the
default for AdherencePipeline; IngestionClassifierClient remains for
single-model debugging/comparison.

Usage:
    client = IngestionClassifierClient(service_url="http://agcn2s_service:8022")
    result = client.classify_video(video_path)
    # {"status", "prediction", "confidence", "ingestion_detected",
    #  "intake_prob", "class_probs", "frame_scores", ...}

    ensemble = IngestionEnsembleClient()
    result = ensemble.classify_video(video_path)
    # {"status", "model": "ensemble", "weights", "prediction", "confidence",
    #  "ingestion_detected", "intake_prob", "class_probs", "per_model", ...}
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Dict

import requests

DEFAULT_SERVICE_URL = "http://localhost:8022"    # agcn2s_service
DEFAULT_LANDMARK_URL = "http://localhost:8020"   # ingestion_landmark_service

# Weighted-ensemble weights for the BINARY (background/intake) task, found by
# a real grid-search sweep over the exact checkpoints these services deploy —
# scripts/ingestion_classification/sweep_ensemble_weights_binary.py, best
# macro-F1 Pareto point (92.93%, vs. the best standalone model's 88.98%):
#   experiments/ingestion/multimodel/ensemble_sweep_binary/results.json
# Not the same weights as the earlier 3-class sweep (0.20/0.35/0.45) — that
# one was derived from different (3-class) checkpoints and ranks the models
# in a different order than their actual binary-task performance.
DEFAULT_ENSEMBLE_WEIGHTS: Dict[str, float] = {
    "stgcnpp": 0.350,
    "agcn2s":  0.200,
    "posec3d": 0.450,
}
DEFAULT_ENSEMBLE_SERVICE_URLS: Dict[str, str] = {
    "stgcnpp": "http://localhost:8021",
    "agcn2s":  "http://localhost:8022",
    "posec3d": "http://localhost:8023",
}


def _extract_landmarks(landmark_url: str, video_path: str | Path, timeout: float) -> Dict:
    with open(video_path, "rb") as f:
        response = requests.post(
            f"{landmark_url}/extract",
            files={"video": f},
            timeout=timeout,
        )
    response.raise_for_status()
    return response.json()


class IngestionClassifierClient:
    """
    Service-based ingestion/action classifier client.

    Returns the classify service's response dict as-is on success
    (see docker/ingestion/app/classify_main.py's /classify for the exact
    shape). Returns {"status": "error", "error": <reason>} on any failure
    (landmark extraction failure, classify-service failure) — check
    result["status"] before reading other keys.
    """

    def __init__(
        self,
        service_url: str | None = None,
        landmark_url: str | None = None,
        timeout: float = 60.0,
    ):
        self.service_url = (
            service_url
            or os.getenv("INGESTION_SERVICE_URL", DEFAULT_SERVICE_URL)
        ).rstrip("/")
        self.landmark_url = (
            landmark_url
            or os.getenv("INGESTION_LANDMARK_URL", DEFAULT_LANDMARK_URL)
        ).rstrip("/")
        self.timeout = timeout

    def classify_video(self, video_path: str | Path) -> Dict:
        """
        Extract landmarks from video_path, then classify them.

        Returns the classify service's full response dict, or
        {"status": "error", "error": <reason>} on failure at either stage.
        """
        try:
            landmark_payload = _extract_landmarks(self.landmark_url, video_path, self.timeout)
        except (requests.RequestException, OSError) as exc:
            return {"status": "error", "error": f"landmark_extraction_failed: {exc}"}

        if landmark_payload.get("status") != "ok":
            return {"status": "error", "error": f"landmark_extraction_failed: {landmark_payload}"}

        try:
            response = requests.post(
                f"{self.service_url}/classify",
                json={
                    "landmarks": landmark_payload["landmarks"],
                    "video_name": Path(video_path).name,
                },
                timeout=self.timeout,
            )
            response.raise_for_status()
        except requests.RequestException as exc:
            return {"status": "error", "error": f"classify_failed: {exc}"}

        return response.json()

    def get_metadata(self):
        try:
            response = requests.get(f"{self.service_url}/health", timeout=self.timeout)
            if response.status_code == 200:
                return response.json()
        except requests.RequestException:
            pass
        return None


class IngestionEnsembleClient:
    """
    Weighted-ensemble ingestion/action classifier client — calls all three
    binary classify services (stgcnpp_service/agcn2s_service/posec3d_service)
    against the same extracted landmarks and combines their class_probs with
    DEFAULT_ENSEMBLE_WEIGHTS (see module docstring for provenance). A single
    model only classified 1 of 4 real test videos correctly; the ensemble was
    validated to outperform every standalone model on the actual binary task.

    Returns the same shape as IngestionClassifierClient.classify_video()
    (status, ingestion_detected, intake_prob, class_probs, ...) plus
    "per_model" — each service's own raw response, for transparency/
    debugging — so callers (e.g. AdherencePipeline) that only read
    ingestion_detected/intake_prob need no changes to use this instead.
    """

    def __init__(
        self,
        service_urls: Dict[str, str] | None = None,
        landmark_url: str | None = None,
        weights: Dict[str, float] | None = None,
        timeout: float = 60.0,
    ):
        self.service_urls = {**DEFAULT_ENSEMBLE_SERVICE_URLS, **(service_urls or {})}
        self.landmark_url = (
            landmark_url
            or os.getenv("INGESTION_LANDMARK_URL", DEFAULT_LANDMARK_URL)
        ).rstrip("/")
        total = sum((weights or DEFAULT_ENSEMBLE_WEIGHTS).values())
        self.weights = {
            k: v / total for k, v in (weights or DEFAULT_ENSEMBLE_WEIGHTS).items()
        }
        self.timeout = timeout

    def classify_video(self, video_path: str | Path) -> Dict:
        """
        Extract landmarks once, classify with all three models, and combine
        their class_probs with self.weights.

        Returns {"status": "error", "error": <reason>} if landmark extraction
        fails, or if every classify service fails (a subset failing still
        produces a combined result renormalised over the models that
        succeeded — logged under "failed_models").
        """
        try:
            landmark_payload = _extract_landmarks(self.landmark_url, video_path, self.timeout)
        except (requests.RequestException, OSError) as exc:
            return {"status": "error", "error": f"landmark_extraction_failed: {exc}"}

        if landmark_payload.get("status") != "ok":
            return {"status": "error", "error": f"landmark_extraction_failed: {landmark_payload}"}

        request_body = {
            "landmarks": landmark_payload["landmarks"],
            "video_name": Path(video_path).name,
        }

        per_model: Dict[str, Dict] = {}
        failed_models = []
        for key, url in self.service_urls.items():
            try:
                response = requests.post(f"{url}/classify", json=request_body, timeout=self.timeout)
                response.raise_for_status()
                payload = response.json()
                if payload.get("status") != "ok" or "class_probs" not in payload:
                    raise ValueError(f"unexpected response: {payload}")
                per_model[key] = payload
            except (requests.RequestException, ValueError) as exc:
                failed_models.append(key)
                per_model[key] = {"status": "error", "error": str(exc)}

        succeeded = [k for k in self.service_urls if k not in failed_models]
        if not succeeded:
            return {"status": "error", "error": "all_models_failed", "per_model": per_model}

        renorm_total = sum(self.weights[k] for k in succeeded)
        background_prob = sum(
            self.weights[k] / renorm_total * per_model[k]["class_probs"]["background"]
            for k in succeeded
        )
        intake_prob = sum(
            self.weights[k] / renorm_total * per_model[k]["class_probs"]["intake"]
            for k in succeeded
        )

        return {
            "status": "ok",
            "model": "ensemble",
            "weights": {k: round(self.weights[k], 6) for k in succeeded},
            "failed_models": failed_models,
            "prediction": "intake" if intake_prob >= background_prob else "background",
            "confidence": max(intake_prob, background_prob),
            "ingestion_detected": intake_prob >= 0.5,
            "intake_prob": intake_prob,
            "class_probs": {"background": background_prob, "intake": intake_prob},
            "per_model": per_model,
        }

    def get_metadata(self):
        return {
            key: requests.get(f"{url}/health", timeout=self.timeout).json()
            if self._is_up(url) else None
            for key, url in self.service_urls.items()
        }

    def _is_up(self, url: str) -> bool:
        try:
            return requests.get(f"{url}/health", timeout=self.timeout).status_code == 200
        except requests.RequestException:
            return False
