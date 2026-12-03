"""
src/adherence_confirmation/enrollment/face_faiss_index.py

FAISS inner-product index for 1:N face identification (the patient
enrollment gallery), mirroring
medication_classification.retrieval.faiss_index.FaissIndex — same
IndexFlatIP + L2-normalise-then-cosine approach, and the same faiss-cpu
C++ stub calling convention (explicit n / pre-allocated outputs via
swig_ptr — see that file's docstring for why the numpy-friendly overloads
aren't used directly).

Kept as its own small file rather than importing the medication_classification
version directly: the metadata schema differs (patient_id + name vs.
class_id + image_path + is_front), and cross-module imports between
src/face_recognition and src/medication_classification would couple two
otherwise-independent research modules for the sake of a ~150-line,
dependency-free wrapper.
"""

from __future__ import annotations

import pickle
from dataclasses import dataclass
from pathlib import Path

import faiss
import numpy as np


@dataclass
class FaceMatch:
    """
    Single result from a gallery search.

    Attributes:
        rank:       Position in the result list (0 = most similar).
        score:      Cosine similarity in [-1, 1]. Higher = more similar.
        patient_id: Enrolled patient identifier.
        name:       Enrolled patient display name.
    """
    rank:       int
    score:      float
    patient_id: str
    name:       str


def _faiss_add(index: faiss.IndexFlatIP, xb: np.ndarray) -> None:
    """
    Add vectors to a FAISS index.

    faiss-cpu's Python API differs across versions: newer builds expose the
    numpy-friendly overload add(x); older pinned builds expose only the raw
    SWIG signature add(n, x) (see
    medication_classification.retrieval.faiss_index for that convention —
    confirmed still needed for whatever faiss-cpu version ships in this
    project's Docker images). Try the modern call first and fall back to
    the legacy one so this works unmodified in either environment.
    """
    try:
        index.add(xb)  # type: ignore[call-arg]
    except TypeError:
        index.add(xb.shape[0], faiss.swig_ptr(xb))  # type: ignore[arg-type]


def _faiss_search(
    index: faiss.IndexFlatIP,
    xq:    np.ndarray,
    k:     int,
) -> tuple[np.ndarray, np.ndarray]:
    """Search a FAISS index — see _faiss_add for why both call styles are tried."""
    try:
        return index.search(xq, k)  # type: ignore[call-arg]
    except TypeError:
        nq        = xq.shape[0]
        distances = np.empty((nq, k), dtype=np.float32)
        indices   = np.empty((nq, k), dtype=np.int64)
        index.search(                       # type: ignore[call-arg]
            nq,
            faiss.swig_ptr(xq),
            k,
            faiss.swig_ptr(distances),
            faiss.swig_ptr(indices),
        )
        return distances, indices


class FaceGalleryIndex:
    """
    FAISS inner-product index for cosine-similarity 1:N face identification.

    Example:
        index = FaceGalleryIndex(emb_dim=512)
        index.build(embeddings, patient_ids, names)
        index.save("/workspace/weights/face_gallery/patients.faiss")

        index = FaceGalleryIndex.load("/workspace/weights/face_gallery/patients.faiss")
        matches = index.search(query_embedding, k=1)
    """

    def __init__(self, emb_dim: int = 512) -> None:
        self.emb_dim:     int               = emb_dim
        self.index:       faiss.IndexFlatIP = faiss.IndexFlatIP(emb_dim)
        self.patient_ids: np.ndarray        = np.array([], dtype=object)
        self.names:       np.ndarray        = np.array([], dtype=object)
        self._built:      bool              = False

    # ── Building ──────────────────────────────────────────────────────────

    def build(
        self,
        embeddings:  np.ndarray,
        patient_ids: np.ndarray | list[str],
        names:       np.ndarray | list[str],
    ) -> None:
        """
        Build the FAISS index from a batch of enrollment embeddings.

        Args:
            embeddings:  Enrollment embeddings [N, emb_dim], float32.
            patient_ids: Patient identifier for each embedding [N].
            names:       Patient display name for each embedding [N].
        """
        patient_ids_arr = np.asarray(patient_ids, dtype=object)
        names_arr       = np.asarray(names,       dtype=object)

        assert embeddings.shape[1] == self.emb_dim, (
            f"Embedding dim mismatch: got {embeddings.shape[1]}, "
            f"expected {self.emb_dim}"
        )
        assert len(embeddings) == len(patient_ids_arr) == len(names_arr), \
            "All arrays must have the same length"

        xb = np.ascontiguousarray(embeddings, dtype=np.float32)
        faiss.normalize_L2(xb)

        self.index.reset()
        _faiss_add(self.index, xb)

        self.patient_ids = patient_ids_arr
        self.names       = names_arr
        self._built      = True

        print(
            f"[FaceGalleryIndex] Built: {self.index.ntotal} enrolled face(s) · "
            f"{len(np.unique(self.patient_ids))} patient(s)"
        )

    def add(self, embedding: np.ndarray, patient_id: str, name: str) -> None:
        """Enrol a single additional face without rebuilding the whole index."""
        xb = np.ascontiguousarray(embedding.reshape(1, -1), dtype=np.float32)
        assert xb.shape[1] == self.emb_dim, (
            f"Embedding dim mismatch: got {xb.shape[1]}, expected {self.emb_dim}"
        )
        faiss.normalize_L2(xb)
        _faiss_add(self.index, xb)

        self.patient_ids = np.append(self.patient_ids, patient_id)
        self.names       = np.append(self.names, name)
        self._built      = True

    # ── Search ────────────────────────────────────────────────────────────

    def search(self, query_embedding: np.ndarray, k: int = 1) -> list[FaceMatch]:
        """
        Find the k most similar enrolled faces for a single query embedding.

        Args:
            query_embedding: Shape [emb_dim] or [1, emb_dim], float32.
            k:               Number of results to return.

        Returns:
            List of FaceMatch ordered by cosine similarity (highest first).
        """
        if not self._built:
            raise RuntimeError(
                "Index has not been built. Call build()/add()/load() first."
            )

        q = np.ascontiguousarray(query_embedding, dtype=np.float32)
        if q.ndim == 1:
            q = q[np.newaxis, :]
        faiss.normalize_L2(q)

        k_clamped           = min(k, self.index.ntotal)
        distances, indices  = _faiss_search(self.index, q, k_clamped)

        results: list[FaceMatch] = []
        for rank, (idx, score) in enumerate(zip(indices[0], distances[0])):
            if idx == -1:                               # empty slot
                continue
            results.append(FaceMatch(
                rank       = rank,
                score      = float(score),
                patient_id = str(self.patient_ids[idx]),
                name       = str(self.names[idx]),
            ))
        return results

    # ── Persistence ───────────────────────────────────────────────────────

    def save(self, path: str | Path) -> None:
        """
        Save the FAISS index and metadata to disk.

        Writes two files:
          {path}           — FAISS binary index
          {path}.meta.pkl  — metadata arrays (patient_ids, names)
        """
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)

        faiss.write_index(self.index, str(path))

        meta = {
            "patient_ids": self.patient_ids,
            "names":       self.names,
            "emb_dim":     self.emb_dim,
        }
        with open(str(path) + ".meta.pkl", "wb") as f:
            pickle.dump(meta, f)

        print(f"[FaceGalleryIndex] Saved → {path}  ({self.index.ntotal} face(s))")

    @classmethod
    def load(cls, path: str | Path) -> "FaceGalleryIndex":
        """
        Load a previously saved FAISS index from disk.

        Returns:
            FaceGalleryIndex instance ready for search()/add().
        """
        path = Path(path)

        if not path.exists():
            raise FileNotFoundError(f"FAISS index not found: {path}")
        meta_path = Path(str(path) + ".meta.pkl")
        if not meta_path.exists():
            raise FileNotFoundError(f"FAISS metadata not found: {meta_path}")

        with open(meta_path, "rb") as f:
            meta = pickle.load(f)

        instance             = cls(emb_dim=meta["emb_dim"])
        instance.index       = faiss.read_index(str(path))
        instance.patient_ids = meta["patient_ids"]
        instance.names       = meta["names"]
        instance._built      = True

        print(
            f"[FaceGalleryIndex] Loaded ← {path}  "
            f"({instance.index.ntotal} face(s) · dim={instance.emb_dim})"
        )
        return instance

    # ── Info ──────────────────────────────────────────────────────────────

    def __repr__(self) -> str:
        status = (
            f"{self.index.ntotal} face(s) · {len(np.unique(self.patient_ids))} patient(s)"
            if self._built else "empty"
        )
        return f"FaceGalleryIndex(emb_dim={self.emb_dim}, {status})"
