"""
src/medication_classification/retrieval/faiss_index.py

WHAT THIS FILE DOES
─────────────────────────────────────────────────────────────────────────────
Wraps a FAISS flat inner-product index for pill retrieval.

For L2-normalised embeddings (which the model guarantees):
  inner product == cosine similarity

IndexFlatIP gives exact cosine nearest-neighbour search.
For EPillID gallery sizes (< 30,000) exact search is fast enough
that approximate methods (IVF, HNSW) are unnecessary.

FAISS-CPU vs FAISS-GPU
─────────────────────────────────────────────────────────────────────────────
faiss-gpu does exist (pip install faiss-gpu) but requires a CUDA-compiled
build that matches your CUDA version. faiss-cpu works on both CPU and GPU
hosts and is simpler to install — for gallery sizes under 30,000 images
the CPU version is fast enough (< 1ms per query).

FIX — faiss-cpu stub signature mismatch
─────────────────────────────────────────────────────────────────────────────
faiss-cpu ships stubs that expose the raw C++ interface:
  index.add(n, x)                              — requires explicit n
  index.search(n, x, k, distances, labels)     — requires pre-allocated output

The Python wrapper (faiss.swigfaiss) provides numpy-friendly overloads:
  index.add(x)                                 — n inferred from x.shape[0]
  index.search(x, k) -> (distances, indices)   — allocates output internally

Pylance resolves to the C++ stubs and flags the numpy calls as missing
arguments. Fix: use the C++ style explicitly — pass n, pre-allocate
distances and labels arrays, call index.search() with all arguments.
This satisfies both the stubs and the runtime.

FILE PATH
─────────────────────────────────────────────────────────────────────────────
  src/medication_classification/retrieval/faiss_index.py
"""

from __future__ import annotations

import pickle
from dataclasses import dataclass
from pathlib import Path

import faiss
import numpy as np


# ─────────────────────────────────────────────────────────────────────────────
# Result container
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class SearchResult:
    """
    Single result from a gallery search.

    Attributes:
        rank:       Position in the result list (0 = most similar).
        score:      Cosine similarity in [-1, 1]. Higher = more similar.
        label:      Integer retrieval label of the matched gallery image.
        class_id:   NDC class_id string of the matched gallery image.
        image_path: Relative path to the matched gallery image.
    """
    rank:       int
    score:      float
    label:      int
    class_id:   str
    image_path: str


# ─────────────────────────────────────────────────────────────────────────────
# Helpers — C++-style FAISS calls that satisfy the stubs
# ─────────────────────────────────────────────────────────────────────────────

def _faiss_add(index: faiss.IndexFlatIP, xb: np.ndarray) -> None:
    """
    Add vectors to a FAISS index.

    faiss-cpu's Python API differs across versions/builds: some expose the
    numpy-friendly overload add(x); others (the stubs this file was
    originally written against) expose only the raw SWIG signature
    add(n, x). Try the modern call first and fall back to the legacy one
    so this works unmodified regardless of which faiss-cpu build a given
    container has installed.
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
        pass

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


# ─────────────────────────────────────────────────────────────────────────────
# FAISS index wrapper
# ─────────────────────────────────────────────────────────────────────────────

class FaissIndex:
    """
    FAISS inner-product index for cosine similarity retrieval.

    Args:
        emb_dim: Embedding dimension. Must match the model output (default 512).

    Example:
        # Build and save
        index = FaissIndex(emb_dim=512)
        index.build(embeddings, labels, class_ids, image_paths)
        index.save("/workspace/weights/efficientnetv2/gallery.faiss")

        # Load and search
        index = FaissIndex.load("/workspace/weights/efficientnetv2/gallery.faiss")
        results = index.search(query_embedding, k=5)
    """

    def __init__(self, emb_dim: int = 512) -> None:
        self.emb_dim:     int          = emb_dim
        self.index:       faiss.IndexFlatIP = faiss.IndexFlatIP(emb_dim)
        self.labels:      np.ndarray   = np.array([], dtype=np.int64)
        self.class_ids:   np.ndarray   = np.array([], dtype=object)
        self.image_paths: np.ndarray   = np.array([], dtype=object)
        self._built:      bool         = False

    # ── Building ──────────────────────────────────────────────────────────

    def build(
        self,
        embeddings:  np.ndarray,
        labels:      np.ndarray,
        class_ids:   np.ndarray | list[str],
        image_paths: np.ndarray | list[str],
    ) -> None:
        """
        Build the FAISS index from a batch of gallery embeddings.

        Args:
            embeddings:  Gallery embeddings [N, emb_dim], float32, L2-normalised.
            labels:      Integer retrieval labels [N], int64.
            class_ids:   NDC class_id string for each gallery image [N].
            image_paths: Relative image path for each gallery image [N].
        """
        class_ids_arr   = np.asarray(class_ids,   dtype=object)
        image_paths_arr = np.asarray(image_paths, dtype=object)

        assert embeddings.shape[1] == self.emb_dim, (
            f"Embedding dim mismatch: got {embeddings.shape[1]}, "
            f"expected {self.emb_dim}"
        )
        assert (
            len(embeddings)
            == len(labels)
            == len(class_ids_arr)
            == len(image_paths_arr)
        ), "All arrays must have the same length"

        # Must be contiguous float32 for FAISS swig_ptr
        xb = np.ascontiguousarray(embeddings, dtype=np.float32)
        faiss.normalize_L2(xb)

        self.index.reset()
        _faiss_add(self.index, xb)

        self.labels      = labels.astype(np.int64)
        self.class_ids   = class_ids_arr
        self.image_paths = image_paths_arr
        self._built      = True

        print(
            f"[FaissIndex] Built: {self.index.ntotal} vectors · "
            f"dim={self.emb_dim} · "
            f"{len(np.unique(labels))} classes"
        )

    # ── Search ────────────────────────────────────────────────────────────

    def search(
        self,
        query_embedding: np.ndarray,
        k: int = 5,
    ) -> list[SearchResult]:
        """
        Find the k most similar gallery images for a single query embedding.

        Args:
            query_embedding: Shape [emb_dim] or [1, emb_dim], float32.
            k:               Number of results to return.

        Returns:
            List of SearchResult ordered by cosine similarity (highest first).
        """
        if not self._built:
            raise RuntimeError(
                "Index has not been built. Call build() or load() first."
            )

        q = np.ascontiguousarray(query_embedding, dtype=np.float32)
        if q.ndim == 1:
            q = q[np.newaxis, :]                        # [1, emb_dim]
        faiss.normalize_L2(q)

        k_clamped         = min(k, self.index.ntotal)
        distances, indices = _faiss_search(self.index, q, k_clamped)

        results: list[SearchResult] = []
        for rank, (idx, score) in enumerate(zip(indices[0], distances[0])):
            if idx == -1:                               # empty slot
                continue
            results.append(SearchResult(
                rank       = rank,
                score      = float(score),
                label      = int(self.labels[idx]),
                class_id   = str(self.class_ids[idx]),
                image_path = str(self.image_paths[idx]),
            ))
        return results

    def search_batch(
        self,
        query_embeddings: np.ndarray,
        k: int = 5,
    ) -> list[list[SearchResult]]:
        """
        Search for k nearest neighbours for a batch of query embeddings.

        More efficient than calling search() N times — single FAISS call.

        Args:
            query_embeddings: Shape [N, emb_dim], float32.
            k:                Number of results per query.

        Returns:
            List of length N, each element is a list of SearchResult.
        """
        if not self._built:
            raise RuntimeError("Index not built. Call build() or load() first.")

        q = np.ascontiguousarray(query_embeddings, dtype=np.float32)
        faiss.normalize_L2(q)

        k_clamped         = min(k, self.index.ntotal)
        distances, indices = _faiss_search(self.index, q, k_clamped)

        all_results: list[list[SearchResult]] = []
        for row_dist, row_idx in zip(distances, indices):
            row: list[SearchResult] = []
            for rank, (idx, score) in enumerate(zip(row_idx, row_dist)):
                if idx == -1:
                    continue
                row.append(SearchResult(
                    rank       = rank,
                    score      = float(score),
                    label      = int(self.labels[idx]),
                    class_id   = str(self.class_ids[idx]),
                    image_path = str(self.image_paths[idx]),
                ))
            all_results.append(row)
        return all_results

    # ── Persistence ───────────────────────────────────────────────────────

    def save(self, path: str | Path) -> None:
        """
        Save the FAISS index and metadata to disk.

        Writes two files:
          {path}           — FAISS binary index
          {path}.meta.pkl  — metadata arrays (labels, class_ids, paths)
        """
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)

        faiss.write_index(self.index, str(path))

        meta = {
            "labels":      self.labels,
            "class_ids":   self.class_ids,
            "image_paths": self.image_paths,
            "emb_dim":     self.emb_dim,
        }
        with open(str(path) + ".meta.pkl", "wb") as f:
            pickle.dump(meta, f)

        print(f"[FaissIndex] Saved → {path}  ({self.index.ntotal} vectors)")

    @classmethod
    def load(cls, path: str | Path) -> "FaissIndex":
        """
        Load a previously saved FAISS index from disk.

        Returns:
            FaissIndex instance ready for search().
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
        instance.labels      = meta["labels"]
        instance.class_ids   = meta["class_ids"]
        instance.image_paths = meta["image_paths"]
        instance._built      = True

        print(
            f"[FaissIndex] Loaded ← {path}  "
            f"({instance.index.ntotal} vectors · dim={instance.emb_dim})"
        )
        return instance

    # ── Info ──────────────────────────────────────────────────────────────

    def __repr__(self) -> str:
        status = (
            f"{self.index.ntotal} vectors · {len(np.unique(self.labels))} classes"
            if self._built else "empty"
        )
        return f"FaissIndex(emb_dim={self.emb_dim}, {status})"