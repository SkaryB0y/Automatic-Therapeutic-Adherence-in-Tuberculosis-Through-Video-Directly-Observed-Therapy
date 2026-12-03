"""
src/medication_classification/inference/embedder.py

Embedding model loader + FAISS gallery index + retrieval.

USAGE
─────────────────────────────────────────────────────────────────────────────
  from medication_classification.inference.embedder import Embedder

  emb = Embedder(
      model_name="mobilenetv4",
      gallery_csv="/workspace/data/.../retrieval/test/gallery_2shot.csv",
  )
  results = emb.retrieve(crop_bgr, top_k=5)
  # Each result: {"rank", "score", "ndc", "is_front", "image_path"}
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Dict, List, Literal, Optional

import cv2
import numpy as np
import pandas as pd
import torch
from torchvision import transforms

EmbedderName = Literal["efficientnetv2", "mobilenetv4", "swin"]

EMBEDDER_DEFAULTS: Dict[str, Dict] = {
    "efficientnetv2": {
        "weights":    Path("/workspace/weights/efficientnetv2/best.pt"),
        "input_size": 224,
        "emb_dim":    512,
    },
    "mobilenetv4": {
        "weights":    Path("/workspace/weights/mobilenetv4/best.pt"),
        "input_size": 224,
        "emb_dim":    512,
    },
    "swin": {
        "weights":    Path("/workspace/weights/swin/best.pt"),
        "input_size": 224,
        "emb_dim":    512,
    },
}

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD  = [0.229, 0.224, 0.225]


def _load_model(model_name: str, emb_dim: int, weights_path: Path, device: torch.device):
    if model_name == "efficientnetv2":
        from medication_classification.models.efficientnetv2 import EfficientNetV2Embedding
        model = EfficientNetV2Embedding(emb_dim=emb_dim, pretrained=False)
    elif model_name == "mobilenetv4":
        from medication_classification.models.mobilenetv4 import MobileNetV4Embedding
        model = MobileNetV4Embedding(emb_dim=emb_dim, pretrained=False)
    elif model_name == "swin":
        from medication_classification.models.swin import SwinEmbedding
        model = SwinEmbedding(emb_dim=emb_dim, pretrained=False)
    else:
        raise ValueError(f"Unknown embedding model: '{model_name}'")

    if not weights_path.exists():
        raise FileNotFoundError(f"Weights not found: {weights_path}")

    ckpt  = torch.load(weights_path, map_location=device)
    state = ckpt.get("model_state", ckpt)
    model.load_state_dict(state)
    model = model.to(device)
    model.eval()
    print(f"[Embedder] Loaded {model_name} from {weights_path}")
    return model


class Embedder:
    """
    Embedding model + FAISS gallery index for pill retrieval.

    Args:
        model_name:   "efficientnetv2", "mobilenetv4", or "swin".
        gallery_csv:  Path to gallery CSV.
        weights_path: Override default weights path.
        device:       "cuda" or "cpu".
        batch_size:   Gallery embedding batch size.
    """

    def __init__(
        self,
        model_name:   EmbedderName,
        gallery_csv:  str | Path,
        weights_path: str | Path | None = None,
        device:       str | torch.device = "cuda",
        batch_size:   int = 64,
    ) -> None:
        if model_name not in EMBEDDER_DEFAULTS:
            raise ValueError(f"Unknown model: '{model_name}'")

        defaults        = EMBEDDER_DEFAULTS[model_name]
        self.model_name = model_name
        self.input_size = defaults["input_size"]
        self.emb_dim    = defaults["emb_dim"]
        self.device     = torch.device(device)
        self.use_amp    = self.device.type == "cuda"

        wp = Path(weights_path) if weights_path else defaults["weights"]
        self._model = _load_model(model_name, self.emb_dim, wp, self.device)

        self._transform = transforms.Compose([
            transforms.ToPILImage(),
            transforms.Resize((self.input_size, self.input_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ])

        self._gallery_df:   Optional[pd.DataFrame] = None
        self._is_front_map: Dict[str, bool]         = {}
        self._faiss_index:  Optional["FaissIndex"]  = None

        self._build_gallery(Path(gallery_csv), batch_size)

    def _build_gallery(self, gallery_csv: Path, batch_size: int) -> None:
        """
        Load (or build + cache) the FAISS gallery index for `gallery_csv`.

        Uses the same FaissIndex wrapper as retrieval/build_index.py — a
        cached index is looked up next to the gallery CSV as
        "{csv_stem}.{model_name}.faiss" before re-embedding, so repeated
        service restarts against the same gallery don't re-run the model
        over every gallery image every time.
        """
        from medication_classification.datasets.epillid.epilldataset import (
            build_retrieval_dataloader,
        )
        from medication_classification.retrieval.faiss_index import FaissIndex

        if not gallery_csv.exists():
            raise FileNotFoundError(f"Gallery CSV not found: {gallery_csv}")

        self._gallery_df = pd.read_csv(gallery_csv)
        front_col = self._gallery_df.get("is_front")
        self._is_front_map = (
            dict(zip(self._gallery_df["image_path"], front_col.astype(bool)))
            if front_col is not None else {}
        )

        cache_path = gallery_csv.with_name(f"{gallery_csv.stem}.{self.model_name}.faiss")
        if cache_path.exists() and Path(f"{cache_path}.meta.pkl").exists():
            self._faiss_index = FaissIndex.load(cache_path)
            return

        loader = build_retrieval_dataloader(
            csv_path    = gallery_csv,
            batch_size  = batch_size,
            num_workers = 0,
            input_size  = self.input_size,
            pin_memory  = False,
        )

        t0 = time.time()
        all_embs, all_labels = [], []

        with torch.no_grad():
            for batch in loader:
                imgs   = batch[0].to(self.device)
                labels = batch[1]
                with torch.cuda.amp.autocast(enabled=self.use_amp):
                    embs = self._model(imgs)
                all_embs.append(embs.cpu().float())
                all_labels.append(
                    labels if isinstance(labels, torch.Tensor)
                    else torch.tensor(labels)
                )

        gallery_embs   = torch.cat(all_embs,   0).numpy()
        gallery_labels = torch.cat(all_labels, 0).numpy()

        self._faiss_index = FaissIndex(emb_dim=self.emb_dim)
        self._faiss_index.build(
            embeddings  = gallery_embs,
            labels      = gallery_labels,
            class_ids   = self._gallery_df["class_id"].astype(str).to_numpy(),
            image_paths = self._gallery_df["image_path"].astype(str).to_numpy(),
        )
        self._faiss_index.save(cache_path)

        print(f"[Embedder] Gallery built and cached in {time.time()-t0:.1f}s -> {cache_path}")

    def embed_crop(self, crop_bgr: np.ndarray) -> torch.Tensor:
        """Embed a single BGR crop. Returns L2-normalised [D] tensor."""
        rgb    = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB)
        tensor = torch.as_tensor(self._transform(rgb)).unsqueeze(0).to(self.device)
        with torch.no_grad():
            with torch.cuda.amp.autocast(enabled=self.use_amp):
                emb = self._model(tensor)
        return emb.squeeze(0).cpu().float()

    def retrieve(self, crop_bgr: np.ndarray, top_k: int = 5) -> List[Dict]:
        """
        Embed a crop and retrieve top-K gallery matches.

        Returns list of dicts:
            {
                "rank":       int,
                "score":      float,   cosine similarity [0, 1]
                "ndc":        str,     NDC code e.g. "00002-3229"
                "is_front":   bool,    True = front face of pill
                "image_path": str,     relative path to NIH reference image
            }

        The NDC code uniquely identifies the pill and can be used to look up
        the pill name, manufacturer, shape, colour, and imprint in the FDA
        NDC database at: https://ndclist.com or via the OpenFDA API.
        """
        assert self._faiss_index is not None

        emb_np = self.embed_crop(crop_bgr).numpy()

        results = []
        for m in self._faiss_index.search(emb_np, k=top_k):
            results.append({
                "rank":       m.rank,
                "score":      m.score,
                "ndc":        m.class_id,
                "is_front":   self._is_front_map.get(m.image_path, False),
                "image_path": m.image_path,
            })
        return results

    def metadata(self) -> Dict:
        gallery_size    = self._faiss_index.index.ntotal if self._faiss_index else 0
        gallery_classes = (
            int(np.unique(self._faiss_index.labels).shape[0])
            if self._faiss_index is not None else 0
        )
        return {
            "model_name":      self.model_name,
            "emb_dim":         self.emb_dim,
            "input_size":      self.input_size,
            "gallery_size":    gallery_size,
            "gallery_classes": gallery_classes,
        }