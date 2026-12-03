"""
src/medication_classification/retrieval/embedder.py

WHAT THIS FILE DOES
─────────────────────────────────────────────────────────────────────────────
Provides the Embedder class — a thin inference wrapper around any
embedding model that handles:

  - Batched inference via DataLoader (not row-by-row)
  - Correct ImageNet normalisation (was missing in previous version)
  - AMP (automatic mixed precision) for faster GPU inference
  - Progress reporting for large galleries

FIX — unsqueeze type error
─────────────────────────────────────────────────────────────────────────────
The previous version called transform(image_rgb).unsqueeze(0).

torchvision transforms are typed to return PIL.Image | Any, which Pylance
resolves to Mat / NumPyArrayNumeric when the input is a numpy array from
cv2. Neither of those has an unsqueeze() method so Pylance raises
reportAttributeAccessIssue.

Fix: explicitly cast the transform output to torch.Tensor before calling
unsqueeze(). At runtime the output of a transform ending in ToTensor()
is always a Tensor — the cast is purely for the type checker.

FILE PATH
─────────────────────────────────────────────────────────────────────────────
  src/medication_classification/retrieval/embedder.py
"""

from __future__ import annotations

import cv2
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from medication_classification.datasets.epillid.epilldataset import (
    get_val_transform,
    INPUT_SIZE,
)


# ─────────────────────────────────────────────────────────────────────────────
# Batched embedding — primary interface for evaluation
# ─────────────────────────────────────────────────────────────────────────────

@torch.no_grad()
def embed_dataset(
    model:   nn.Module,
    loader:  DataLoader,
    device:  torch.device,
    use_amp: bool = True,
    verbose: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Embed all images in a DataLoader and return (embeddings, labels).

    Works with both EPillDataset (returns img, label) and
    EPillRetrievalDataset (returns img, label, path) — the path
    element is silently ignored if present.

    Args:
        model:    Embedding model. Set to eval() mode internally.
        loader:   DataLoader over a gallery or query CSV.
                  Must use get_val_transform() — never the training
                  transform — to ensure stable embeddings.
        device:   CUDA or CPU device.
        use_amp:  Use AMP for faster inference. Default True.
        verbose:  Print batch progress. Default False.

    Returns:
        embeddings: float32 numpy array, shape [N, emb_dim].
        labels:     int64  numpy array,  shape [N].
    """
    model.eval()

    all_embs:   list[torch.Tensor] = []
    all_labels: list[torch.Tensor] = []
    n_batches = len(loader)

    for i, batch in enumerate(loader):
        # EPillRetrievalDataset returns (img, label, path)
        # EPillDataset         returns (img, label)
        imgs   = batch[0].to(device, non_blocking=True)
        labels = batch[1]

        with torch.cuda.amp.autocast(enabled=use_amp and device.type == "cuda"):
            embs = model(imgs)          # [B, emb_dim] — already L2-normalised

        all_embs.append(embs.cpu().float())
        all_labels.append(
            labels if isinstance(labels, torch.Tensor)
            else torch.tensor(labels, dtype=torch.long)
        )

        if verbose and (i + 1) % 10 == 0:
            print(f"  Embedded batch {i+1}/{n_batches}")

    embeddings = torch.cat(all_embs,   dim=0).numpy()
    labels_arr = torch.cat(all_labels, dim=0).numpy()

    return embeddings, labels_arr


# ─────────────────────────────────────────────────────────────────────────────
# Single-image inference — for the FastAPI embedding service
# ─────────────────────────────────────────────────────────────────────────────

@torch.no_grad()
def embed_single_image(
    model:      nn.Module,
    image_bgr:  np.ndarray,
    device:     torch.device,
    input_size: int  = INPUT_SIZE,
    use_amp:    bool = True,
) -> np.ndarray:
    """
    Embed a single BGR image and return a 1D embedding vector.

    FIX — unsqueeze type error:
      transform(image_rgb) is typed as returning Any by torchvision stubs.
      Pylance resolves this to Mat | NumPyArrayNumeric given a numpy input,
      neither of which has unsqueeze(). The fix is to cast the output to
      torch.Tensor explicitly before calling unsqueeze(). At runtime the
      output of a transform pipeline ending with ToTensor() + Normalize()
      is always a Tensor — the cast is purely for static analysis.

    Args:
        model:      Embedding model in eval mode.
        image_bgr:  BGR image from cv2.imread() or detection crop.
                    Shape [H, W, 3], uint8, values in [0, 255].
        device:     CUDA or CPU device.
        input_size: Resize target. Must match training input size.
        use_amp:    Use AMP. Default True (ignored on CPU).

    Returns:
        L2-normalised embedding vector, shape [emb_dim], float32 numpy.
    """
    model.eval()

    # BGR → RGB (cv2 loads BGR, torchvision transforms expect RGB)
    image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)

    # Apply the same deterministic transform used during val/test
    transform = get_val_transform(input_size)

    # FIX: cast to Tensor explicitly so .unsqueeze() resolves correctly
    # for Pylance. At runtime transform() always returns a Tensor here
    # because the pipeline ends with ToTensor() + Normalize().
    tensor: torch.Tensor = torch.as_tensor(transform(image_rgb))
    tensor = tensor.unsqueeze(0).to(device)     # [1, 3, H, W]

    with torch.cuda.amp.autocast(enabled=use_amp and device.type == "cuda"):
        emb = model(tensor)                     # [1, emb_dim]

    return emb.squeeze(0).cpu().float().numpy() # [emb_dim]


# ─────────────────────────────────────────────────────────────────────────────
# Embedder class — stateful wrapper for the FastAPI service
# ─────────────────────────────────────────────────────────────────────────────

class Embedder:
    """
    Stateful inference wrapper for use in the FastAPI embedding service.

    Holds the model and device as instance state so the service can call
    embed() on every request without re-loading weights each time.

    For batch evaluation (training loop, build_index) prefer the standalone
    embed_dataset() function — it is more efficient.

    Args:
        model:      Loaded embedding model (weights already applied).
        device:     CUDA or CPU device string or torch.device.
        input_size: Resize target matching the training input size.

    Example (in embedding_main.py):
        model = EfficientNetV2Embedding(emb_dim=512, pretrained=False)
        model.load_state_dict(torch.load(weights_path))
        embedder = Embedder(model, device="cuda")

        # Per-request:
        img = cv2.imread(uploaded_image_path)
        emb = embedder.embed(img)
    """

    def __init__(
        self,
        model:      nn.Module,
        device:     str | torch.device = "cuda",
        input_size: int = INPUT_SIZE,
    ) -> None:
        self.device     = torch.device(device)
        self.input_size = input_size
        self.model      = model.to(self.device)
        self.model.eval()

        # Pre-build transform once — avoid rebuilding on every request
        self.transform = get_val_transform(input_size)

    def embed(self, image_bgr: np.ndarray) -> np.ndarray:
        """
        Embed a single BGR image.

        Args:
            image_bgr: BGR image, shape [H, W, 3], uint8.

        Returns:
            L2-normalised embedding, shape [emb_dim], float32.
        """
        return embed_single_image(
            self.model, image_bgr, self.device,
            self.input_size, use_amp=True,
        )

    def embed_batch(
        self,
        loader:  DataLoader,
        verbose: bool = False,
    ) -> tuple[np.ndarray, np.ndarray]:
        """
        Embed all images in a DataLoader.

        Returns:
            (embeddings [N, emb_dim] float32, labels [N] int64)
        """
        return embed_dataset(
            self.model, loader, self.device, verbose=verbose
        )