"""
src/medication_classification/retrieval/build_index.py

WHAT THIS FILE DOES
─────────────────────────────────────────────────────────────────────────────
Builds and saves a FAISS gallery index from a trained embedding model.

Run this after training completes to produce the index file used by the
embedding_service FastAPI endpoint at inference time.

FIX — ArrayLike type errors
─────────────────────────────────────────────────────────────────────────────
The previous version passed df["class_id"].values and
df["image_path"].values directly to FaissIndex.build(). pandas .values
returns ArrayLike, which Pylance widens to include ExtensionArray —
not assignable to ndarray.

Fix: explicitly cast via np.asarray() before passing to build_gallery_index
and into FaissIndex.build(). np.asarray() is a no-op if the input is
already a contiguous ndarray, and converts Series.values correctly.

FILE PATH
─────────────────────────────────────────────────────────────────────────────
  src/medication_classification/retrieval/build_index.py
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from medication_classification.retrieval.embedder import embed_dataset
from medication_classification.retrieval.faiss_index import FaissIndex
from medication_classification.retrieval.evaluate import evaluate_retrieval
from medication_classification.datasets.epillid.epilldataset import (
    build_retrieval_dataloader,
    INPUT_SIZE,
)


# ─────────────────────────────────────────────────────────────────────────────
# Paths
# ─────────────────────────────────────────────────────────────────────────────

DATA_ROOT     = Path("/workspace/data/medication_classification/classification/ePillID_data")
WEIGHTS_DIR   = Path("/workspace/weights")
RETRIEVAL_DIR = DATA_ROOT / "retrieval"

# Input resolutions must match training — one entry per model
INPUT_SIZES: dict[str, int] = {
    "efficientnetv2": 300,
    "mobilenetv4":    256,
    "swin":           224,
}


# ─────────────────────────────────────────────────────────────────────────────
# Model loader
# ─────────────────────────────────────────────────────────────────────────────

def load_model(
    model_name:   str,
    weights_path: Path,
    emb_dim:      int,
    device:       torch.device,
) -> torch.nn.Module:
    """
    Load a trained embedding model from a Trainer checkpoint or state dict.

    Trainer checkpoints contain a "model_state" key alongside optimiser
    and scheduler state. Plain state dicts (from torch.save(model.state_dict()))
    are detected by the absence of that key.
    """
    if model_name == "efficientnetv2":
        from medication_classification.models.efficientnetv2 import EfficientNetV2Embedding
        model = EfficientNetV2Embedding(emb_dim=emb_dim, pretrained=False)
    #elif model_name == "mobilenetv4":
    #    from medication_classification.models.mobilenetv4 import MobileNetV4Embedding  # type: ignore[import]
    #    model = MobileNetV4Embedding(emb_dim=emb_dim, pretrained=False)
    #elif model_name == "swin":
    #    from medication_classification.models.swin import SwinEmbedding  # type: ignore[import]
    #    model = SwinEmbedding(emb_dim=emb_dim, pretrained=False)
    else:
        raise ValueError(
            f"Unknown model: '{model_name}'. "
            f"Supported: {list(INPUT_SIZES.keys())}"
        )

    ckpt = torch.load(weights_path, map_location=device)
    if isinstance(ckpt, dict) and "model_state" in ckpt:
        state = ckpt["model_state"]
        print(f"  Loaded Trainer checkpoint from epoch {ckpt.get('epoch', '?')}")
    else:
        state = ckpt
        print(f"  Loaded plain state dict")

    model.load_state_dict(state)
    model = model.to(device)
    model.eval()
    return model


# ─────────────────────────────────────────────────────────────────────────────
# Index builder
# ─────────────────────────────────────────────────────────────────────────────

def build_gallery_index(
    model:       torch.nn.Module,
    gallery_csv: Path,
    output_path: Path,
    device:      torch.device,
    emb_dim:     int = 512,
    input_size:  int = INPUT_SIZE,
    num_workers: int = 4,
) -> FaissIndex:
    """
    Embed all gallery images and build a FAISS index.

    FIX — ArrayLike type error:
      df["class_id"].values and df["image_path"].values return ArrayLike.
      Wrapping in np.asarray(..., dtype=object) produces an ndarray[Any, dtype[object]]
      which satisfies the np.ndarray | list[str] signature of FaissIndex.build().

    Args:
        model:       Trained embedding model.
        gallery_csv: Path to a gallery CSV.
        output_path: Where to save the FAISS index.
        device:      torch.device.
        emb_dim:     Embedding dimension.
        input_size:  Input resolution — must match training.
        num_workers: DataLoader workers.

    Returns:
        Built FaissIndex.
    """
    print(f"\nBuilding index: {gallery_csv.name}")

    df = pd.read_csv(gallery_csv)
    print(f"  Gallery images:  {len(df)}")
    print(f"  Gallery classes: {df['class_id'].nunique()}")

    loader = build_retrieval_dataloader(
        csv_path    = gallery_csv,
        batch_size  = 64,
        num_workers = num_workers,
        input_size  = input_size,
        pin_memory  = True,
    )

    print(f"  Embedding {len(df)} images...")
    embeddings, retrieval_labels = embed_dataset(
        model, loader, device, use_amp=True, verbose=True
    )

    # FIX: explicitly convert pandas column values to numpy arrays.
    # df[col].values returns ArrayLike (includes ExtensionArray).
    # np.asarray ensures a concrete ndarray that satisfies the type checker.
    class_ids   = np.asarray(df["class_id"].values,   dtype=object)
    image_paths = np.asarray(df["image_path"].values, dtype=object)

    index = FaissIndex(emb_dim=emb_dim)
    index.build(
        embeddings  = embeddings,
        labels      = retrieval_labels,
        class_ids   = class_ids,
        image_paths = image_paths,
    )
    index.save(output_path)

    return index


# ─────────────────────────────────────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────────────────────────────────────

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build FAISS gallery index from a trained embedding model"
    )
    parser.add_argument(
        "--model", type=str, required=True,
        choices=list(INPUT_SIZES.keys()),
    )
    parser.add_argument(
        "--weights", type=str, required=True,
        help="Path to best.pt or epoch_NNN.pt checkpoint",
    )
    parser.add_argument(
        "--split", type=str, default="val",
        choices=["val", "test"],
    )
    parser.add_argument("--emb_dim",     type=int,  default=512)
    parser.add_argument("--num_workers", type=int,  default=4)
    parser.add_argument(
        "--evaluate", action="store_true",
        help="Run Recall@K evaluation after building the index",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    weights_path = Path(args.weights)
    if not weights_path.exists():
        print(f"❌ Weights not found: {weights_path}")
        sys.exit(1)

    device     = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    split_dir  = RETRIEVAL_DIR / args.split
    out_dir    = WEIGHTS_DIR / args.model
    input_size = INPUT_SIZES[args.model]

    print(f"\n{'='*60}")
    print(f"Build FAISS index — {args.model} / {args.split}")
    print(f"{'='*60}")
    print(f"  Weights:    {weights_path}")
    print(f"  Split dir:  {split_dir}")
    print(f"  Output dir: {out_dir}")
    print(f"  Device:     {device}")

    print(f"\nLoading model: {args.model}")
    model = load_model(args.model, weights_path, args.emb_dim, device)

    # Build one index per gallery variant
    gallery_variants = ["1shot", "2shot", "full"]
    built_indexes: dict[str, FaissIndex] = {}

    for variant in gallery_variants:
        gallery_csv = split_dir / f"gallery_{variant}.csv"
        if not gallery_csv.exists():
            print(f"\nSkipping {variant} — not found: {gallery_csv}")
            continue

        output_path = out_dir / f"gallery_{variant}.faiss"
        idx = build_gallery_index(
            model        = model,
            gallery_csv  = gallery_csv,
            output_path  = output_path,
            device       = device,
            emb_dim      = args.emb_dim,
            input_size   = input_size,
            num_workers  = args.num_workers,
        )
        built_indexes[variant] = idx

    # Optional Recall@K evaluation using 2-shot gallery
    if args.evaluate and "2shot" in built_indexes:
        print(f"\n{'='*60}")
        print(f"Retrieval Evaluation — {args.split} / gallery_2shot")
        print(f"{'='*60}")

        gallery_loader = build_retrieval_dataloader(
            split_dir / "gallery_2shot.csv",
            batch_size=64, num_workers=args.num_workers, input_size=input_size,
        )
        query_loader = build_retrieval_dataloader(
            split_dir / "query.csv",
            batch_size=64, num_workers=args.num_workers, input_size=input_size,
        )

        result = evaluate_retrieval(
            model             = model,
            gallery_loader    = gallery_loader,
            query_loader      = query_loader,
            device            = device,
            model_name        = args.model,
            gallery_name      = "gallery_2shot",
            split             = args.split,
            compute_per_class = True,
        )
        result.print_summary()
        result.save_csv(out_dir / f"eval_{args.split}.csv")

    print(f"\n✔ Done — indexes saved to {out_dir}")


if __name__ == "__main__":
    main()