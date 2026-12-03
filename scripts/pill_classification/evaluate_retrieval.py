"""
scripts/evaluate_retrieval.py

Evaluates all three embedding models on the EPillID held-out test split.
This is the main thesis result table — 20% of classes never seen during training.

Results: 3 models x 3 gallery variants x R@1/R@5/R@10
Saves:   results/retrieval_test_results.csv
         results/retrieval_test_results.txt  (formatted table)

Run:
    python scripts/evaluate_retrieval.py

    # Override paths if needed
    python scripts/evaluate_retrieval.py --weights_root weights --data_root data/medication_classification/classification/ePillID_data
"""

import argparse
import sys
import time
from pathlib import Path
from datetime import datetime

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

# ── Paths ──────────────────────────────────────────────────────────────────
ROOT        = Path(__file__).resolve().parent.parent
SRC         = ROOT / "src"
sys.path.insert(0, str(SRC))

from medication_classification.models.efficientnetv2 import EfficientNetV2Embedding
from medication_classification.models.mobilenetv4   import MobileNetV4Embedding
from medication_classification.models.swin          import SwinEmbedding
from medication_classification.datasets.epillid.epilldataset import (
    build_retrieval_dataloader,
)

# ── Constants ──────────────────────────────────────────────────────────────
MODELS = {
    "EfficientNetV2-S":   {
        "cls":        EfficientNetV2Embedding,
        "weights":    "efficientnetv2/best.pt",
        "input_size": 224,
        "emb_dim":    512,
    },
    "MobileNetV4-Conv-M": {
        "cls":        MobileNetV4Embedding,
        "weights":    "mobilenetv4/best.pt",
        "input_size": 224,
        "emb_dim":    512,
    },
    "Swin-Small":         {
        "cls":        SwinEmbedding,
        "weights":    "swin/best.pt",
        "input_size": 224,
        "emb_dim":    512,
    },
}

GALLERY_VARIANTS = ["1shot", "2shot", "full"]
KS = [1, 5, 10]


# ── Model loading ──────────────────────────────────────────────────────────

def load_model(name: str, cfg: dict, weights_root: Path, device: torch.device):
    """Load a trained embedding model from best.pt checkpoint."""
    weights_path = weights_root / cfg["weights"]
    if not weights_path.exists():
        raise FileNotFoundError(f"Weights not found: {weights_path}")

    model = cfg["cls"](emb_dim=cfg["emb_dim"], pretrained=False)

    ckpt = torch.load(weights_path, map_location=device)
    state = ckpt["model_state"] if isinstance(ckpt, dict) and "model_state" in ckpt else ckpt
    model.load_state_dict(state)
    model = model.to(device)
    model.eval()

    print(f"  Loaded {name} from {weights_path}")
    return model


# ── Embedding ──────────────────────────────────────────────────────────────

@torch.no_grad()
def embed(model, loader, device, use_amp=True):
    """Embed all images in a DataLoader. Returns (embeddings [N,D], labels [N])."""
    all_embs, all_labels = [], []
    for batch in loader:
        imgs   = batch[0].to(device, non_blocking=True)
        labels = batch[1]
        with torch.cuda.amp.autocast(enabled=use_amp and device.type == "cuda"):
            embs = model(imgs)
        all_embs.append(embs.cpu().float())
        all_labels.append(
            labels if isinstance(labels, torch.Tensor) else torch.tensor(labels)
        )
    return torch.cat(all_embs, 0), torch.cat(all_labels, 0)


# ── Retrieval metrics ──────────────────────────────────────────────────────

def recall_at_k(query_embs, gallery_embs, query_labels, gallery_labels, k):
    sim       = torch.matmul(query_embs, gallery_embs.T)
    top_idx   = sim.topk(min(k, sim.shape[1]), dim=1).indices
    retrieved = gallery_labels[top_idx]
    correct   = (retrieved == query_labels.unsqueeze(1)).any(dim=1)
    return correct.float().mean().item()


# ── Main ───────────────────────────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--weights_root", default="weights")
    p.add_argument("--data_root",    default="data/medication_classification/classification/ePillID_data")
    p.add_argument("--output_dir",   default="results")
    p.add_argument("--batch_size",   type=int, default=64)
    p.add_argument("--num_workers",  type=int, default=4)
    return p.parse_args()


def main():
    args        = parse_args()
    weights_root = Path(args.weights_root)
    retrieval_dir = Path(args.data_root) / "retrieval" / "test"
    output_dir   = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\nDevice: {device}")
    print(f"Test retrieval dir: {retrieval_dir}")

    # Verify test split exists
    query_csv = retrieval_dir / "query.csv"
    if not query_csv.exists():
        print(f"Test query CSV not found: {query_csv}")
        sys.exit(1)

    query_df = pd.read_csv(query_csv)
    print(f"Test queries: {len(query_df)} images, "
          f"{query_df['class_id'].nunique()} classes\n")

    rows = []

    for model_name, cfg in MODELS.items():
        print(f"\n{'='*60}")
        print(f"  {model_name}")
        print(f"{'='*60}")

        try:
            model = load_model(model_name, cfg, weights_root, device)
        except FileNotFoundError as e:
            print(f"  SKIP: {e}")
            continue

        input_size = cfg["input_size"]

        # Build query loader once — reused for all gallery variants
        query_loader = build_retrieval_dataloader(
            csv_path    = query_csv,
            batch_size  = args.batch_size,
            num_workers = args.num_workers,
            input_size  = input_size,
            pin_memory  = False,
        )

        t0 = time.time()
        query_embs, query_labels = embed(model, query_loader, device)
        embed_time = time.time() - t0
        print(f"  Embedded {len(query_labels)} queries in {embed_time:.1f}s "
              f"({embed_time/len(query_labels)*1000:.1f}ms/image)")

        for variant in GALLERY_VARIANTS:
            gallery_csv = retrieval_dir / f"gallery_{variant}.csv"
            if not gallery_csv.exists():
                print(f"  Gallery {variant}: not found — skipping")
                continue

            gallery_df = pd.read_csv(gallery_csv)
            gallery_loader = build_retrieval_dataloader(
                csv_path    = gallery_csv,
                batch_size  = args.batch_size,
                num_workers = args.num_workers,
                input_size  = input_size,
                pin_memory  = False,
            )

            gallery_embs, gallery_labels = embed(model, gallery_loader, device)

            row = {
                "model":         model_name,
                "gallery":       variant,
                "n_query":       len(query_labels),
                "n_gallery":     len(gallery_labels),
                "n_classes":     int(query_labels.unique().shape[0]),
            }
            for k in KS:
                r = recall_at_k(query_embs, gallery_embs,
                                query_labels, gallery_labels, k)
                row[f"R@{k}"] = round(r, 6)
                print(f"  [{variant:6s}] R@{k} = {r:.4f} ({r*100:.2f}%)")

            rows.append(row)

        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()

    # ── Save results ───────────────────────────────────────────────────────
    results_df = pd.DataFrame(rows)
    csv_path   = output_dir / "retrieval_test_results.csv"
    results_df.to_csv(csv_path, index=False)
    print(f"\nResults saved to {csv_path}")

    # ── Print formatted table ──────────────────────────────────────────────
    print(f"\n{'='*80}")
    print(f"  RETRIEVAL EVALUATION — TEST SET")
    print(f"  {datetime.now().strftime('%Y-%m-%d %H:%M')}")
    print(f"{'='*80}")

    header = f"{'Model':<22} {'Gallery':<8} {'Classes':>7} {'R@1':>7} {'R@5':>7} {'R@10':>7}"
    print(header)
    print("-" * len(header))

    for _, row in results_df.iterrows():
        print(
            f"{row['model']:<22} {row['gallery']:<8} "
            f"{row['n_classes']:>7} "
            f"{row['R@1']*100:>6.2f}% "
            f"{row['R@5']*100:>6.2f}% "
            f"{row['R@10']*100:>6.2f}%"
        )

    txt_path = output_dir / "retrieval_test_results.txt"
    with open(txt_path, "w") as f:
        f.write(f"RETRIEVAL EVALUATION — TEST SET\n")
        f.write(f"{datetime.now().strftime('%Y-%m-%d %H:%M')}\n\n")
        f.write(header + "\n")
        f.write("-" * len(header) + "\n")
        for _, row in results_df.iterrows():
            f.write(
                f"{row['model']:<22} {row['gallery']:<8} "
                f"{row['n_classes']:>7} "
                f"{row['R@1']*100:>6.2f}% "
                f"{row['R@5']*100:>6.2f}% "
                f"{row['R@10']*100:>6.2f}%\n"
            )
    print(f"Text table saved to {txt_path}")


if __name__ == "__main__":
    main()