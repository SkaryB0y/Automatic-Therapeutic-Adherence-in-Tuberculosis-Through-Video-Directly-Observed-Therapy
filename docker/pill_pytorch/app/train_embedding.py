"""
docker/pill_pytorch/app/train_embedding.py
"""

import argparse
import sys
import torch
from datetime import datetime
from pathlib import Path

from medication_classification.models.efficientnetv2 import EfficientNetV2Embedding
from medication_classification.losses.arcface import ArcFaceLoss
from medication_classification.training.trainer import Trainer, TrainerConfig
from medication_classification.datasets.epillid.epilldataset import (
    build_dataloader,
    build_retrieval_dataloader,
)

DATA_ROOT       = Path("/workspace/data/medication_classification/classification/ePillID_data")
WEIGHTS_DIR     = Path("/workspace/weights")
EXPERIMENTS_DIR = Path("/workspace/experiments/medication_classification")
SPLITS_DIR      = DATA_ROOT / "splits"
RETRIEVAL_DIR   = DATA_ROOT / "retrieval"

MODEL_DEFAULTS: dict[str, dict] = {
    "efficientnetv2": {
        "input_size":          224,
        "batch_size":          32,
        "grad_accum_steps":    1,
        "lr_backbone":         1e-5,
        "lr_head":             1e-4,
        "lr_arcface":          1e-3,
        "frozen_blocks":       2,
        "freeze_epochs":       5,
        "emb_dim":             512,
        "use_grad_checkpoint": False,
    },
    "mobilenetv4": {
        # MobileNetV4-Conv-Medium: 8.4M params, num_features=960
        # ImageNet-12k pretrained — strongest available for this arch
        # Very comfortable on 8GB at 224×224 batch 64
        "input_size":          224,
        "batch_size":          64,   # 2.5 GB peak VRAM — plenty of headroom
        "grad_accum_steps":    1,
        "lr_backbone":         1e-5,
        "lr_head":             1e-4,
        "lr_arcface":          1e-3,
        "frozen_blocks":       2,
        "freeze_epochs":       5,
        "emb_dim":             512,
        "use_grad_checkpoint": False,
    },
    "swin": {
        # Swin-S: 48.8M params, num_features=768, ImageNet-22k pretrained
        # 48M params needs grad checkpoint to stay under 8GB after unfreeze
        # batch_size=24 + accum=2 = effective batch 48 — safe on 8GB
        "input_size":          224,   # Swin window attention requires exactly 224
        "batch_size":          24,
        "grad_accum_steps":    2,     # effective batch 48
        "lr_backbone":         5e-6,  # halved vs CNN models — Swin attention
                                       # gradients are larger, needs more caution
        "lr_head":             1e-4,
        "lr_arcface":          1e-3,
        "frozen_blocks":       2,     # patch_embed + layers[0] + layers[1]
        "freeze_epochs":       5,
        "emb_dim":             512,
        "use_grad_checkpoint": True,  # essential for 48M params on 8GB
    },
}


def build_model(model_name: str, emb_dim: int, frozen_blocks: int):
    if model_name == "efficientnetv2":
        return EfficientNetV2Embedding(
            emb_dim=emb_dim, pretrained=True, frozen_blocks=frozen_blocks
        )
    elif model_name == "mobilenetv4":
        from medication_classification.models.mobilenetv4 import MobileNetV4Embedding
        return MobileNetV4Embedding(
            emb_dim=emb_dim, pretrained=True, frozen_blocks=frozen_blocks
        )
    elif model_name == "swin":
        from medication_classification.models.swin import SwinEmbedding
        return SwinEmbedding(emb_dim=emb_dim, pretrained=True, frozen_blocks=frozen_blocks)
    else:
        raise ValueError(f"Unknown model: '{model_name}'")


def validate_paths() -> None:
    required = [
        SPLITS_DIR / "train.csv",
        RETRIEVAL_DIR / "val" / "gallery_2shot.csv",
        RETRIEVAL_DIR / "val" / "query.csv",
    ]
    missing = [p for p in required if not p.exists()]
    if missing:
        print("Missing required data files:")
        for p in missing:
            print(f"  {p}")
        sys.exit(1)
    if not torch.cuda.is_available():
        print("CUDA not available")
        sys.exit(1)


def count_classes(csv_path: Path) -> int:
    import pandas as pd
    df = pd.read_csv(csv_path)
    return df["class_id"].nunique()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("--model",               type=str,   required=True, choices=list(MODEL_DEFAULTS))
    parser.add_argument("--epochs",              type=int,   default=50)
    parser.add_argument("--batch_size",          type=int,   default=None)
    parser.add_argument("--grad_accum_steps",    type=int,   default=None)
    parser.add_argument("--emb_dim",             type=int,   default=None)
    parser.add_argument("--freeze_epochs",       type=int,   default=None)
    parser.add_argument("--frozen_blocks",       type=int,   default=None)
    parser.add_argument("--warmup_epochs",       type=int,   default=3)
    parser.add_argument("--weight_decay",        type=float, default=1e-2)
    parser.add_argument("--grad_clip",           type=float, default=1.0)
    parser.add_argument("--lr_backbone",         type=float, default=None)
    parser.add_argument("--lr_head",             type=float, default=None)
    parser.add_argument("--lr_arcface",          type=float, default=None)
    parser.add_argument("--arcface_s_phase1",    type=float, default=16.0)
    parser.add_argument("--arcface_m_phase1",    type=float, default=0.1)
    parser.add_argument("--arcface_s_phase2",    type=float, default=32.0)
    parser.add_argument("--arcface_m_phase2",    type=float, default=0.3)
    parser.add_argument("--arcface_scale_epoch", type=int,   default=15)
    parser.add_argument("--label_smoothing",     type=float, default=0.1)
    parser.add_argument("--gallery",             type=str,   default="2shot",
                        choices=["1shot", "2shot", "full"])
    parser.add_argument("--eval_every",          type=int,   default=1)
    parser.add_argument("--save_every",          type=int,   default=5)
    parser.add_argument("--resume",              type=str,   default=None)
    parser.add_argument("--num_workers",         type=int,   default=4)
    parser.add_argument("--grad_checkpoint",     action="store_true",
                        help="Enable gradient checkpointing")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    validate_paths()

    defaults          = MODEL_DEFAULTS[args.model]
    batch_size        = args.batch_size       or defaults["batch_size"]
    grad_accum_steps  = args.grad_accum_steps or defaults["grad_accum_steps"]
    input_size        = defaults["input_size"]
    emb_dim           = args.emb_dim          or defaults["emb_dim"]
    frozen_blocks     = args.frozen_blocks    or defaults["frozen_blocks"]
    freeze_epochs     = args.freeze_epochs    or defaults["freeze_epochs"]
    lr_backbone       = args.lr_backbone      or defaults["lr_backbone"]
    lr_head           = args.lr_head          or defaults["lr_head"]
    lr_arcface        = args.lr_arcface       or defaults["lr_arcface"]
    use_grad_ckpt     = defaults.get("use_grad_checkpoint", False) or args.grad_checkpoint

    n_classes = count_classes(SPLITS_DIR / "train.csv")
    print(f"\nTraining classes:  {n_classes}")
    print(f"Input size:        {input_size}x{input_size}")
    print(f"Batch size:        {batch_size}  (accum x{grad_accum_steps} = {batch_size*grad_accum_steps} effective)")
    print(f"Grad checkpoint:   {use_grad_ckpt}")

    run_id  = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = EXPERIMENTS_DIR / args.model / run_id
    device  = torch.device("cuda")

    print(f"\nBuilding model: {args.model}")
    model = build_model(args.model, emb_dim=emb_dim, frozen_blocks=frozen_blocks)

    arcface = ArcFaceLoss(
        emb_dim=emb_dim, n_classes=n_classes,
        s=args.arcface_s_phase1, m=args.arcface_m_phase1,
        label_smoothing=args.label_smoothing,
    )

    config = TrainerConfig(
        model_name                = args.model,
        n_classes                 = n_classes,
        emb_dim                   = emb_dim,
        epochs                    = args.epochs,
        batch_size                = batch_size,
        grad_accum_steps          = grad_accum_steps,
        lr_backbone               = lr_backbone,
        lr_head                   = lr_head,
        lr_arcface                = lr_arcface,
        weight_decay              = args.weight_decay,
        grad_clip                 = args.grad_clip,
        arcface_s_phase1          = args.arcface_s_phase1,
        arcface_m_phase1          = args.arcface_m_phase1,
        arcface_s_phase2          = args.arcface_s_phase2,
        arcface_m_phase2          = args.arcface_m_phase2,
        arcface_scale_epoch       = args.arcface_scale_epoch,
        label_smoothing           = args.label_smoothing,
        freeze_epochs             = freeze_epochs,
        frozen_blocks             = frozen_blocks,
        warmup_epochs             = args.warmup_epochs,
        eval_every                = args.eval_every,
        save_every                = args.save_every,
        use_grad_checkpoint       = use_grad_ckpt,
        run_dir                   = str(run_dir),
        weights_out               = str(WEIGHTS_DIR / args.model / "best.pt"),
        num_workers               = args.num_workers,
        pin_memory                = True,
    )

    trainer = Trainer(model, arcface, config, device)

    print("\nBuilding dataloaders...")
    train_loader = build_dataloader(
        csv_path    = SPLITS_DIR / "train.csv",
        split       = "train",
        batch_size  = batch_size,
        num_workers = args.num_workers,
        input_size  = input_size,
        pin_memory  = True,
    )
    gallery_loader = build_retrieval_dataloader(
        csv_path    = RETRIEVAL_DIR / "val" / f"gallery_{args.gallery}.csv",
        batch_size  = 64,
        num_workers = args.num_workers,
        input_size  = input_size,
        pin_memory  = False,
    )
    query_loader = build_retrieval_dataloader(
        csv_path    = RETRIEVAL_DIR / "val" / "query.csv",
        batch_size  = 64,
        num_workers = args.num_workers,
        input_size  = input_size,
        pin_memory  = False,
    )

    def _len(loader) -> int:
        return len(loader.dataset) if loader.dataset else 0  # type: ignore[arg-type]

    print(f"  Train:   {_len(train_loader):,} images")
    print(f"  Gallery: {_len(gallery_loader):,} images  ({args.gallery})")
    print(f"  Query:   {_len(query_loader):,} images")

    trainer.fit(
        train_loader   = train_loader,
        gallery_loader = gallery_loader,
        query_loader   = query_loader,
        resume_from    = args.resume,
    )


if __name__ == "__main__":
    main()