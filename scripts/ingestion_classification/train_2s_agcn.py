"""
docker/ingestion/app/train_2s_agcn.py

Full three-stage training for 2s-AGCN:
  Stage A — NTU120 pre-training    (--epochs_ntu120, skip with 0)
  Stage B — 3-class fine-tuning    (--epochs_s1 / --epochs_s2)
  Stage C — Binary fine-tuning     (--epochs_bin)

Usage:
  # full 3-stage run
  docker compose run --rm agcn2s_train

  # quick smoke test
  docker compose run --rm agcn2s_train python app/train_2s_agcn.py \\
      --epochs_ntu120 3 --epochs_s1 3 --epochs_s2 3 --epochs_bin 2 --batch_size 16

  # skip NTU120 stage (legacy 2-stage behaviour)
  docker compose run --rm agcn2s_train python app/train_2s_agcn.py --epochs_ntu120 0
"""

from __future__ import annotations

import argparse
from datetime import datetime
from pathlib import Path

import torch

from ingestion_classification.models.agcn2s            import TwoStreamAGCN, SKIP_PATTERNS
from ingestion_classification.datasets.landmark_dataset import (
    build_loader, compute_class_weights, compute_bone_stream)
from ingestion_classification.training.trainer          import Trainer, TrainerConfig
from ingestion_classification.training.checkpoint       import load_pretrained, print_load_report
from ingestion_classification.training.downloads        import ensure_checkpoint

# ── Workspace paths ────────────────────────────────────────────────────────────
DATA_ROOT      = Path("/workspace/data")
ANN_FILE       = DATA_ROOT / "annotations_cross_subject.pkl"
CKPT_MMACTION2 = Path("/workspace/weights/mmaction2_agcn2s_ntu120_xsub.pth")
WEIGHTS_OUT    = "/workspace/weights"
RUN_BASE       = str(Path("/workspace/experiments/ingestion/agcn2s") /
                     datetime.now().strftime("%Y%m%d_%H%M%S"))


def _forward(model: TwoStreamAGCN, x: torch.Tensor) -> torch.Tensor:
    return model(x, compute_bone_stream(x))


def freeze_stage1(model: TwoStreamAGCN) -> None:
    for p in model.parameters():
        p.requires_grad = False
    for stream in (model.joint_stream, model.bone_stream):
        for p in stream.data_bn.parameters():
            p.requires_grad = True
        for p in stream.l1.gcn.parameters():
            p.requires_grad = True


def freeze_binary_head_first(model: TwoStreamAGCN) -> None:
    """Freeze everything except both streams' classification heads.

    Used for conservative, data-starved domain-adaptation fine-tunes (e.g.
    VDOT) instead of freeze_stage1: freeze_stage1 was designed for the
    earlier NTU/3-class stages and never unfreezes fc, so on a *fresh* binary
    head it would waste the whole freeze window training a random head
    against a frozen backbone. This keeps both streams' fc trainable
    throughout.
    """
    for p in model.parameters():
        p.requires_grad = False
    for stream in (model.joint_stream, model.bone_stream):
        for p in stream.fc.parameters():
            p.requires_grad = True


# ── Stage A ────────────────────────────────────────────────────────────────────

def _ntu120_train(device: torch.device, train_loader, val_loader, args) -> dict:
    """Train on all 120 NTU classes. Returns best state dict."""
    model = TwoStreamAGCN(num_classes=120).to(device)
    cfg = TrainerConfig(
        model_name     = "agcn2s",
        n_classes      = 120,
        label_mode     = "ntu120",
        save_metric    = "acc",
        epochs_stage1  = args.epochs_s1,
        epochs_stage2  = args.epochs_ntu120,
        lr_stage1      = args.lr_s1,
        lr_stage2      = args.lr_s2,
        batch_size     = args.batch_size,
        num_workers    = args.num_workers,
        b_weight_decay = args.b_weight_decay,
        grad_clip      = args.grad_clip,
        weights_out    = WEIGHTS_OUT,
        run_dir        = RUN_BASE + "_ntu120",
    )
    trainer = Trainer(model, cfg, device,
                      freeze_stage1_fn=freeze_stage1,
                      forward_fn=_forward)
    if not args.no_pretrain:
        ckpt = ensure_checkpoint(CKPT_MMACTION2)
        loaded, skipped = load_pretrained(model, ckpt, device, skip_patterns=SKIP_PATTERNS)
        print_load_report(loaded, skipped, model)
        trainer.log_checkpoint_report(loaded, skipped)
    result = trainer.fit(train_loader, val_loader)
    trainer.save(result["best_state"], cfg.ckpt_name())
    return result["best_state"]


# ── Stage C ────────────────────────────────────────────────────────────────────

def _binary_finetune(backbone_state: dict, train_loader, val_loader,
                     device: torch.device, epochs: int, lr: float,
                     freeze_epochs: int = 0, grad_clip: float = 0.0,
                     label_mode: str = "binary", freeze_fn=None,
                     ckpt_filename_override: str | None = None) -> dict:
    model = TwoStreamAGCN(num_classes=2).to(device)
    compat = {k: v for k, v in backbone_state.items()
              if not k.endswith("fc.weight") and not k.endswith("fc.bias")}
    model.load_state_dict({**model.state_dict(), **compat}, strict=False)
    cfg = TrainerConfig(
        model_name  = "agcn2s",
        n_classes   = 2,
        label_mode  = label_mode,
        save_metric = "macro_f1",
        grad_clip   = grad_clip,
        weights_out = WEIGHTS_OUT,
        run_dir     = RUN_BASE + "_binary",
        ckpt_filename_override = ckpt_filename_override,
    )
    trainer = Trainer(model, cfg, device,
                      freeze_stage1_fn=lambda m: None,
                      forward_fn=_forward)
    _freeze_fn = freeze_fn if freeze_fn is not None else freeze_stage1
    _, state = trainer._run_stage(train_loader, val_loader,
                                  epochs=epochs, lr=lr,
                                  scheduler="cosine", tag="binary",
                                  freeze_fn=_freeze_fn if freeze_epochs > 0 else None,
                                  freeze_epochs=freeze_epochs)
    trainer._save_eval(val_loader, 2, "binary")
    trainer.save(state, cfg.ckpt_name())
    return state


# ── CLI ────────────────────────────────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser("2s-AGCN three-stage training")
    p.add_argument("--epochs_ntu120", type=int,   default=30,
                   help="Stage A — NTU120 Stage-2 epochs. 0 to skip.")
    p.add_argument("--epochs_s1",     type=int,   default=10,
                   help="Stage-1 epochs (shared by all three stages)")
    p.add_argument("--epochs_s2",     type=int,   default=45,
                   help="Stage B — 3-class Stage-2 epochs. Raised from 30: the previous "
                        "run's best epoch was 37/40, i.e. still improving when training "
                        "stopped (matches ST-GCN++'s 45-epoch schedule).")
    p.add_argument("--epochs_bin",          type=int, default=10,
                   help="Stage C — binary fine-tuning epochs")
    p.add_argument("--binary_freeze_epochs", type=int, default=0,
                   help="Stage C — epochs to freeze backbone before full fine-tuning (0 = disabled)")
    p.add_argument("--batch_size",    type=int,   default=32)
    p.add_argument("--lr_s1",         type=float, default=1e-3)
    p.add_argument("--lr_s2",         type=float, default=5e-5)
    p.add_argument("--b_weight_decay", type=float, default=5e-3,
                   help="L2 weight decay on AGCN learnable B adjacency matrices")
    p.add_argument("--grad_clip",     type=float, default=1.0,
                   help="Max gradient norm (0 = disabled). The two-stream joint+bone "
                        "fusion is plain logit addition with no learned gating, so a "
                        "gradient spike on either stream has no mechanism stopping it "
                        "from pushing the model toward overconfident minority-class "
                        "false positives — clipping stabilises this.")
    p.add_argument("--num_workers",   type=int,   default=4)
    p.add_argument("--no_pretrain",   action="store_true",
                   help="Skip pretrained checkpoint loading")
    p.add_argument("--resume_3class", type=str, default=None,
                   help="Path to saved 3-class checkpoint (best.pt or .pth). Skips Stages A+B.")
    p.add_argument("--resume_binary", type=str, default=None,
                   help="Path to a saved binary checkpoint (e.g. the shipped "
                        "intake_binary.pth). Skips Stages A+B entirely and warm-starts "
                        "Stage C directly from this checkpoint's backbone (fc "
                        "re-initialised) — the domain-adaptation fine-tune path.")
    p.add_argument("--data_root", type=str, default=None,
                   help="Override DATA_ROOT (default: /workspace/data)")
    p.add_argument("--ann_file", type=str, default=None,
                   help="Override ANN_FILE (default: <DATA_ROOT>/annotations_cross_subject.pkl)")
    p.add_argument("--vdot_finetune", action="store_true",
                   help="Conservative domain-adaptation fine-tune on a new dataset (e.g. "
                        "VDOT): uses label_mode='binary_direct' (labels are already final "
                        "0/1, no NTU action-id remap), freeze_binary_head_first instead of "
                        "freeze_stage1 during --binary_freeze_epochs, and saves to "
                        "'agcn2s_mediapipe_intake_binary_vdot.pth' instead of overwriting "
                        "the production checkpoint.")
    return p.parse_args()


# ── Main ───────────────────────────────────────────────────────────────────────

def main():
    global RUN_BASE
    args = parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA not available")

    if args.vdot_finetune:
        RUN_BASE = RUN_BASE + "_vdot_finetune"

    data_root = Path(args.data_root) if args.data_root else DATA_ROOT
    ann_file  = Path(args.ann_file)  if args.ann_file  else ANN_FILE
    if not ann_file.exists():
        raise FileNotFoundError(f"{ann_file}")

    device = torch.device("cuda")
    print(f"\n2s-AGCN three-stage training  |  {RUN_BASE}\n")

    kw = dict(data_root=data_root, ann_file=ann_file,
              batch_size=args.batch_size, num_workers=args.num_workers)

    if args.resume_binary:
        raw = torch.load(args.resume_binary, map_location=device)
        state_binary = raw.get("model_state", raw.get("model", raw))
        result = {"best_state": state_binary}
        print(f"[resume] Loaded binary weights: {args.resume_binary}")
    elif args.resume_3class:
        raw = torch.load(args.resume_3class, map_location=device)
        state_3class = raw.get("model_state", raw.get("model", raw))
        result = {"best_state": state_3class}
        print(f"[resume] Loaded 3-class weights: {args.resume_3class}")
    else:
        # ── Stage A: NTU120 ──────────────────────────────────────────────────────
        ntu120_state = None
        if args.epochs_ntu120 > 0:
            print(f"\n{'='*60}")
            print(f"Stage A — NTU120 pre-training  ({args.epochs_ntu120} Stage-2 epochs)")
            print(f"{'='*60}")
            train_ntu120, _ = build_loader(**kw, split="train", label_mode="ntu120")
            val_ntu120,   _ = build_loader(**kw, split="val",   label_mode="ntu120")
            ntu120_state = _ntu120_train(device, train_ntu120, val_ntu120, args)

        # ── Stage B: 3-class ─────────────────────────────────────────────────────
        print(f"\n{'='*60}")
        print(f"Stage B — 3-class fine-tuning  ({args.epochs_s2} Stage-2 epochs)")
        print(f"{'='*60}")
        train_loader, train_ds = build_loader(**kw, split="train", label_mode="3class")
        val_loader,   _        = build_loader(**kw, split="val",   label_mode="3class")
        class_weights, class_counts = compute_class_weights(train_ds)

        model = TwoStreamAGCN(num_classes=3).to(device)
        cfg = TrainerConfig(
            model_name       = "agcn2s",
            n_classes        = 3,
            label_mode       = "3class",
            save_metric      = "macro_f1",
            epochs_stage1    = args.epochs_s1,
            epochs_stage2    = args.epochs_s2,
            lr_stage1        = args.lr_s1,
            lr_stage2        = args.lr_s2,
            batch_size       = args.batch_size,
            num_workers      = args.num_workers,
            # label_smoothing left at 0: FocalLoss derives pt=exp(-ce), which is only
            # the true-class probability when ce is unsmoothed. Smoothing here distorted
            # the focusing term under the 91.8x class imbalance and collapsed background
            # accuracy to 0% (see 20260705_095728 run).
            b_weight_decay   = args.b_weight_decay,
            grad_clip        = args.grad_clip,
            weights_out      = WEIGHTS_OUT,
            run_dir          = RUN_BASE,
        )
        trainer = Trainer(model, cfg, device,
                          freeze_stage1_fn=freeze_stage1,
                          forward_fn=_forward,
                          class_weights=class_weights)
        trainer.log_class_info(class_weights, class_counts)

        if ntu120_state is not None:
            compat = {k: v for k, v in ntu120_state.items()
                      if not k.endswith("fc.weight") and not k.endswith("fc.bias")}
            model.load_state_dict({**model.state_dict(), **compat}, strict=False)
            print("[init] 3-class backbone loaded from NTU120 run (fc re-initialised)")
        elif not args.no_pretrain:
            ckpt = ensure_checkpoint(CKPT_MMACTION2)
            loaded, skipped = load_pretrained(model, ckpt, device, skip_patterns=SKIP_PATTERNS)
            print_load_report(loaded, skipped, model)
            trainer.log_checkpoint_report(loaded, skipped)

        result = trainer.fit(train_loader, val_loader)
        trainer.save(result["best_state"], cfg.ckpt_name())

    # ── Stage C: binary ────────────────────────────────────────────────────────
    print(f"\n{'='*60}")
    print(f"Stage C — Binary fine-tuning  ({args.epochs_bin} epochs)")
    print(f"{'='*60}")
    bin_label_mode = "binary_direct" if args.vdot_finetune else "binary"
    train_bin, _ = build_loader(**kw, split="train", label_mode=bin_label_mode)
    val_bin,   _ = build_loader(**kw, split="val",   label_mode=bin_label_mode)
    _binary_finetune(
        result["best_state"], train_bin, val_bin,
        device, args.epochs_bin, args.lr_s2,
        freeze_epochs=args.binary_freeze_epochs,
        grad_clip=args.grad_clip,
        label_mode=bin_label_mode,
        freeze_fn=freeze_binary_head_first if args.vdot_finetune else None,
        ckpt_filename_override=(
            "agcn2s_mediapipe_intake_binary_vdot.pth" if args.vdot_finetune else None
        ),
    )
    print("\n2s-AGCN training complete.")


if __name__ == "__main__":
    main()
