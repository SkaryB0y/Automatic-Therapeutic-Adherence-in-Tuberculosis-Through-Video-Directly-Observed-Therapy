"""
src/medication_classification/training/trainer.py
"""

from __future__ import annotations

import csv
import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from medication_classification.losses.arcface import ArcFaceLoss


@dataclass
class TrainerConfig:
    model_name:                str   = "efficientnetv2"
    n_classes:                 int   = 12998
    emb_dim:                   int   = 512
    epochs:                    int   = 50
    batch_size:                int   = 32
    grad_accum_steps:          int   = 1
    lr_backbone:               float = 1e-5
    lr_head:                   float = 1e-4
    lr_arcface:                float = 1e-3
    weight_decay:              float = 1e-2
    grad_clip:                 float = 1.0
    arcface_s_phase1:          float = 16.0
    arcface_m_phase1:          float = 0.1
    arcface_s_phase2:          float = 32.0
    arcface_m_phase2:          float = 0.3
    arcface_scale_epoch:       int   = 15
    label_smoothing:           float = 0.1
    freeze_epochs:             int   = 5
    frozen_blocks:             int   = 2
    warmup_epochs:             int   = 3
    backbone_lr_warmup_epochs: int   = 3
    eval_every:                int   = 1
    save_every:                int   = 5
    use_grad_checkpoint:       bool  = False
    run_dir:                   str   = "/workspace/experiments/run"
    weights_out:               str   = "/workspace/weights/pill_embedding.pt"
    num_workers:               int   = 4
    pin_memory:                bool  = True

    def to_dict(self):
        import dataclasses
        return dataclasses.asdict(self)


@torch.no_grad()
def embed_loader(model, loader, device, use_amp=True):
    model.eval()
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
    return torch.cat(all_embs, dim=0), torch.cat(all_labels, dim=0)


def recall_at_k(query_embs, gallery_embs, query_labels, gallery_labels, k=1):
    cosine_sim    = torch.matmul(query_embs, gallery_embs.T)
    k_clamped     = min(k, cosine_sim.shape[1])
    top_k_indices = cosine_sim.topk(k_clamped, dim=1).indices
    retrieved     = gallery_labels[top_k_indices]
    correct       = (retrieved == query_labels.unsqueeze(1)).any(dim=1)
    return correct.float().mean().item()


class Trainer:

    def __init__(self, model, arcface, config, device):
        self.model   = model.to(device)
        self.arcface = arcface.to(device)
        self.config  = config
        self.device  = device
        self.use_amp = device.type == "cuda"

        self.run_dir = Path(config.run_dir)
        self.run_dir.mkdir(parents=True, exist_ok=True)

        if config.use_grad_checkpoint:
            self._enable_grad_checkpointing()

        # Phase 1 optimiser: head + ArcFace only
        # Backbone params are frozen — no point including them yet
        head_params    = model.get_param_groups(
            lr_backbone=config.lr_backbone, lr_head=config.lr_head
        )
        # Only keep the head group — exclude backbone (it's frozen)
        head_only      = [pg for pg in head_params if pg.get("name") == "head"]
        head_only.append({
            "params": arcface.parameters(),
            "lr":     config.lr_arcface,
            "name":   "arcface",
        })
        self.optimiser_head = torch.optim.AdamW(
            head_only, weight_decay=config.weight_decay
        )

        # Cosine schedule for the head optimiser
        # Runs for the full training duration
        total_steps  = config.epochs
        warmup_steps = config.warmup_epochs

        def lr_lambda_head(epoch):
            if epoch < warmup_steps:
                return (epoch + 1) / max(warmup_steps, 1)
            progress = (epoch - warmup_steps) / max(total_steps - warmup_steps, 1)
            return max(0.0, 0.5 * (1.0 + math.cos(math.pi * progress)))

        self.scheduler_head = torch.optim.lr_scheduler.LambdaLR(
            self.optimiser_head, lr_lambda_head
        )

        # Phase 2 optimiser: backbone only — created at unfreeze time
        self.optimiser_backbone = None
        self.scheduler_backbone = None
        self._backbone_warmup_step = 0

        self.scaler        = torch.cuda.amp.GradScaler(enabled=self.use_amp)
        self.current_epoch = 0
        self.best_recall   = 0.0
        self.metrics_log   = []
        self._nan_count    = 0

        self._save_config()
        self._print_setup()

    def _enable_grad_checkpointing(self):
        if hasattr(self.model, "backbone") and hasattr(
            self.model.backbone, "set_grad_checkpointing"
        ):
            self.model.backbone.set_grad_checkpointing(enable=True)
            print("[Trainer] Gradient checkpointing enabled")

    def _save_config(self):
        import json
        with open(self.run_dir / "config.json", "w") as f:
            json.dump(self.config.to_dict(), f, indent=2)

    def _print_setup(self):
        cfg       = self.config
        eff_batch = cfg.batch_size * cfg.grad_accum_steps
        gc_str    = " + grad_checkpoint" if cfg.use_grad_checkpoint else ""
        print(f"\n{'='*60}")
        print(f"Trainer -- {cfg.model_name}")
        print(f"{'='*60}")
        print(f"  Device:              {self.device}  (AMP: {self.use_amp})")
        print(f"  Epochs:              {cfg.epochs}")
        print(f"  Effective batch:     {cfg.batch_size} x {cfg.grad_accum_steps} = {eff_batch}{gc_str}")
        print(f"  Classes:             {cfg.n_classes}")
        print(f"  ArcFace start:       s={cfg.arcface_s_phase1}, m={cfg.arcface_m_phase1}")
        print(f"  ArcFace target:      s={cfg.arcface_s_phase2}, m={cfg.arcface_m_phase2}")
        print(f"  Backbone unfreeze:   epoch {cfg.freeze_epochs + 1}")
        print(f"  Backbone LR warmup:  {cfg.backbone_lr_warmup_epochs} epochs (fresh AdamW)")
        print(f"  ArcFace ramp end:    epoch {cfg.arcface_scale_epoch}")
        print(f"  Run dir:             {self.run_dir}")
        print(f"{'='*60}")

    def _create_backbone_optimiser(self):
        """
        Create a fresh AdamW for backbone params at unfreeze time.

        Starting Adam from zero state is safe here because this optimiser
        has never seen any gradients — it builds momentum naturally from
        epoch 6 onwards. We use a linear warmup for backbone_lr_warmup_epochs
        before reaching lr_backbone to prevent the first large step.

        This is the key fix: a fresh optimiser has consistent zero state
        across all backbone params, so Adam's adaptive LR estimate starts
        from the same baseline for every parameter.
        """
        cfg = self.config
        backbone_params = [
            p for p in self.model.backbone.parameters() if p.requires_grad
        ]
        self.optimiser_backbone = torch.optim.AdamW(
            [{"params": backbone_params, "lr": cfg.lr_backbone, "name": "backbone"}],
            weight_decay=cfg.weight_decay,
        )

        warmup = cfg.backbone_lr_warmup_epochs

        def lr_lambda_backbone(step):
            # Linear warmup then constant at 1.0 (full lr_backbone)
            if step < warmup:
                return (step + 1) / max(warmup, 1)
            return 1.0

        self.scheduler_backbone = torch.optim.lr_scheduler.LambdaLR(
            self.optimiser_backbone, lr_lambda_backbone
        )
        self._backbone_warmup_step = 0

        current_lr = cfg.lr_backbone / max(warmup, 1)
        print(f"  Backbone AdamW created: {len(backbone_params)} params")
        print(f"  Backbone LR: {current_lr:.2e} → {cfg.lr_backbone:.2e} over {warmup} epochs")

    def _unfreeze_backbone(self):
        print(f"\n{'='*60}")
        print(f"  Epoch {self.current_epoch}: unfreezing backbone")
        self.model.unfreeze_backbone()
        self._create_backbone_optimiser()

        # Reset the AMP GradScaler with a conservative initial scale.
        #
        # ROOT CAUSE OF NaN GRADIENTS:
        # Over 5 frozen epochs, the GradScaler builds up a high loss scale
        # (often 65536 or higher) because the head-only gradients are stable.
        # When the backbone is unfrozen, its first backward pass computes
        # gradients through many conv layers in float16. The product of the
        # high loss scale × raw gradient magnitudes exceeds float16 max
        # (~65504), producing inf gradients on step 0 — BEFORE the scaler
        # can react and reduce the scale.
        #
        # Fix: reset the scaler to a low initial scale (128.0) at unfreeze.
        # The scaler will grow it back to the optimal value over a few steps
        # as it confirms gradients are finite. 128.0 is conservative enough
        # that even large backbone gradients stay within float16 range.
        old_scale = self.scaler.get_scale()
        # Scale chosen based on model depth:
        # CNN models (EfficientNetV2, MobileNetV4): 128.0 is safe
        # Transformer models (Swin): attention softmax overflows at higher
        # scales — use 32.0 to give more headroom through deep layers.
        # The scaler grows back to optimal within ~200 steps.
        init_scale = 32.0
        self.scaler = torch.cuda.amp.GradScaler(
            enabled=self.use_amp,
            init_scale=init_scale,
            growth_factor=2.0,
            backoff_factor=0.5,
            growth_interval=200,
        )
        # Patch the scaler to cap its scale at 512.
        # Without this cap, the scaler grows back toward 65536+ over
        # subsequent epochs, causing the same overflow that init_scale=32
        # was meant to prevent. 512 is high enough for stable gradients
        # but low enough to keep float16 backward passes safe through
        # Swin attention layers (max logit = 512 * grad << 65504).
        _original_update = self.scaler.update
        def _capped_update(new_scale=None):
            _original_update(new_scale)
            if self.scaler._scale is not None:
                self.scaler._scale.clamp_(max=512.0)
        self.scaler.update = _capped_update
        print(f"  GradScaler reset: scale {old_scale:.0f} → {init_scale:.0f} (capped at 512)")

        if torch.cuda.is_available():
            alloc_gb  = torch.cuda.memory_allocated() / 1024**3
            reserv_gb = torch.cuda.memory_reserved()  / 1024**3
            print(f"  VRAM: {alloc_gb:.2f} GB allocated / {reserv_gb:.2f} GB reserved")
        print(f"{'='*60}\n")

    def _update_arcface_schedule(self):
        cfg        = self.config
        ramp_start = cfg.freeze_epochs + 1
        ramp_end   = cfg.arcface_scale_epoch
        if self.current_epoch < ramp_start or self.current_epoch > ramp_end:
            return
        progress  = min(
            (self.current_epoch - ramp_start) / max(ramp_end - ramp_start, 1), 1.0
        )
        s_current = cfg.arcface_s_phase1 + progress * (cfg.arcface_s_phase2 - cfg.arcface_s_phase1)
        m_current = cfg.arcface_m_phase1 + progress * (cfg.arcface_m_phase2 - cfg.arcface_m_phase1)
        self.arcface.update_params(s=s_current, m=m_current)
        if self.current_epoch == ramp_end:
            print(f"  ArcFace ramp complete: s={cfg.arcface_s_phase2:.1f}, m={cfg.arcface_m_phase2:.3f}")

    def _get_all_params(self):
        """All trainable parameters across both optimisers for grad clipping."""
        params = list(self.model.head.parameters()) + list(self.arcface.parameters())
        if self.optimiser_backbone is not None:
            params += [p for p in self.model.backbone.parameters() if p.requires_grad]
        return params

    def _freeze_backbone_bn(self) -> None:
        """
        Keep backbone BatchNorm in eval mode during training.

        After unfreeze, backbone BN running stats reflect the pretraining
        distribution. Switching to train mode on the first post-unfreeze
        batch causes BN to update from a very different distribution,
        producing extreme normalised values that overflow AMP float16
        (max ~65504) and produce inf/nan in ArcFace's acos computation.

        Keeping backbone BN in eval mode uses the stable pretrained stats.
        This is standard "Freeze BN" practice in transfer learning.
        The head BatchNorm layers remain in train mode throughout.
        """
        if hasattr(self.model, "backbone"):
            for module in self.model.backbone.modules():
                if isinstance(module, (nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d)):
                    module.eval()

    def _train_epoch(self, loader):
        self.model.train()
        self.arcface.train()

        # Revert backbone BN to eval mode after model.train() sets everything
        # to training mode. Applied every epoch — no-op during phase 1 when
        # backbone is frozen. During phase 2 prevents NaN from BN stat reset.
        self._freeze_backbone_bn()

        total_loss    = 0.0
        n_valid       = 0
        self._nan_count = 0
        accum_steps   = self.config.grad_accum_steps

        self.optimiser_head.zero_grad()
        if self.optimiser_backbone is not None:
            self.optimiser_backbone.zero_grad()

        window_state = {"nan": False, "losses": [], "had_backward": False}

        def _flush(step_idx, force=False):
            nonlocal total_loss, n_valid
            at_boundary = (step_idx + 1) % accum_steps == 0
            if not (at_boundary or force):
                return
            if not window_state["losses"] and not window_state["nan"]:
                return

            if window_state["nan"]:
                self.optimiser_head.zero_grad()
                if self.optimiser_backbone is not None:
                    self.optimiser_backbone.zero_grad()
                if self.use_amp and window_state["had_backward"]:
                    self.scaler.update()
                self._nan_count += 1
                if self._nan_count <= 3 or self._nan_count % 100 == 0:
                    print(
                        f"\n  Warning: NaN/Inf at epoch {self.current_epoch} "
                        f"step {step_idx} s={self.arcface.s:.2f}"
                    )
            else:
                if self.use_amp:
                    self.scaler.unscale_(self.optimiser_head)
                    if self.optimiser_backbone is not None:
                        self.scaler.unscale_(self.optimiser_backbone)
                torch.nn.utils.clip_grad_norm_(
                    self._get_all_params(),
                    max_norm=self.config.grad_clip,
                )
                if self.use_amp:
                    self.scaler.step(self.optimiser_head)
                    if self.optimiser_backbone is not None:
                        self.scaler.step(self.optimiser_backbone)
                    self.scaler.update()
                else:
                    self.optimiser_head.step()
                    if self.optimiser_backbone is not None:
                        self.optimiser_backbone.step()

                total_loss += (
                    sum(l.item() for l in window_state["losses"])
                    / len(window_state["losses"])
                )
                n_valid += 1

            self.optimiser_head.zero_grad()
            if self.optimiser_backbone is not None:
                self.optimiser_backbone.zero_grad()
            window_state["nan"]          = False
            window_state["losses"]       = []
            window_state["had_backward"] = False

        for step, batch in enumerate(loader):
            imgs   = batch[0].to(self.device, non_blocking=True)
            labels = batch[1].to(self.device, non_blocking=True)

            with torch.cuda.amp.autocast(enabled=self.use_amp):
                embeddings = self.model(imgs)
                loss       = self.arcface(embeddings, labels)

            if torch.isnan(loss) or torch.isinf(loss):
                window_state["nan"] = True
            else:
                self.scaler.scale(loss / accum_steps).backward()
                window_state["losses"].append(loss.detach())
                window_state["had_backward"] = True

            _flush(step)

        if window_state["losses"] or window_state["nan"]:
            _flush(len(loader) - 1, force=True)

        if self._nan_count > 0:
            total = n_valid + self._nan_count
            print(
                f"  Warning: {self._nan_count}/{total} NaN windows "
                f"({self._nan_count / max(total, 1) * 100:.1f}%)"
            )

        return total_loss / max(n_valid, 1)

    def _evaluate(self, gallery_loader, query_loader):
        g_embs, g_labels = embed_loader(self.model, gallery_loader, self.device, self.use_amp)
        q_embs, q_labels = embed_loader(self.model, query_loader,   self.device, self.use_amp)
        r1 = recall_at_k(q_embs, g_embs, q_labels, g_labels, k=1)
        r5 = recall_at_k(q_embs, g_embs, q_labels, g_labels, k=5)
        return {"recall@1": r1, "recall@5": r5}

    def _save_checkpoint(self, filename, metrics):
        ckpt = {
            "epoch":                self.current_epoch,
            "model_state":          self.model.state_dict(),
            "arcface_state":        self.arcface.state_dict(),
            "optimiser_head_state": self.optimiser_head.state_dict(),
            "scheduler_head_state": self.scheduler_head.state_dict(),
            "scaler_state":         self.scaler.state_dict(),
            "metrics":              metrics,
            "config":               self.config.to_dict(),
        }
        if self.optimiser_backbone is not None and self.scheduler_backbone is not None:
            ckpt["optimiser_backbone_state"] = self.optimiser_backbone.state_dict()
            ckpt["scheduler_backbone_state"] = self.scheduler_backbone.state_dict()
        torch.save(ckpt, self.run_dir / filename)

    def load_checkpoint(self, path):
        ckpt = torch.load(path, map_location=self.device)
        self.model.load_state_dict(ckpt["model_state"])
        self.arcface.load_state_dict(ckpt["arcface_state"])
        self.optimiser_head.load_state_dict(ckpt["optimiser_head_state"])
        self.scheduler_head.load_state_dict(ckpt["scheduler_head_state"])
        self.scaler.load_state_dict(ckpt["scaler_state"])
        if "optimiser_backbone_state" in ckpt:
            self._create_backbone_optimiser()
            # Assert narrows type from AdamW | None to AdamW for Pylance.
            # _create_backbone_optimiser() always sets both — this is a
            # static type guard, not a runtime check.
            assert self.optimiser_backbone is not None
            assert self.scheduler_backbone is not None
            self.optimiser_backbone.load_state_dict(ckpt["optimiser_backbone_state"])
            self.scheduler_backbone.load_state_dict(ckpt["scheduler_backbone_state"])
        self.current_epoch = ckpt["epoch"]
        self.best_recall   = ckpt["metrics"].get("recall@1", 0.0)
        print(f"Resumed from epoch {self.current_epoch} (best R@1={self.best_recall:.4f})")
        return self.current_epoch + 1

    def _log_metrics(self, metrics):
        self.metrics_log.append(metrics)
        csv_path     = self.run_dir / "metrics.csv"
        write_header = not csv_path.exists()
        with open(csv_path, "a", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=metrics.keys())
            if write_header:
                writer.writeheader()
            writer.writerow(metrics)

    def fit(self, train_loader, gallery_loader, query_loader, resume_from=None):
        start_epoch = 1
        if resume_from is not None:
            start_epoch = self.load_checkpoint(resume_from)

        cfg = self.config
        print(f"\n{'='*60}")
        print(f"Training {cfg.model_name}  epochs {start_epoch}..{cfg.epochs}")
        print(f"{'='*60}\n")

        for epoch in range(start_epoch, cfg.epochs + 1):
            self.current_epoch = epoch
            t0 = time.time()

            if epoch == cfg.freeze_epochs + 1:
                self._unfreeze_backbone()

            self._update_arcface_schedule()
            train_loss = self._train_epoch(train_loader)

            # Step both schedulers
            self.scheduler_head.step()
            if self.scheduler_backbone is not None:
                self.scheduler_backbone.step()

            # Collect LRs for logging
            head_lr     = self.optimiser_head.param_groups[0]["lr"]
            backbone_lr = (
                self.optimiser_backbone.param_groups[0]["lr"]
                if self.optimiser_backbone is not None else 0.0
            )
            arcface_lr  = self.optimiser_head.param_groups[-1]["lr"]

            eval_metrics = {}
            if epoch % cfg.eval_every == 0:
                eval_metrics = self._evaluate(gallery_loader, query_loader)

            elapsed = time.time() - t0
            nan_str    = f"  NaN:{self._nan_count}" if self._nan_count else ""
            recall_str = (
                f"  R@1={eval_metrics.get('recall@1', 0):.4f}"
                f"  R@5={eval_metrics.get('recall@5', 0):.4f}"
                if eval_metrics else ""
            )
            print(
                f"Epoch {epoch:3d}/{cfg.epochs}"
                f"  loss={train_loss:.4f}{recall_str}"
                f"  s={self.arcface.s:.1f}  m={self.arcface.m:.3f}"
                f"  lr_bb={backbone_lr:.1e}"
                f"  lr_head={head_lr:.2e}"
                f"  t={elapsed:.0f}s{nan_str}"
            )

            row = {
                "epoch":       epoch,
                "train_loss":  round(train_loss, 6),
                "recall@1":    round(eval_metrics.get("recall@1", 0.0), 6),
                "recall@5":    round(eval_metrics.get("recall@5", 0.0), 6),
                "arcface_s":   round(self.arcface.s, 4),
                "arcface_m":   round(self.arcface.m, 4),
                "nan_batches": self._nan_count,
                "lr_backbone": backbone_lr,
                "lr_head":     head_lr,
                "lr_arcface":  arcface_lr,
            }
            self._log_metrics(row)

            r1 = eval_metrics.get("recall@1", 0.0)
            if r1 > self.best_recall and not math.isnan(train_loss):
                self.best_recall = r1
                self._save_checkpoint("best.pt", row)
                import shutil
                weights_out = Path(cfg.weights_out)
                weights_out.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy(self.run_dir / "best.pt", weights_out)
                print(f"  New best  R@1={r1:.4f}  -> {weights_out}")

            if epoch % cfg.save_every == 0:
                self._save_checkpoint(f"epoch_{epoch:03d}.pt", row)

        print(f"\n{'='*60}")
        print(f"Training complete  Best R@1: {self.best_recall:.4f}")
        print(f"Weights: {cfg.weights_out}")
        print(f"{'='*60}")