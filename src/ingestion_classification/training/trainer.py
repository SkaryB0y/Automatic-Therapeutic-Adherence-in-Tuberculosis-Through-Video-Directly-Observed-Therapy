"""
src/ingestion_classification/training/trainer.py

Generic two-stage trainer for all three ingestion detection models
(ST-GCN++, PoseC3D, 2s-AGCN).

Follows the medication_classification Trainer pattern:
  - run_dir created at init, config.json written immediately
  - metrics.csv appended once per epoch
  - best.pt saved to run_dir and copied to weights_out on every improvement
  - Periodic checkpoints: epoch_XXX.pt

Additional logging vs medication_classification:
  - confusion_matrix_s{1|2}.npy + per_class_s{1|2}.json after each stage
  - summary.json with final best accs and total training time
"""

from __future__ import annotations

import csv
import json
import shutil
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable

import numpy as np
import torch
import torch.nn as nn
from torch.optim import Adam
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader
from tqdm import tqdm

from ingestion_classification.losses.focal import FocalLoss

_CLASS_NAMES = {
    "ntu120": [str(i) for i in range(120)],
    "3class": ["background", "eating", "drinking"],
    "binary": ["background", "intake"],
    "binary_direct": ["background", "intake"],
}


@dataclass
class TrainerConfig:
    model_name:    str   = "stgcnpp"
    n_classes:     int   = 3
    label_mode:    str   = "3class"
    window_size:   int   = 144
    epochs_stage1: int   = 10
    epochs_stage2: int   = 30
    lr_stage1:     float = 1e-3
    lr_stage2:     float = 1e-4
    batch_size:    int   = 32
    num_workers:   int   = 4
    gamma:         float = 2.0
    label_smoothing:          float = 0.0   # focal loss label smoothing ε (0 = off)
    b_weight_decay:           float = 0.0   # L2 penalty on AGCN learnable B matrices (0 = off)
    early_stopping_patience:  int   = 0     # stop if no improvement for N epochs (0 = off)
    early_stopping_min_delta: float = 0.001 # minimum improvement to reset patience counter
    grad_clip:     float = 0.0
    save_every:    int   = 5          # periodic checkpoint interval (epochs)
    use_amp:       bool  = True       # mixed precision — halves memory for 3D CNNs
    # "macro_f1" is the right criterion for imbalanced tasks (3class / binary).
    # Use "acc" for the balanced ntu120 run where accuracy is a fair metric.
    save_metric:   str   = "macro_f1"
    run_dir:       str   = "/workspace/experiments/ingestion/run"
    weights_out:   str   = "/workspace/weights"
    # Overrides ckpt_name()'s label_mode-derived filename when set — needed so a
    # fine-tune run (e.g. VDOT domain adaptation) doesn't clobber the existing
    # production checkpoint via the mid-training auto-copy in _run_stage() below.
    ckpt_filename_override: str | None = None

    def to_dict(self) -> dict:
        return asdict(self)

    def ckpt_name(self) -> str:
        """Checkpoint filename derived from label_mode (or ckpt_filename_override, if set)."""
        if self.ckpt_filename_override:
            return self.ckpt_filename_override
        _suffix = {
            "ntu120": "ntu120",
            "3class": "3class",
            "binary": "intake_binary",
        }
        return f"{self.model_name}_mediapipe_{_suffix.get(self.label_mode, self.label_mode)}.pth"

    def binary_ckpt_name(self) -> str:
        """Backward-compatible alias."""
        return f"{self.model_name}_mediapipe_intake_binary.pth"


class Trainer:
    """
    Two-stage trainer.

    Parameters
    ----------
    model            : model already placed on device
    config           : TrainerConfig
    device           : torch device
    freeze_stage1_fn : callable(model) — freezes all but Stage-1 layers
    forward_fn       : callable(model, x) → logits
    class_weights    : optional per-class weight tensor for FocalLoss
    """

    def __init__(
        self,
        model:            nn.Module,
        config:           TrainerConfig,
        device:           torch.device,
        freeze_stage1_fn: Callable[[nn.Module], None],
        forward_fn:       Callable[[nn.Module, torch.Tensor], torch.Tensor],
        class_weights:    torch.Tensor | None = None,
    ):
        self.model     = model
        self.config    = config
        self.device    = device
        self._freeze   = freeze_stage1_fn
        self._forward  = forward_fn
        self.criterion = FocalLoss(
            gamma=config.gamma,
            weight=class_weights.to(device) if class_weights is not None else None,
            label_smoothing=config.label_smoothing,
        )
        self.best_acc    = 0.0
        self._t_start    = time.time()
        self._global_ep  = 0       # epoch counter across both stages
        self.use_amp     = config.use_amp and device.type == "cuda"
        self.scaler      = torch.cuda.amp.GradScaler(enabled=self.use_amp)

        self.run_dir = Path(config.run_dir)
        self.run_dir.mkdir(parents=True, exist_ok=True)

        self._save_config()
        self._print_setup()

    # ── Public API ─────────────────────────────────────────────────────────────

    def fit(
        self,
        train_loader: DataLoader,
        val_loader:   DataLoader,
    ) -> dict[str, object]:
        """Run Stage 1 then Stage 2. Returns dict with best states."""

        # ── Stage 1 ───────────────────────────────────────────────────────────
        print(f"\n{'='*60}")
        print(f"Stage 1 — {self.config.epochs_stage1} epochs  "
              f"lr={self.config.lr_stage1}  (input + graph only)")
        print(f"{'='*60}")
        self._freeze(self.model)
        trainable = sum(p.numel() for p in self.model.parameters()
                        if p.requires_grad)
        print(f"Trainable parameters: {trainable/1e6:.2f}M")

        s1_acc, s1_state = self._run_stage(
            train_loader, val_loader,
            epochs=self.config.epochs_stage1,
            lr=self.config.lr_stage1,
            scheduler=None,
            tag="s1",
        )
        self.model.load_state_dict(s1_state)
        self._save_eval(val_loader, self.config.n_classes, "s1")

        # ── Stage 2 ───────────────────────────────────────────────────────────
        print(f"\n{'='*60}")
        print(f"Stage 2 — {self.config.epochs_stage2} epochs  "
              f"lr={self.config.lr_stage2}  (full fine-tuning, cosine LR)")
        print(f"{'='*60}")
        for p in self.model.parameters():
            p.requires_grad = True

        s2_acc, s2_state = self._run_stage(
            train_loader, val_loader,
            epochs=self.config.epochs_stage2,
            lr=self.config.lr_stage2,
            scheduler="cosine",
            tag="s2",
        )
        self.model.load_state_dict(s2_state)
        self._save_eval(val_loader, self.config.n_classes, "s2")

        # ── Final summary ──────────────────────────────────────────────────────
        total_min = (time.time() - self._t_start) / 60
        ckpt_path = str(Path(self.config.weights_out) / self.config.ckpt_name())
        summary = {
            "label_mode":          self.config.label_mode,
            "save_metric":         self.config.save_metric,
            "stage1_best_val_acc": round(s1_acc, 4),
            "stage2_best_val_acc": round(s2_acc, 4),
            "best_val_acc":        round(max(s1_acc, s2_acc), 4),
            "total_training_min":  round(total_min, 1),
            "run_dir":             str(self.run_dir),
            "weights_out":         ckpt_path,
        }
        with open(self.run_dir / "summary.json", "w") as f:
            json.dump(summary, f, indent=2)

        print(f"\n{'='*60}")
        print(f"Training complete  [{self.config.label_mode}]")
        print(f"  Stage-1 best val acc : {s1_acc:.4f}")
        print(f"  Stage-2 best val acc : {s2_acc:.4f}")
        print(f"  Save metric          : {self.config.save_metric}")
        print(f"  Total time           : {total_min:.1f} min")
        print(f"  Checkpoint           : {ckpt_path}")
        print(f"{'='*60}")

        return {
            "best_acc":        max(s1_acc, s2_acc),
            "best_state":      s2_state,
            "stage1_best_acc": s1_acc,
            "stage2_best_acc": s2_acc,
        }

    def save(self, state: dict, filename: str, extra: dict | None = None) -> Path:
        """Save a model checkpoint to weights_out/filename."""
        out_dir = Path(self.config.weights_out)
        out_dir.mkdir(parents=True, exist_ok=True)
        path    = out_dir / filename
        payload = {"model": state, "config": self.config.to_dict()}
        if extra:
            payload.update(extra)
        torch.save(payload, path)
        print(f"Saved: {path}")
        return path

    # ── Logging helpers (public so entrypoints can call them) ──────────────────

    def log_checkpoint_report(
        self, loaded: list[str], skipped: list[str]
    ) -> None:
        """Save the layer-loading report from load_pretrained() as JSON."""
        state = {**dict(self.model.named_parameters()),
                 **dict(self.model.named_buffers())}

        def numel(keys: list[str]) -> int:
            return sum(state[k].numel() for k in keys if k in state)

        total = sum(p.numel() for p in state.values())
        payload = {
            "loaded_count":       len(loaded),
            "loaded_params_M":    round(numel(loaded) / 1e6, 3),
            "skipped_count":      len(skipped),
            "skipped_params_M":   round(numel(skipped) / 1e6, 3),
            "transfer_ratio_pct": round(numel(loaded) / max(total, 1) * 100, 1),
            "loaded_layers":      sorted(loaded),
            "skipped_layers":     sorted(skipped),
        }
        with open(self.run_dir / "checkpoint_load.json", "w") as f:
            json.dump(payload, f, indent=2)

    def log_class_info(
        self,
        class_weights: torch.Tensor,
        counts:        np.ndarray,
    ) -> None:
        """Save class distribution and focal-loss weights as JSON."""
        names = _CLASS_NAMES.get(
            self.config.label_mode,
            [str(i) for i in range(self.config.n_classes)]
        )
        payload = {
            "label_mode":      self.config.label_mode,
            "class_names":     names,
            "class_counts":    counts.astype(int).tolist(),
            "class_weights":   class_weights.tolist(),
            "total_samples":   int(counts.sum()),
            "imbalance_ratio": round(
                float(counts.max()) / max(float(counts.min()), 1), 1
            ),
        }
        with open(self.run_dir / "class_info.json", "w") as f:
            json.dump(payload, f, indent=2)

    # ── Internal ───────────────────────────────────────────────────────────────

    def _save_config(self) -> None:
        total = sum(p.numel() for p in self.model.parameters())
        payload = {
            **self.config.to_dict(),
            "total_params":   total,
            "total_params_M": round(total / 1e6, 3),
            "device":         str(self.device),
        }
        with open(self.run_dir / "config.json", "w") as f:
            json.dump(payload, f, indent=2)

    def _print_setup(self) -> None:
        cfg = self.config
        total = sum(p.numel() for p in self.model.parameters())
        print(f"\n{'='*60}")
        print(f"Trainer -- {cfg.model_name}  [{cfg.label_mode}]")
        print(f"{'='*60}")
        print(f"  Device        : {self.device}  (AMP: {self.use_amp})")
        print(f"  Model params  : {total/1e6:.2f}M")
        print(f"  Stage 1       : {cfg.epochs_stage1} epochs  lr={cfg.lr_stage1}")
        print(f"  Stage 2       : {cfg.epochs_stage2} epochs  lr={cfg.lr_stage2}")
        print(f"  Batch size    : {cfg.batch_size}")
        print(f"  Focal gamma   : {cfg.gamma}  label_smoothing={cfg.label_smoothing}")
        print(f"  B weight decay: {cfg.b_weight_decay}")
        es = (f"patience={cfg.early_stopping_patience}  "
              f"min_delta={cfg.early_stopping_min_delta}"
              if cfg.early_stopping_patience > 0 else "off")
        print(f"  Early stopping: {es}")
        print(f"  Save metric   : {cfg.save_metric}")
        print(f"  Run dir       : {self.run_dir}")
        print(f"{'='*60}")

    def _run_stage(
        self,
        train_loader:  DataLoader,
        val_loader:    DataLoader,
        epochs:        int,
        lr:            float,
        scheduler:     str | None,
        tag:           str,
        freeze_fn:     Callable[[nn.Module], None] | None = None,
        freeze_epochs: int = 0,
    ) -> tuple[float, dict]:
        # When freeze_epochs > 0 we include ALL params in the optimizer so the
        # backbone params are already tracked when we unfreeze them mid-training.
        # Frozen params (requires_grad=False) produce no gradients and are skipped
        # by Adam automatically; their state is lazily initialised on first update.
        def _build_optimizer(lr: float) -> Adam:
            if self.config.b_weight_decay > 0.0:
                b_params     = [p for n, p in self.model.named_parameters()
                                if n.endswith(".B") and p.requires_grad]
                other_params = [p for n, p in self.model.named_parameters()
                                if not n.endswith(".B") and p.requires_grad]
                return Adam([
                    {"params": other_params},
                    {"params": b_params, "weight_decay": self.config.b_weight_decay},
                ], lr=lr)
            return Adam(
                filter(lambda p: p.requires_grad, self.model.parameters()), lr=lr
            )

        if freeze_fn is not None and freeze_epochs > 0:
            freeze_fn(self.model)
            print(f"\n[{tag}] Backbone FROZEN for epochs 1-{freeze_epochs}, "
                  f"head-only training")
            optimizer = Adam(self.model.parameters(), lr=lr)
        else:
            optimizer = _build_optimizer(lr)

        sched = CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-6) \
                if scheduler == "cosine" else None

        best_metric, best_acc, best_state = 0.0, 0.0, None
        es_best_metric = 0.0   # tracks best for early-stopping patience counter
        no_improve     = 0

        for ep in range(1, epochs + 1):
            if freeze_fn is not None and freeze_epochs > 0 and ep == freeze_epochs + 1:
                for p in self.model.parameters():
                    p.requires_grad = True
                print(f"\n[{tag}] Backbone UNFROZEN at epoch {ep}, "
                      f"full fine-tuning resumes")

            self._global_ep += 1
            t0 = time.time()

            tr_loss, tr_acc                        = self._train_epoch(train_loader, optimizer)
            va_loss, va_acc, va_f1, va_per_class  = self._validate(val_loader)
            elapsed                                = time.time() - t0
            current_lr                             = optimizer.param_groups[0]["lr"]

            if sched is not None:
                sched.step()

            metric_val = va_f1 if self.config.save_metric == "macro_f1" else va_acc
            is_best    = metric_val > best_metric
            if is_best:
                best_metric = metric_val
                best_acc    = va_acc
                best_state  = {k: v.clone()
                               for k, v in self.model.state_dict().items()}
                self._save_checkpoint("best.pt", {
                    "stage": tag, "epoch": ep,
                    "val_acc": va_acc, "val_f1": va_f1, "val_loss": va_loss,
                })
                weights_out = (
                    Path(self.config.weights_out) / self.config.ckpt_name()
                )
                weights_out.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy(self.run_dir / "best.pt", weights_out)

            # ── Early stopping patience counter ────────────────────────────────
            if metric_val > es_best_metric + self.config.early_stopping_min_delta:
                es_best_metric = metric_val
                no_improve     = 0
            else:
                no_improve += 1

            marker = "  ↑" if is_best else ""
            print(f"  [{tag}] ep {ep:3d}/{epochs}  "
                  f"train {tr_loss:.4f}/{tr_acc:.3f}  "
                  f"val {va_loss:.4f}/{va_acc:.3f}  f1={va_f1:.3f}  "
                  f"lr={current_lr:.2e}  ({elapsed:.0f}s){marker}")

            if (self.config.early_stopping_patience > 0
                    and no_improve >= self.config.early_stopping_patience):
                print(f"\n[{tag}] Early stopping at epoch {ep} "
                      f"(no improvement > {self.config.early_stopping_min_delta} "
                      f"for {no_improve} epochs)")
                break

            row: dict = {
                "stage":      tag,
                "epoch":      self._global_ep,
                "stage_ep":   ep,
                "train_loss": round(tr_loss, 6),
                "train_acc":  round(tr_acc, 6),
                "val_loss":   round(va_loss, 6),
                "val_acc":    round(va_acc, 6),
                "val_f1":     round(va_f1, 6),
                "lr":         current_lr,
                "elapsed_s":  round(elapsed, 1),
                "is_best":    int(is_best),
            }
            if self.config.n_classes <= 10:
                names = _CLASS_NAMES.get(
                    self.config.label_mode,
                    [str(i) for i in range(self.config.n_classes)]
                )
                for i, pc in enumerate(va_per_class):
                    name = names[i] if i < len(names) else str(i)
                    row[f"val_recall_{name}"]    = round(pc["recall"],    6)
                    row[f"val_precision_{name}"] = round(pc["precision"], 6)
                    row[f"val_f1_{name}"]        = round(pc["f1"],        6)
            self._log_metrics(row)

            if ep % self.config.save_every == 0:
                self._save_checkpoint(f"epoch_{self._global_ep:03d}.pt", {
                    "stage": tag, "epoch": ep, "val_acc": va_acc, "val_f1": va_f1,
                })

        return best_acc, best_state  # type: ignore[return-value]

    def _train_epoch(
        self, loader: DataLoader, optimizer: torch.optim.Optimizer
    ) -> tuple[float, float]:
        self.model.train()
        total_loss, correct, total = 0.0, 0, 0
        for x, y in tqdm(loader, desc="  train", leave=False):
            x, y = x.to(self.device), y.to(self.device)
            optimizer.zero_grad()
            with torch.cuda.amp.autocast(enabled=self.use_amp):
                logits = self._forward(self.model, x)
                loss   = self.criterion(logits, y)
            self.scaler.scale(loss).backward()
            if self.config.grad_clip > 0:
                self.scaler.unscale_(optimizer)
                nn.utils.clip_grad_norm_(
                    self.model.parameters(), self.config.grad_clip)
            self.scaler.step(optimizer)
            self.scaler.update()
            total_loss += loss.item() * y.size(0)
            correct    += (logits.detach().argmax(1) == y).sum().item()
            total      += y.size(0)
        return total_loss / max(total, 1), correct / max(total, 1)

    @torch.no_grad()
    def _validate(self, loader: DataLoader) -> tuple[float, float, float, list[dict]]:
        """Returns (loss, accuracy, macro_f1, per_class).

        per_class: list of length n_classes, each a dict with keys
                   recall, precision, f1, support.
        """
        self.model.eval()
        n_cls = self.config.n_classes
        total_loss, correct, total = 0.0, 0, 0
        cm = np.zeros((n_cls, n_cls), dtype=np.int64)

        for x, y in loader:
            x, y = x.to(self.device), y.to(self.device)
            with torch.cuda.amp.autocast(enabled=self.use_amp):
                logits = self._forward(self.model, x)
                total_loss += self.criterion(logits, y).item() * y.size(0)
            preds   = logits.argmax(1)
            correct += (preds == y).sum().item()
            total   += y.size(0)
            for t, p in zip(y.cpu().numpy(), preds.cpu().numpy()):
                cm[t, p] += 1

        acc = correct / max(total, 1)

        per_class: list[dict] = []
        f1s = []
        for i in range(n_cls):
            tp         = int(cm[i, i])
            fp         = int(cm[:, i].sum()) - tp
            fn         = int(cm[i, :].sum()) - tp
            denom_f1   = 2 * tp + fp + fn
            f1   = 2 * tp / denom_f1    if denom_f1    > 0 else 0.0
            prec = tp   / (tp + fp)      if (tp + fp)   > 0 else 0.0
            rec  = tp   / (tp + fn)      if (tp + fn)   > 0 else 0.0
            f1s.append(f1)
            per_class.append({"recall": rec, "precision": prec, "f1": f1,
                              "support": int(cm[i].sum())})
        macro_f1 = float(np.mean(f1s))

        return total_loss / max(total, 1), acc, macro_f1, per_class

    @torch.no_grad()
    def _save_eval(
        self, val_loader: DataLoader, n_classes: int, tag: str
    ) -> None:
        """Confusion matrix + per-class report on val after a stage."""
        self.model.eval()
        cm = np.zeros((n_classes, n_classes), dtype=np.int64)

        for x, y in val_loader:
            x, y  = x.to(self.device), y.to(self.device)
            preds = self._forward(self.model, x).argmax(1)
            for t, p in zip(y.cpu().numpy(), preds.cpu().numpy()):
                cm[t, p] += 1

        np.save(self.run_dir / f"confusion_matrix_{tag}.npy", cm)

        support   = cm.sum(axis=1)
        per_class = (cm.diagonal() / np.maximum(support, 1)).tolist()
        names     = _CLASS_NAMES.get(
            self.config.label_mode,
            [str(i) for i in range(n_classes)]
        )

        f1s = []
        for i in range(n_classes):
            tp    = int(cm[i, i])
            fp    = int(cm[:, i].sum()) - tp
            fn    = int(cm[i, :].sum()) - tp
            denom = 2 * tp + fp + fn
            f1s.append(round(2 * tp / denom, 4) if denom > 0 else 0.0)

        report = {
            "stage":        tag,
            "overall_acc":  round(float(cm.diagonal().sum() / max(cm.sum(), 1)), 4),
            "macro_f1":     round(float(np.mean(f1s)), 4),
            "per_class": [
                {
                    "class":    names[i] if i < len(names) else str(i),
                    "accuracy": round(per_class[i], 4),
                    "f1":       f1s[i],
                    "support":  int(support[i]),
                    "correct":  int(cm[i, i]),
                }
                for i in range(n_classes)
            ],
            "confusion_matrix": cm.tolist(),
        }
        with open(self.run_dir / f"per_class_{tag}.json", "w") as f:
            json.dump(report, f, indent=2)

        print(f"\n[eval/{tag}]  overall acc = {report['overall_acc']:.4f}  "
              f"macro f1 = {report['macro_f1']:.4f}")
        for row in report["per_class"]:
            print(f"  {row['class']:<14}  acc={row['accuracy']:.4f}  "
                  f"f1={row['f1']:.4f}  support={row['support']:,}")

    def _save_checkpoint(self, filename: str, metrics: dict) -> None:
        ckpt = {
            "global_epoch": self._global_ep,
            "model_state":  self.model.state_dict(),
            "metrics":      metrics,
            "config":       self.config.to_dict(),
        }
        torch.save(ckpt, self.run_dir / filename)

    def _log_metrics(self, row: dict) -> None:
        csv_path     = self.run_dir / "metrics.csv"
        write_header = not csv_path.exists()
        with open(csv_path, "a", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=row.keys())
            if write_header:
                writer.writeheader()
            writer.writerow(row)
