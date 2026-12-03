import json
import yaml
import numpy as np
from pathlib import Path


class ExperimentLogger:
    def __init__(self, root: Path):
        self.root = Path(root)
        self.folds_dir = self.root / "folds"
        self.folds_dir.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------
    # Metadata
    # ------------------------------------------------------------
    def save_config(self, cfg):
        with open(self.root / "config.yaml", "w") as f:
            yaml.safe_dump(cfg, f)

    def save_model_info(self, model_info: dict):
        with open(self.root / "model_info.json", "w") as f:
            json.dump(model_info, f, indent=2)

    def save_system_info(self, system_info: dict):
        with open(self.root / "system_info.json", "w") as f:
            json.dump(system_info, f, indent=2)

    # ------------------------------------------------------------
    # Per-fold results
    # ------------------------------------------------------------
    def save_fold(
        self,
        fold_id: int,
        scores,
        labels,
        failures,
        timings,
        failure_reasons=None,
        threshold=None,
        metrics=None,   # ← NEW
    ):
        fold_dir = self.folds_dir / f"fold_{fold_id}"
        fold_dir.mkdir(exist_ok=True)

        np.save(fold_dir / "scores.npy", scores)
        np.save(fold_dir / "labels.npy", labels)
        np.save(fold_dir / "failures.npy", failures)

        if failure_reasons is not None:
            np.save(
                fold_dir / "failure_reasons.npy",
                np.asarray(failure_reasons, dtype=object),
                allow_pickle=True,
            )

        if threshold is not None:
            with open(fold_dir / "threshold.json", "w") as f:
                json.dump({"threshold": float(threshold)}, f, indent=2)

        if metrics is not None:
            with open(fold_dir / "metrics.json", "w") as f:
                json.dump(metrics, f, indent=2)

        with open(fold_dir / "timings.json", "w") as f:
            json.dump(timings, f, indent=2)

    # ------------------------------------------------------------
    # Summary
    # ------------------------------------------------------------
    def save_summary(self, summary: dict):
        with open(self.root / "summary.json", "w") as f:
            json.dump(summary, f, indent=2)
