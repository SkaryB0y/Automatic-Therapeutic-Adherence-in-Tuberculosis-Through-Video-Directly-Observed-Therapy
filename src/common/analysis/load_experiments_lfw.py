from pathlib import Path
import numpy as np
import json
import yaml

REQUIRED_RUN_FILES = {
    "summary.json",
    "model_info.json",
    "system_info.json",
    "config.yaml",
}

current = Path(__file__).resolve()

PROJECT_ROOT = None
for parent in current.parents:
    if parent.name == "src":
        PROJECT_ROOT = parent.parent
        break

if PROJECT_ROOT is None:
    raise RuntimeError("Could not locate project root (folder containing 'src')")

EXPERIMENT_ROOT = (
    PROJECT_ROOT
    / "experiments"
    / "face_recognition"
    / "lfw"
)

if not EXPERIMENT_ROOT.exists():
    raise FileNotFoundError(
        f"Experiment root not found: {EXPERIMENT_ROOT}"
    )


# ------------------------------------------------------------
# Safe JSON loader
# ------------------------------------------------------------
def _safe_json(path: Path):
    if path.exists():
        with open(path) as f:
            return json.load(f)
    return None


# ------------------------------------------------------------
# Load single run
# ------------------------------------------------------------
def load_run(run_dir: Path):

    summary = _safe_json(run_dir / "summary.json")
    model_info = _safe_json(run_dir / "model_info.json")
    system_info = _safe_json(run_dir / "system_info.json")

    with open(run_dir / "config.yaml") as f:
        config = yaml.safe_load(f)

    folds = []

    folds_root = run_dir / "folds"
    if folds_root.exists():

        for fold_dir in sorted(folds_root.glob("fold_*")):

            fold = {}

            # Core arrays
            fold["scores"] = np.load(fold_dir / "scores.npy")
            fold["labels"] = np.load(fold_dir / "labels.npy")
            fold["failures"] = np.load(fold_dir / "failures.npy")

            # Optional arrays
            failure_reasons_path = fold_dir / "failure_reasons.npy"
            if failure_reasons_path.exists():
                fold["failure_reasons"] = np.load(
                    failure_reasons_path,
                    allow_pickle=True,
                )

            # Timings
            fold["timings"] = _safe_json(fold_dir / "timings.json")

            # Per-fold threshold (new format)
            threshold_data = _safe_json(fold_dir / "threshold.json")
            if threshold_data is not None:
                fold["threshold"] = threshold_data.get("threshold")

            # Per-fold metrics (new format)
            metrics_data = _safe_json(fold_dir / "metrics.json")
            if metrics_data is not None:
                fold["metrics"] = metrics_data

            folds.append(fold)

    return {
        "summary": summary,
        "model_info": model_info,
        "system_info": system_info,
        "config": config,
        "folds": folds,
    }


# ------------------------------------------------------------
# Validate run
# ------------------------------------------------------------
def is_valid_run(run_dir: Path) -> bool:
    return all((run_dir / f).exists() for f in REQUIRED_RUN_FILES)


# ------------------------------------------------------------
# Load all pipelines (CLEAN LABELS – NO TIMESTAMPS)
# ------------------------------------------------------------
def load_all_pipelines_lfw():

    pipelines = {}

    for pipeline_dir in EXPERIMENT_ROOT.iterdir():
        if not pipeline_dir.is_dir():
            continue

        pipeline_name = pipeline_dir.name

        # --------------------------------------------------------
        # Collect valid runs
        # --------------------------------------------------------
        valid_runs = [
            run_dir
            for run_dir in pipeline_dir.iterdir()
            if run_dir.is_dir() and is_valid_run(run_dir)
        ]

        if not valid_runs:
            continue

        # --------------------------------------------------------
        # Select latest run (by folder name timestamp)
        # --------------------------------------------------------
        latest_run = sorted(valid_runs)[-1]

        # --------------------------------------------------------
        # Key = pipeline name only (clean label)
        # --------------------------------------------------------
        pipelines[pipeline_name] = load_run(latest_run)

    return pipelines