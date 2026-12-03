from pathlib import Path
import numpy as np
import json
import yaml


# ============================================================
# Required files for a valid RUN (global level)
# ============================================================
REQUIRED_RUN_FILES = {
    "summary.json",
    "model_info.json",
    "system_info.json",
    "config.yaml",
}


# ============================================================
# Resolve project root
# ============================================================
current = Path(__file__).resolve()

PROJECT_ROOT = None
for parent in current.parents:
    if parent.name == "src":
        PROJECT_ROOT = parent.parent
        break

if PROJECT_ROOT is None:
    raise RuntimeError("Could not locate project root (folder containing 'src')")


# ============================================================
# RFW Experiment Root
# ============================================================
EXPERIMENT_ROOT = (
    PROJECT_ROOT
    / "experiments"
    / "face_recognition"
    / "rfw"
)

if not EXPERIMENT_ROOT.exists():
    raise FileNotFoundError(
        f"Experiment root not found: {EXPERIMENT_ROOT}"
    )


# ============================================================
# Safe JSON loader
# ============================================================
def _safe_json(path: Path):
    if path.exists():
        with open(path) as f:
            return json.load(f)
    return None


# ============================================================
# Safe NumPy loader (fix allow_pickle crash)
# ============================================================
def _safe_np_load(path: Path):
    try:
        return np.load(path)
    except ValueError:
        # fallback for object arrays
        return np.load(path, allow_pickle=True)


# ============================================================
# Load folds inside a race directory
# ============================================================
def _load_folds(race_dir: Path):

    folds = []
    folds_root = race_dir / "folds"

    if not folds_root.exists():
        return folds

    for fold_dir in sorted(folds_root.glob("fold_*")):

        if not fold_dir.is_dir():
            continue

        scores_path = fold_dir / "scores.npy"
        labels_path = fold_dir / "labels.npy"

        if not scores_path.exists() or not labels_path.exists():
            continue  # skip incomplete fold

        fold = {}

        fold["scores"] = _safe_np_load(scores_path)
        fold["labels"] = _safe_np_load(labels_path)

        failures_path = fold_dir / "failures.npy"
        if failures_path.exists():
            fold["failures"] = _safe_np_load(failures_path)

        failure_reasons_path = fold_dir / "failure_reasons.npy"
        if failure_reasons_path.exists():
            fold["failure_reasons"] = _safe_np_load(failure_reasons_path)

        fold["timings"] = _safe_json(fold_dir / "timings.json")

        threshold_data = _safe_json(fold_dir / "threshold.json")
        if threshold_data is not None:
            fold["threshold"] = threshold_data.get("threshold")

        metrics_data = _safe_json(fold_dir / "metrics.json")
        if metrics_data is not None:
            fold["metrics"] = metrics_data

        folds.append(fold)

    return folds


# ============================================================
# Load single pipeline run (RFW version)
# ============================================================
def load_run(run_dir: Path):

    summary = _safe_json(run_dir / "summary.json")
    model_info = _safe_json(run_dir / "model_info.json")
    system_info = _safe_json(run_dir / "system_info.json")

    with open(run_dir / "config.yaml") as f:
        config = yaml.safe_load(f)

    races = {}

    for race_dir in run_dir.iterdir():

        if not race_dir.is_dir():
            continue

        if race_dir.name.startswith("."):
            continue

        if race_dir.name == "folds":
            continue

        race_summary_path = race_dir / "summary.json"
        folds_root = race_dir / "folds"

        if not race_summary_path.exists() or not folds_root.exists():
            continue

        races[race_dir.name] = {
            "summary": _safe_json(race_summary_path),
            "folds": _load_folds(race_dir),
        }

    return {
        "global_summary": summary,
        "model_info": model_info,
        "system_info": system_info,
        "config": config,
        "races": races,
    }


# ============================================================
# Validate global run
# ============================================================
def is_valid_run(run_dir: Path) -> bool:
    return all((run_dir / f).exists() for f in REQUIRED_RUN_FILES)


# ============================================================
# Load all pipelines (RFW)
# Output label: <pipeline_name>_<race>
# ============================================================
def load_all_pipelines_rfw():

    pipelines = {}

    for pipeline_dir in EXPERIMENT_ROOT.iterdir():

        if not pipeline_dir.is_dir():
            continue

        pipeline_name = pipeline_dir.name
        # Remove trailing "_rfw" if present
        if pipeline_name.endswith("_rfw"):
            pipeline_name = pipeline_name[:-4]

        valid_runs = [
            run_dir
            for run_dir in pipeline_dir.iterdir()
            if run_dir.is_dir() and is_valid_run(run_dir)
        ]

        if not valid_runs:
            continue

        valid_runs.sort(key=lambda p: p.name)
        latest_run = valid_runs[-1]

        run_data = load_run(latest_run)

        # --------------------------------------------------------
        # Flatten per race
        # Key = pipeline + race
        # --------------------------------------------------------
        for race_name, race_data in run_data["races"].items():

            key = f"{pipeline_name}_{race_name}"

            pipelines[key] = {
                "pipeline": pipeline_name,
                "race": race_name,
                "global_summary": run_data["global_summary"],
                "model_info": run_data["model_info"],
                "system_info": run_data["system_info"],
                "config": run_data["config"],
                "summary": race_data["summary"],
                "folds": race_data["folds"],
            }

    return pipelines