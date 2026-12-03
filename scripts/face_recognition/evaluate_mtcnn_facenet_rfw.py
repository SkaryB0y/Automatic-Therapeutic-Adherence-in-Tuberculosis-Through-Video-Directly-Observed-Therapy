from pathlib import Path
from datetime import datetime
import numpy as np

from common.utils.config import load_config
from common.utils.experiment_logger import ExperimentLogger
from common.utils.experiment_metadata import get_system_info

from face_recognition.detectors.mtcnn import MTCNNDetector
from face_recognition.recognizers.facenet import FaceNetRecognizer
from face_recognition.datasets.rfw import RFWDataset
from face_recognition.pipelines.verification import FaceVerificationPipeline
from face_recognition.evaluation.evaluate_rfw import evaluate_rfw


# ------------------------------------------------------------------
# Resolve project root
# ------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parents[1]

# ------------------------------------------------------------------
# Load configuration
# ------------------------------------------------------------------
config_path = PROJECT_ROOT / "configs" / "face_recognition" / "mtcnn_facenet_rfw.yaml"
cfg = load_config(str(config_path))

dataset_root = PROJECT_ROOT / cfg["dataset"]["root"]
races = cfg["dataset"]["races"]
experiment_name = cfg["experiment_name"]
threshold_strategy = cfg["evaluation"].get(
    "threshold_strategy", "per_fold_optimal"
)

# ------------------------------------------------------------------
# Create unique run directory
# ------------------------------------------------------------------
run_id = datetime.now().strftime("%Y%m%d_%H%M%S")

run_dir = (
    PROJECT_ROOT
    / cfg["output"]["root"]
    / "rfw"
    / experiment_name
    / run_id
)

# Ensure base directory exists
run_dir.mkdir(parents=True, exist_ok=True)

# ------------------------------------------------------------------
# Build detector & recognizer (SERVICE-BASED)
# ------------------------------------------------------------------
detector = MTCNNDetector(
    service_url=cfg["services"]["mtcnn_url"]
)

recognizer = FaceNetRecognizer(
    service_url=cfg["services"]["facenet_url"]
)

pipeline = FaceVerificationPipeline(
    detector=detector,
    recognizer=recognizer,
)

# ------------------------------------------------------------------
# Global metadata (saved once)
# ------------------------------------------------------------------
global_logger = ExperimentLogger(run_dir)

global_logger.save_config(cfg.to_dict())

global_logger.save_model_info(
    {
        "detector": "MTCNN (FastAPI service)",
        "recognizer": "FaceNet (FastAPI service)",
        "execution": "remote",
        "dataset": "RFW",
        "races": races,
        "evaluation_protocol": threshold_strategy,
    }
)

global_logger.save_system_info(
    get_system_info(device=None)
)

# ------------------------------------------------------------------
# Run evaluation PER RACE (separate logger per race)
# ------------------------------------------------------------------

# ------------------------------------------------------------------
# Run evaluation PER RACE
# ------------------------------------------------------------------

race_results = {}

try:

    for race in races:

        print("\n===================================")
        print(f"Evaluating RFW Subset: {race}")
        print("===================================")

        # ----------------------------------------------------------
        # Race-specific folder
        # ----------------------------------------------------------
        race_dir = run_dir / race
        race_dir.mkdir(parents=True, exist_ok=True)

        race_logger = ExperimentLogger(race_dir)

        race_logger.save_config(cfg.to_dict())
        race_logger.save_model_info(
            {
                "detector": "MTCNN (FastAPI service)",
                "recognizer": "FaceNet (FastAPI service)",
                "execution": "remote",
                "dataset": "RFW",
                "race": race,
                "evaluation_protocol": threshold_strategy,
            }
        )
        race_logger.save_system_info(
            get_system_info(device=None)
        )

        dataset = RFWDataset(
            root=str(dataset_root),
            race=race
        )

        assert len(dataset.folds) == cfg["evaluation"]["folds"]

        mean_acc, std_acc = evaluate_rfw(
            dataset=dataset,
            pipeline=pipeline,
            logger=race_logger,
        )

        race_results[race] = {
            "mean_accuracy": float(mean_acc),
            "std_accuracy": float(std_acc),
        }

        print(
            f"{race} Accuracy (10-fold): "
            f"{mean_acc:.4f} ± {std_acc:.4f}"
        )

    # ------------------------------------------------------------------
    # Global Bias Summary
    # ------------------------------------------------------------------
    accuracies = [v["mean_accuracy"] for v in race_results.values()]

    max_acc = float(np.max(accuracies))
    min_acc = float(np.min(accuracies))

    disparity = max_acc - min_acc
    disparity_ratio = min_acc / (max_acc + 1e-8)

    global_summary = {
        "dataset": "RFW",
        "per_race": race_results,
        "max_accuracy": max_acc,
        "min_accuracy": min_acc,
        "accuracy_disparity": disparity,
        "accuracy_disparity_ratio": disparity_ratio,
        "evaluation_protocol": threshold_strategy,
    }

    global_logger.save_summary(global_summary)

    print("\n===================================")
    print("RFW GLOBAL SUMMARY")
    print("===================================")
    print(f"Max Accuracy: {max_acc:.4f}")
    print(f"Min Accuracy: {min_acc:.4f}")
    print(f"Disparity: {disparity:.4f}")
    print(f"Disparity Ratio: {disparity_ratio:.4f}")

except Exception as e:

    global_logger.save_summary(
        {
            "status": "failed",
            "error": str(e),
        }
    )
    raise