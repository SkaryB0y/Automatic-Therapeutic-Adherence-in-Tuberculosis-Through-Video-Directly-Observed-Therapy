from pathlib import Path
from datetime import datetime
import numpy as np
from common.utils.config import load_config
from common.utils.experiment_logger import ExperimentLogger
from common.utils.experiment_metadata import (
    get_model_info,
    get_system_info,
)

from face_recognition.detectors.mtcnn import MTCNNDetector
from face_recognition.recognizers.mobileface import MobileFaceRecognizer
from face_recognition.datasets.lfw import LFWDataset
from face_recognition.pipelines.verification import FaceVerificationPipeline
from face_recognition.evaluation.evaluate_lfw import evaluate_lfw


# ------------------------------------------------------------------
# Load configuration
# ------------------------------------------------------------------
cfg = load_config("configs/face_recognition/mtcnn_mobile_lfw.yaml")

# NOTE:
# Device is no longer resolved locally for models,
# because detector & recognizer are service-based.
device = None
threshold = 0.65

# ------------------------------------------------------------------
# Create unique run directory
# ------------------------------------------------------------------
run_id = datetime.now().strftime("%Y%m%d_%H%M%S")
run_dir = Path(
    f"experiments/face_recognition/lfw/mtcnn_mobile/{run_id}"
)
logger = ExperimentLogger(run_dir)


# ------------------------------------------------------------------
# Build dataset
# ------------------------------------------------------------------
dataset = LFWDataset(
    root=cfg["dataset"]["root"],
    images_subdir=cfg["dataset"].get("images_subdir", "images"),
    pairs_file=cfg["dataset"].get("pairs_file", "pairs.csv"),
)

# Sanity check
assert len(dataset.pairs) == 10, "LFW must have 10 folds"


# ------------------------------------------------------------------
# Build detector & recognizer (SERVICE-BASED)
# ------------------------------------------------------------------
detector = MTCNNDetector(
    service_url=cfg["services"]["mtcnn_url"]
)

recognizer = MobileFaceRecognizer(
    service_url=cfg["services"]["mobileface_url"]
)

pipeline = FaceVerificationPipeline(
    detector=detector,
    recognizer=recognizer,
)


# ------------------------------------------------------------------
# Save config & metadata
# ------------------------------------------------------------------
logger.save_config(cfg.to_dict())

# Model info is now SERVICE-LEVEL (no local params)
logger.save_model_info(
    {
        "detector": "MTCNN (FastAPI service)",
        "recognizer": "Mobile FaceNet (FastAPI service)",
        "execution": "remote",
    }
)

logger.save_system_info(
    get_system_info(device=None)
)


# ------------------------------------------------------------------
# Run evaluation
# ------------------------------------------------------------------
try:
    mean_acc, std_acc = evaluate_lfw(
        dataset=dataset,
        pipeline=pipeline,
        logger=logger,
        threshold = threshold
    )

    print(
        f"LFW Accuracy (10-fold): "
        f"{mean_acc:.4f} ± {std_acc:.4f}"
    )

except Exception as e:
    logger.save_summary(
        {
            "status": "failed",
            "error": str(e),
        }
    )
    raise
