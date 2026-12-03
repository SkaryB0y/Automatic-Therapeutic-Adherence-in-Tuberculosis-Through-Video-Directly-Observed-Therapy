from pathlib import Path
from datetime import datetime

from common.utils.config import load_config
from common.utils.experiment_logger import ExperimentLogger
from common.utils.experiment_metadata import (
    get_system_info,
)

from face_recognition.detectors.retina_face import RetinaFaceDetector
from face_recognition.recognizers.mobileface import MobileFaceRecognizer
from face_recognition.datasets.lfw import LFWDataset
from face_recognition.pipelines.verification import FaceVerificationPipeline
from face_recognition.evaluation.evaluate_lfw import evaluate_lfw


# ------------------------------------------------------------------
# Load configuration (MOBILEFACE CONFIG)
# ------------------------------------------------------------------
cfg = load_config("configs/face_recognition/retina_mobile_lfw.yaml")

# ------------------------------------------------------------------
# Create unique run directory
# ------------------------------------------------------------------
run_id = datetime.now().strftime("%Y%m%d_%H%M%S")
run_dir = Path(
    f"experiments/face_recognition/lfw/retina_mobileface/{run_id}"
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

assert len(dataset.pairs) == 10, "LFW must have 10 folds"

# ------------------------------------------------------------------
# Build detector & recognizer (SERVICE-BASED)
# ------------------------------------------------------------------
detector = RetinaFaceDetector(
    service_url=cfg["services"]["retina_face_url"],
)

recognizer = MobileFaceRecognizer(
    service_url=cfg["services"]["mobileface_url"],
)

pipeline = FaceVerificationPipeline(
    detector=detector,
    recognizer=recognizer,
    log_failures=True,
)

# ------------------------------------------------------------------
# Save config & metadata
# ------------------------------------------------------------------
logger.save_config(cfg.to_dict())

logger.save_model_info(
    {
        "detector": "RetinaFace (FastAPI service)",
        "recognizer": "MobileFaceNet (FastAPI service)",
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
        threshold=None,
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
