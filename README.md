# Video-Based Medication Adherence Confirmation

Dissertation code for a system that decides, from a short video, whether **the right patient took the right medication**. It combines three independent checks, and each one is also developed and benchmarked as its own research module.

| Leg | Question | Approach |
|-----|----------|----------|
| **Face recognition** | Is this the enrolled patient? | Face detector + embedding model, matched against a per-patient FAISS gallery |
| **Medication classification** | Is this the prescribed pill? | Pill detector + metric-learning embedder, matched by FAISS retrieval |
| **Ingestion classification** | Did the patient actually swallow it? | Skeleton-based action recognition on MediaPipe landmarks |

The final verdict (`adherence_confirmed`) is produced by `AdherencePipeline`. Each leg fails safe: if it finds nothing or errors, it reports a non-match instead of crashing the run.

## Modules

### 1. Face recognition
Every detector/recognizer combination is evaluated on two benchmarks:

- **Detectors:** MTCNN, RetinaFace, YOLO-face
- **Recognizers:** FaceNet, ArcFace, MobileFace
- **Datasets:** LFW (10-fold verification) and RFW (race-balanced, for fairness and disparity analysis)

That gives 18 configs in [configs/face_recognition/](configs/face_recognition/) and 18 evaluation scripts in [scripts/face_recognition/](scripts/face_recognition/). Analysis notebooks (accuracy, ROC/TAR, DET, FAR/FRR, per-race disparity, runtime and efficiency) are in [notebooks/face_recognition/](notebooks/face_recognition/), and their figures are exported as `fig01`–`fig18`.

### 2. Medication classification
- **Detectors:** YOLO26m and RT-DETR
- **Embedders:** EfficientNetV2, MobileNetV4 and Swin, trained with ArcFace and SupCon losses and a balanced sampler
- **Retrieval:** FAISS index over a gallery of reference pill images
- **Data:** ePillID, a Kaggle segmentation set and an NDC database

Code is in [src/medication_classification/](src/medication_classification/) and [scripts/pill_classification/](scripts/pill_classification/). The notebooks cover detection and embedding training, retrieval evaluation, end-to-end pipeline combinations, and per-model demos.

### 3. Ingestion classification
- **Landmarks:** MediaPipe pose, extracted from NTU RGB+D 120 and from the project's own VDOT videos
- **Models:** 2s-AGCN, ST-GCN++ and PoseC3D, trained with focal loss
- **Training stages:** NTU120 pre-training, then 3-class fine-tuning, then binary (intake / no intake) fine-tuning, then VDOT fine-tuning
- **Multi-model experiments:** cascades, inverted cascades and weighted ensembles, with weight sweeps (`sweep_ensemble_weights*.py`)

Code is in [src/ingestion_classification/](src/ingestion_classification/) and [scripts/ingestion_classification/](scripts/ingestion_classification/).

### 4. Adherence confirmation (integration)
[src/adherence_confirmation/](src/adherence_confirmation/) combines the three legs:

- `enrollment/`: per-patient face gallery (FAISS) and pill gallery
- `selection/`, `video/`: frame sampling and best-frame selection for face and pill
- `detection/`: wrist ROI, tiled pill detection and landmark tracking
- `pipeline/adherence_pipeline.py`: the orchestrator
- `diagnostics/`: annotated debug videos

The identity and medication thresholds are calibrated with `calibrate_identity_threshold.py` and `calibrate_pill_threshold.py`. The current pill threshold (0.30) rests on very few genuine examples and should be re-calibrated as data grows.

The system was evaluated end to end on a private set of **VDOT** (video directly observed therapy) recordings made with consenting volunteers, with clips varying in distance (close/medium/long), background, handheld vs. fixed camera and pill count. The recordings and everything derived from them (per-clip results, per-participant analyses, fine-tuning runs) are not published in this repository; only the code that produced them is. See [DATASETS.md](DATASETS.md).

## Data and weights

This repository contains **code only**. The datasets, the private VDOT recordings, the face and pill galleries and the trained weights are not included. [DATASETS.md](DATASETS.md) lists where each public dataset and pretrained model can be obtained, with its access terms and the folder layout the code expects.

## Repository layout

```
configs/        YAML experiment configs (face recognition)
docker/         One image per model family (insightface, pytorch, yolo, pill_*, ingestion)
docker-compose.yml  GPU microservices and training jobs
src/            Library code
  common/       Config, logging, timing, device and complexity utilities
  face_recognition/  medication_classification/  ingestion_classification/  adherence_confirmation/
scripts/        CLI entry points, grouped by module
notebooks/      Analysis notebooks and exported figures
experiments/    Run outputs (metrics, scores, configs, logs)
data/           Datasets (not versioned)
weights/        Model checkpoints and face gallery (not versioned)
```

## Architecture

Models run as FastAPI microservices on the GPU, orchestrated by [docker-compose.yml](docker-compose.yml). Clients in `src/*/inference/` call them over HTTP.

| Port | Service | Port | Service |
|------|---------|------|---------|
| 8001 | RetinaFace | 8013 | EfficientNetV2 embedder |
| 8002 | MTCNN | 8014 | MobileNetV4 embedder |
| 8003 | FaceNet | 8015 | Swin embedder |
| 8004 | ArcFace | 8020 | Landmark extractor |
| 8005 | MobileFace | 8021 | ST-GCN++ |
| 8006 | YOLO-face | 8022 | 2s-AGCN |
| 8010 | YOLO26 pill detector | 8023 | PoseC3D |
| 8011 | RT-DETR pill detector | | |

Training jobs (`*_train` services) share the same images.

## Usage

Start the services you need, then run a script. Scripts that call services by hostname must run inside the compose network.

```bash
# Build/start model services
docker compose up -d retinaface arcface_service yolo26_pill_service ingestion_landmark_service agcn2s_service

# Face recognition: evaluate one detector/recognizer pair
python scripts/face_recognition/evaluate_mtcnn_arcface_lfw.py

# Ingestion: full 3-stage 2s-AGCN training
docker compose run --rm agcn2s_train

# End-to-end adherence check on one video
docker compose run --rm mobilenetv4_service python scripts/adherence_confirmation/run_pipeline.py \
    --video /workspace/data/adherence_confirmation/videos/C001.mp4 \
    --patient_id 002 \
    --face_gallery /workspace/weights/face_gallery/patients.faiss \
    --pill_gallery_csv <gallery_patient_002.csv> \
    --pill_model mobilenetv4
```

`run_pipeline.py --help` lists all options. The ingestion leg uses a single model (2s-AGCN) by default. Pass `--ensemble` to use the 3-model ensemble. The ensemble beats every single model on the large benchmark test set, but it has not been validated on real-world footage, where domain shift may reduce its advantage. Other pipeline scripts: `run_pipeline_batch.py`, `run_pipeline_thirds_experiment.py`, `enroll_patient_face.py`, `build_patient_pill_gallery.py`.

## Experiments and results

Each run writes its config, metrics and logs to a timestamped folder under `experiments/<task>/<model>/`. Results are analysed in the notebooks, which are organised per module as `training_val/` (training curves) and `pipeline/` (test-set and end-to-end evaluation).

## Licence

The code in this repository is released under the [Apache License 2.0](LICENSE).

The repository does not include any third-party datasets, pretrained weights or model code, and those keep their own licences, which apply to anyone who downloads or runs them. In particular:

- **InsightFace** pretrained models (ArcFace, RetinaFace, MobileFaceNet) are for non-commercial research use only.
- **Ultralytics** (YOLO26, RT-DETR) is AGPL-3.0, including trained models and weights.
- **YOLOv5-Face** is GPL-3.0 and must be cloned separately.
- Datasets such as the Kaggle Pills Detection Dataset (CC BY-NC-SA 4.0), ePillID (research use only), NTU RGB+D 120 and RFW have their own terms.

See [DATASETS.md](DATASETS.md) for sources and terms.

## Status

All three legs and the integrated pipeline are implemented and evaluated. The private VDOT evaluation data is not part of this repository.
