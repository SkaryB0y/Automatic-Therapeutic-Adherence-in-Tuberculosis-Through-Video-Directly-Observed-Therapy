# Datasets and external assets

This repository contains **code only**. No datasets, recordings, face galleries or trained weights are included. This file lists where each external dataset or pretrained asset can be obtained from its original source, and the folder layout the code expects under `data/` and `weights/` (both git-ignored).

Each dataset has its own licence or access terms. Read and follow them. Some require a registration or a signed agreement, and some forbid redistribution or derived releases.

## Face recognition

| Dataset | Used for | Original source | Access |
|---|---|---|---|
| **LFW** (Labeled Faces in the Wild) | Face verification benchmark (10 folds) | <http://vis-www.cs.umass.edu/lfw/> (Huang et al., UMass Amherst) | Public. The code reads the Kaggle copy (<https://www.kaggle.com/datasets/jessicali9530/lfw-dataset>), which provides `pairs.csv`. |
| **RFW** (Racial Faces in-the-Wild) | Verification and fairness across four ethnic groups | <http://www.whdeng.cn/RFW/index.html>, test set at <http://www.whdeng.cn/RFW/testing.html> (Wang and Deng, ICCV 2019) | Access must be requested from the authors. |

Expected layout:

```
data/face_recognition/LFW/        images/, pairs.csv
data/face_recognition/RFW/        images/, African_pairs.txt, Asian_pairs.txt,
                                  Caucasian_pairs.txt, Indian_pairs.txt
```

## Medication classification

| Dataset | Used for | Original source | Access |
|---|---|---|---|
| **ePillID** | Pill retrieval/classification (consumer and reference images) | <https://github.com/usuyama/ePillID-benchmark> (Usuyama et al., CVPRW 2020) | Public, released for research use only. |
| **NIH RxImage / C3PI** | Source of the reference pill images behind ePillID; also used in the detector training set | <https://catalog.data.gov/dataset/computational-photography-project-for-pill-identification-c3pi> | Public (project sunset in 2018). Check the catalog entry for the licence (ODbL is listed). |
| **FDA National Drug Code (NDC) Directory** | Mapping pills to NDC codes | <https://www.fda.gov/drugs/drug-approvals-and-databases/national-drug-code-directory> and the API at <https://open.fda.gov/apis/drug/ndc> | Public, updated daily. |

The pill detector (YOLO26 / RT-DETR) was trained on the **Pills Detection Dataset** from Kaggle: <https://www.kaggle.com/datasets/alexanderyyy/pills-detection-dataset>. It is a single-class (`pill`), YOLO-format dataset of about 12,000 images that its uploader merged from several sources (its `content.md` lists them). Download it from Kaggle and extract it to `data/medication_classification/segmentation/Kaggle_1/`. It is licensed under [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/): attribution is required, commercial use is not allowed, and adaptations must be shared under the same licence. Because it merges other datasets, their terms may also apply:

| Component (as named in the dataset's `content.md`) | Original source |
|---|---|
| NIH-Pill-rximage | NIH RxImage, see above |
| Ultralytics-medical-pills | <https://docs.ultralytics.com/datasets/detect/medical-pills> (AGPL-3.0) |
| VAIPE-mosaic, VAIPE-reannotated, VAIPE-test | VAIPE, paper: <https://arxiv.org/abs/2303.09782> |
| Personal-*, Personal_mosaics, Negatives, Various, pills-2602, pills-search | Contributed by the Kaggle uploader or taken from other sources. Origin is not documented in the dataset. |

Expected layout:

```
data/medication_classification/classification/ePillID_data/   (ePillID and generated retrieval/ and splits/)
data/medication_classification/segmentation/Kaggle_1/         (Kaggle Pills Detection Dataset)
```

## Ingestion (action) classification

| Dataset | Used for | Original source | Access |
|---|---|---|---|
| **NTU RGB+D 120** | Pre-training of the skeleton models (landmarks re-extracted with MediaPipe) | <https://rose1.ntu.edu.sg/dataset/actionRecognition/> (Liu et al., TPAMI 2019) | Registration and a signed release agreement are required. **Redistribution and derived datasets are not permitted without permission**, so the extracted landmark files (`data/ntu_mediapipe_landmarks/`) must not be published. Regenerate them with `scripts/ingestion_classification/extract_ntu_landmarks.py`. |

## VDOT dataset (not available)

The **VDOT** recordings (27 participants, 351 clips, protocol SOP-VDOT-01) used for fine-tuning and for all end-to-end adherence results are **private** and cannot be shared, as they contain identifiable video of human participants. Consequently:

- `data/adherence_confirmation/`, `data/vdot_mediapipe_landmarks/` and the patient face and pill galleries are not included.
- The end-to-end scripts (`scripts/adherence_confirmation/`) are provided so the method can be inspected and re-applied to your own recordings. They cannot be re-run on the original data.

## Pretrained models and third-party code

| Asset | Source | Notes |
|---|---|---|
| **2s-AGCN, ST-GCN++, PoseC3D checkpoints** (NTU initialisation) | OpenMMLab, downloaded automatically by `src/ingestion_classification/training/downloads.py`. Registry and model zoo: <https://github.com/open-mmlab/mmaction2> and <https://github.com/kennymckormick/pyskl> | Apache-2.0 projects. Note that the 2s-AGCN initialisation is the NTU60 X-Sub 2D checkpoint, not NTU120. |
| **EfficientNetV2-S, MobileNetV4-Conv-M, Swin-Small** (pill embedders) | `timm` backbones (`tf_efficientnetv2_s_in21k`, `mobilenetv4_conv_medium.e250_r384_in12k`, `swin_small_patch4_window7_224.ms_in22k`), downloaded from the Hugging Face hub | `timm` is Apache-2.0. Each pretrained weight tag has its own licence on its Hugging Face model card, and ImageNet-derived weights carry their own non-commercial caveats. Check the card for each tag. The fine-tuned embedders are not included. |
| **YOLOv5-Face** | <https://github.com/deepcam-cn/yolov5-face> | **GPL-3.0.** Not included in this repo. `docker/yolo/Dockerfile` expects it cloned to `./yolov5-face` before building. |
| **ArcFace / RetinaFace / MobileFaceNet** | InsightFace (`buffalo_l`, `buffalo_s`), downloaded on first run | Code is MIT, but the pretrained models are **for non-commercial research use only** (<https://github.com/deepinsight/insightface>). Contact InsightFace for a commercial licence. |
| **FaceNet and MTCNN** | `facenet-pytorch` pretrained weights | MIT code. Weights are downloaded by the library (VGGFace2, ported from David Sandberg's facenet). Check the upstream terms before redistributing. |
| **YOLO26 and RT-DETR** | Ultralytics | **AGPL-3.0** for the code and, per Ultralytics, for trained models and weights ([licensing](https://www.ultralytics.com/licensing)). The fine-tuned detector weights are not included. |
| **MediaPipe Holistic** | <https://github.com/google-ai-edge/mediapipe> | Apache-2.0 code. Used to extract the 27-node skeleton. |

## Trained weights

The checkpoints in `weights/` (pill embedders, detectors, fine-tuned skeleton models) are not included. They were trained on, or fine-tuned with, data that cannot be redistributed.
