import torch
from PIL import Image
import numpy as np
import requests

from face_recognition.detectors.yolo_face import YOLOFaceDetector
from face_recognition.recognizers.mobileface import MobileFaceRecognizer
from face_recognition.pipelines.verification import FaceVerificationPipeline


# ------------------------------------------------------------
# CONFIG
# ------------------------------------------------------------
IMG1_PATH = "data/face_recognition/LFW/images/Aaron_Eckhart/Aaron_Eckhart_0001.jpg"
IMG2_PATH = "data/face_recognition/LFW/images/George_W_Bush/George_W_Bush_0001.jpg"

YOLO_URL = "http://localhost:8006"
MOBILEFACE_URL = "http://localhost:8005"


# ------------------------------------------------------------
# Utilities
# ------------------------------------------------------------
def cosine(a: torch.Tensor, b: torch.Tensor) -> float:
    return torch.nn.functional.cosine_similarity(a, b, dim=0).item()


def inspect_face(face: torch.Tensor):
    print("\n[Detector Output]")
    print("Shape:", tuple(face.shape))
    print("Min:", face.min().item())
    print("Max:", face.max().item())
    print("Mean:", face.mean().item())
    print("Std:", face.std().item())

    print("Channel means:", face.mean(dim=(1,2)))
    print("Channel stds :", face.std(dim=(1,2)))

    assert face.shape == (3, 112, 112)

    if face.std().item() < 0.05:
        raise RuntimeError("Aligned face nearly constant — alignment broken")

    print("Detector OK")


def inspect_preprocessing(face: torch.Tensor):
    """
    Simulate expected MobileFace preprocessing.
    """

    print("\n[Preprocessing Simulation]")

    print("Input range:", face.min().item(), "to", face.max().item())

    # Expected normalization for ArcFace/MobileFace
    norm_face = (face - 0.5) / 0.5

    print("After normalization range:", norm_face.min().item(), "to", norm_face.max().item())
    print("After normalization mean:", norm_face.mean().item())
    print("After normalization std :", norm_face.std().item())

    print("Channel means (norm):", norm_face.mean(dim=(1,2)))
    print("Channel stds  (norm):", norm_face.std(dim=(1,2)))


def inspect_embedding(embedding: torch.Tensor):
    print("\n[Embedding]")
    print("Shape:", tuple(embedding.shape))
    norm = torch.norm(embedding).item()
    print("L2 norm:", norm)

    print("First 10 values:", embedding[:10])

    assert embedding.ndim == 1
    assert embedding.numel() == 512

    if not (0.95 <= norm <= 1.05):
        raise RuntimeError("Embedding not normalized")

    print("Embedding OK")


# ------------------------------------------------------------
# MAIN
# ------------------------------------------------------------
print("\n==============================")
print("YOLO + MOBILEFACE DEBUG")
print("==============================")


# ------------------------------------------------------------
# Load Images
# ------------------------------------------------------------
img1 = Image.open(IMG1_PATH).convert("RGB")
img2 = Image.open(IMG2_PATH).convert("RGB")

print("Image sizes:", img1.size, img2.size)


# ------------------------------------------------------------
# DETECTOR
# ------------------------------------------------------------
print("\n==============================")
print("DETECTOR TEST")
print("==============================")

detector = YOLOFaceDetector(service_url=YOLO_URL)

face1, s1 = detector.detect_and_align(img1)
face2, s2 = detector.detect_and_align(img2)

print("Status1:", s1)
print("Status2:", s2)

if face1 is None or face2 is None:
    raise RuntimeError("Detector failed")

inspect_face(face1)
inspect_preprocessing(face1)

inspect_face(face2)
inspect_preprocessing(face2)


# ------------------------------------------------------------
# RECOGNIZER
# ------------------------------------------------------------
print("\n==============================")
print("RECOGNIZER TEST")
print("==============================")

recognizer = MobileFaceRecognizer(service_url=MOBILEFACE_URL)

emb1, e1 = recognizer.extract_embedding(face1)
emb2, e2 = recognizer.extract_embedding(face2)

print("Embedding status1:", e1)
print("Embedding status2:", e2)

if emb1 is None or emb2 is None:
    raise RuntimeError("Embedding extraction failed")

inspect_embedding(emb1)
inspect_embedding(emb2)

same_sim = cosine(emb1, emb1)
diff_sim = cosine(emb1, emb2)

print("\nCosine (same image):", same_sim)
print("Cosine (different person):", diff_sim)

print("\nEmbedding difference norm:", torch.norm(emb1 - emb2).item())


# ------------------------------------------------------------
# FULL PIPELINE
# ------------------------------------------------------------
print("\n==============================")
print("FULL PIPELINE TEST")
print("==============================")

pipeline = FaceVerificationPipeline(
    detector=detector,
    recognizer=recognizer,
)

emb1_full, f1 = pipeline.process_image(img1)
emb2_full, f2 = pipeline.process_image(img2)

print("Pipeline status1:", f1)
print("Pipeline status2:", f2)

if emb1_full is None or emb2_full is None:
    raise RuntimeError("Pipeline failed")

pipe_same = cosine(emb1_full, emb1_full)
pipe_diff = cosine(emb1_full, emb2_full)

print("\nPipeline Cosine (same):", pipe_same)
print("Pipeline Cosine (different):", pipe_diff)

print("Pipeline embedding diff norm:", torch.norm(emb1_full - emb2_full).item())

print("\n==============================")
print("DEBUG COMPLETE")
print("==============================")