import torch
from facenet_pytorch import MTCNN
from PIL import Image


class MTCNNServiceModel:
    """
    MTCNN face detector + aligner (service-side).
    """

    def __init__(self):
        self.device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )

        self.mtcnn = MTCNN(
            image_size=112,
            margin=14,
            select_largest=True,
            post_process=True,
            device=self.device,
        )

    def detect_and_align(self, image: Image.Image):

        try:
            face, prob = self.mtcnn(image, return_prob=True)
        except Exception:
            return None, "detector_fail"

        if face is None:
            return None, "detector_fail"

        # Filter low-confidence detections
        if prob is None or prob < 0.95:
            return None, "detector_fail"

        return face, "ok"
