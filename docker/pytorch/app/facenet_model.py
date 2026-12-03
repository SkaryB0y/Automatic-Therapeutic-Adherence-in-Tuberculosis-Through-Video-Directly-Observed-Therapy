import torch
import torch.nn.functional as F
from facenet_pytorch import InceptionResnetV1


class FaceNetModel:
    """
    FaceNet embedding extractor using facenet-pytorch.
    """

    def __init__(self, device: torch.device):
        self.device = device
        self.model = InceptionResnetV1(
            pretrained="vggface2",
            classify=False,
        ).to(self.device)

        self.model.eval()

        print(f"[FaceNet] Model loaded on {self.device}")

    @torch.no_grad()
    def extract_embedding(self, face_tensor: torch.Tensor) -> torch.Tensor:
        """
        Args:
            face_tensor: torch.Tensor [1, 3, 112, 112]

        Returns:
            torch.Tensor [1, 512], L2-normalized
        """

        if face_tensor.dim() != 4:
            raise ValueError("Expected tensor shape [1, 3, 112, 112]")

        face_tensor = face_tensor.to(self.device)

        emb = self.model(face_tensor)      # [1, 512]
        emb = F.normalize(emb, dim=1)

        return emb
