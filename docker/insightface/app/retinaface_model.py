import numpy as np
import onnxruntime as ort
from insightface.app import FaceAnalysis
from insightface.utils.face_align import norm_crop


class RetinaFaceModel:
    """
    RetinaFace detector + aligner (InsightFace buffalo_l).

    GPU-only execution.
    If CUDA is unavailable, service must crash at startup.
    """

    DET_SIZE = (640, 640)
    OUTPUT_SIZE = 112

    def __init__(self):

        providers = ort.get_available_providers()
        if "CUDAExecutionProvider" not in providers:
            raise RuntimeError(
                f"CUDAExecutionProvider not available. Found: {providers}"
            )

        self.app = FaceAnalysis(
            name="buffalo_l",
            providers=["CUDAExecutionProvider"],
        )

        self.app.prepare(
            ctx_id=0,
            det_size=self.DET_SIZE,
        )

        self.det_model = self.app.models.get("detection")

    # ------------------------------------------------------------
    # Detection + Alignment
    # ------------------------------------------------------------
    def detect_and_align(self, image_np: np.ndarray):
        """
        Args:
            image_np: np.ndarray [H, W, 3] uint8 RGB

        Returns:
            aligned_face (np.ndarray | None)
            status (str):
                - "ok"
                - "detector_fail"
                - "alignment_fail"
            det_score (float): InsightFace's detection confidence for the
                selected face (0.0 when detection failed entirely). Not
                consumed by the pairwise-verification callers — added for
                the adherence-confirmation frame-selection/diagnostic
                stages, which rank/annotate frames by this score.
            bbox (list[float, 4] | None): [x1,y1,x2,y2] in the *original*
                image's pixel space (same space as face.kps, which feeds
                norm_crop against image_np directly). None only when
                detection itself found no face — still populated when
                detection succeeded but alignment subsequently failed,
                since that's a real, useful diagnostic signal ("found a
                face, couldn't align it").
        """

        # Validate input
        if not isinstance(image_np, np.ndarray):
            return None, "detector_fail", 0.0, None

        if image_np.ndim != 3 or image_np.shape[2] != 3:
            return None, "detector_fail", 0.0, None

        if image_np.dtype != np.uint8:
            return None, "detector_fail", 0.0, None

        # --------------------------------------------------------
        # Detection
        # --------------------------------------------------------
        try:
            faces = self.app.get(image_np)
        except Exception:
            return None, "detector_fail", 0.0, None

        if not faces:
            return None, "detector_fail", 0.0, None

        # Select highest confidence face (primary criterion)
        faces = sorted(
            faces,
            key=lambda f: f.det_score,
            reverse=True,
        )

        face = faces[0]
        det_score = float(face.det_score)
        bbox = [float(v) for v in face.bbox]

        # --------------------------------------------------------
        # Alignment
        # --------------------------------------------------------
        try:
            aligned = norm_crop(
                image_np,
                face.kps,
                image_size=self.OUTPUT_SIZE,
            )
        except Exception:
            return None, "alignment_fail", det_score, bbox

        if aligned is None:
            return None, "alignment_fail", det_score, bbox

        if aligned.shape != (self.OUTPUT_SIZE, self.OUTPUT_SIZE, 3):
            return None, "alignment_fail", det_score, bbox

        # Normalize to float32 [0,1]
        aligned = aligned.astype(np.float32) / 255.0

        return aligned, "ok", det_score, bbox
