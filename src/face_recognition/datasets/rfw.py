from pathlib import Path
from PIL import Image


class RFWDataset:
    """
    RFW dataset loader.
    One instance per race (African, Asian, Caucasian, Indian).
    Follows official 10-fold verification protocol.
    """

    def __init__(self, root, race):
        """
        Args:
            root: path to RFW directory
            race: "African", "Asian", "Caucasian", or "Indian"
        """
        self.root = Path(root)
        self.race = race

        self.images_dir = self.root / "images" / race
        self.pairs_file = self.root / f"{race}_pairs.txt"

        if not self.images_dir.exists():
            raise FileNotFoundError(
                f"RFW images directory not found: {self.images_dir}"
            )

        if not self.pairs_file.exists():
            raise FileNotFoundError(
                f"RFW pairs file not found: {self.pairs_file}"
            )

        self.folds = self._load_pairs()

    # ------------------------------------------------------------
    # Load 10 folds (600 pairs each)
    # ------------------------------------------------------------
    def _load_pairs(self):

        folds = []

        with self.pairs_file.open(encoding="utf-8") as f:
            lines = [
                l.strip().split()
                for l in f.readlines()
                if l.strip()
            ]

        if len(lines) % 600 != 0:
            raise ValueError(
                "RFW pairs file must be multiple of 600 "
                "(300 genuine + 300 impostor per fold)"
            )

        num_folds = len(lines) // 600

        for fold_idx in range(num_folds):
            fold_pairs = []
            start = fold_idx * 600

            # 300 genuine pairs
            for row in lines[start : start + 300]:
                name, i1, i2 = row
                fold_pairs.append((name, i1, name, i2, 1))

            # 300 impostor pairs
            for row in lines[start + 300 : start + 600]:
                n1, i1, n2, i2 = row
                fold_pairs.append((n1, i1, n2, i2, 0))

            folds.append(fold_pairs)

        if len(folds) != 10:
            raise ValueError(
                f"RFW must contain exactly 10 folds, got {len(folds)}"
            )

        return folds

    # ------------------------------------------------------------
    # Image Loader
    # ------------------------------------------------------------
    def get_image(self, person, idx):
        """
        Args:
            person: freebase ID (e.g., 'm.0b__05j')
            idx: image index (string or int)

        Returns:
            PIL.Image (RGB)
        """

        img_path = (
            self.images_dir
            / person
            / f"{person}_{int(idx):04d}.jpg"
        )

        if not img_path.exists():
            raise FileNotFoundError(img_path)

        return Image.open(img_path).convert("RGB")