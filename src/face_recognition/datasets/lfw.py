from pathlib import Path
from PIL import Image
import csv


class LFWDataset:
    """
    LFW dataset loader following the official View-2 protocol.
    Backward compatible with previous pipelines.
    """

    def __init__(
        self,
        root,
        images_subdir="images",
        pairs_file="pairs.csv",
    ):
        self.root = Path(root)
        self.images_dir = self.root / images_subdir
        self.pairs_file = self.root / pairs_file

        if not self.images_dir.exists():
            raise FileNotFoundError(
                f"LFW images directory not found: {self.images_dir}"
            )

        if not self.pairs_file.exists():
            raise FileNotFoundError(
                f"LFW pairs file not found: {self.pairs_file}"
            )

        self.pairs = self._load_pairs()

    def _load_pairs(self):
        """
        Returns:
            folds: List[List[Tuple]]
            Each fold contains 600 pairs:
              - 300 genuine
              - 300 impostor
        """
        folds = []

        with self.pairs_file.open(
            newline="", encoding="utf-8"
        ) as f:
            reader = csv.reader(f)
            next(reader, None)  # skip header if present

            rows = [
                [r.strip() for r in row if r.strip()]
                for row in reader
            ]

        if len(rows) % 600 != 0:
            raise ValueError(
                "Pairs file length must be a multiple of 600 "
                "(300 genuine + 300 impostor per fold)"
            )

        num_folds = len(rows) // 600

        for fold_idx in range(num_folds):
            fold_pairs = []
            start = fold_idx * 600

            # 300 genuine pairs
            for row in rows[start : start + 300]:
                name, i1, i2 = row
                fold_pairs.append((name, i1, name, i2, 1))

            # 300 impostor pairs
            for row in rows[start + 300 : start + 600]:
                n1, i1, n2, i2 = row
                fold_pairs.append((n1, i1, n2, i2, 0))

            folds.append(fold_pairs)
    
        if len(folds) != 10:
            raise ValueError(
                f"LFW must contain exactly 10 folds, got {len(folds)}"
            )

        return folds

    def get_image(self, person, idx):
        """
        Args:
            person: str
            idx: int or str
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
