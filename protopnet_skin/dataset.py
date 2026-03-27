from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import pandas as pd
from PIL import Image
from torch.utils.data import Dataset


@dataclass(frozen=True)
class ISICSample:
    image_path: Path
    label: int


class ISIC2016Dataset(Dataset):
    """
    ISIC 2016 dataset reader.

    Expects a split CSV with at least two columns:
      - image: image filename (with or without extension)
      - label: binary label (0=benign, 1=malignant)

    Example CSV row:
      ISIC_0000000,1
    """

    def __init__(
        self,
        image_dir: str | Path,
        split_csv: str | Path,
        transform: Callable | None = None,
        image_col: str = "image",
        label_col: str = "label",
    ) -> None:
        self.image_dir = Path(image_dir)
        self.transform = transform

        frame = pd.read_csv(split_csv)
        if image_col not in frame.columns or label_col not in frame.columns:
            raise ValueError(
                f"CSV must include columns '{image_col}' and '{label_col}'. "
                f"Found: {list(frame.columns)}"
            )

        self.samples: list[ISICSample] = []
        for _, row in frame.iterrows():
            stem = str(row[image_col])
            label = int(row[label_col])
            img_path = self._resolve_image_path(stem)
            self.samples.append(ISICSample(image_path=img_path, label=label))

    def _resolve_image_path(self, stem_or_name: str) -> Path:
        candidate = self.image_dir / stem_or_name
        if candidate.exists():
            return candidate

        for ext in (".jpg", ".jpeg", ".png", ".bmp"):
            alt = self.image_dir / f"{stem_or_name}{ext}"
            if alt.exists():
                return alt

        raise FileNotFoundError(
            f"Image '{stem_or_name}' not found under {self.image_dir}."
        )

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int):
        sample = self.samples[index]
        image = Image.open(sample.image_path).convert("RGB")
        if self.transform is not None:
            image = self.transform(image)
        return image, sample.label
