
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset


class FocusDataset(Dataset):
    def __init__(self, image_dir, mask_dir, scale=0.5):
        self.image_dir = Path(image_dir)
        self.mask_dir = Path(mask_dir)
        self.scale = scale

        self.images = sorted(self.image_dir.glob("*.png"))

        if not self.images:
            raise RuntimeError(
                f"No PNG images found in {self.image_dir}"
            )

        self.mask_files = []

        for image_path in self.images:
            mask_path = self.mask_dir / image_path.name

            if not mask_path.exists():
                raise FileNotFoundError(
                    f"Missing mask for {image_path.name}"
                )

            self.mask_files.append(mask_path)

    def __len__(self):
        return len(self.images)

    def __getitem__(self, index):
        image_path = self.images[index]
        mask_path = self.mask_files[index]

        image = Image.open(image_path).convert("RGB")
        mask = Image.open(mask_path).convert("L")

        if image.size != mask.size:
            raise ValueError(
                f"Image and mask dimensions differ: "
                f"{image_path.name}"
            )

        width, height = image.size

        new_width = max(1, int(width * self.scale))
        new_height = max(1, int(height * self.scale))

        image = image.resize(
            (new_width, new_height),
            Image.Resampling.BILINEAR
        )

        mask = mask.resize(
            (new_width, new_height),
            Image.Resampling.NEAREST
        )

        image_array = np.asarray(
            image, dtype=np.float32
        ).transpose(2, 0, 1) / 255.0

        mask_array = np.asarray(
            mask, dtype=np.uint8
        ).copy()

        # Pad image and mask to dimensions divisible by 16
        height, width = mask_array.shape

        pad_height = (16 - height % 16) % 16
        pad_width = (16 - width % 16) % 16

        # Pad image with black pixels
        image_array = np.pad(
            image_array,
            ((0, 0), (0, pad_height), (0, pad_width)),
            mode="constant",
            constant_values=0
        )

        # Pad mask with background class (0)
        mask_array = np.pad(
            mask_array,
            ((0, pad_height), (0, pad_width)),
            mode="constant",
            constant_values=0
        )


        # Preserve labels: 0=background, 1=cardiac, 2=thorax
        if not np.isin(mask_array, [0, 1, 2]).all():
            raise ValueError(
                f"Unexpected mask labels in {mask_path.name}"
            )

        return {
            "image": torch.from_numpy(image_array.copy()),
            "mask": torch.from_numpy(
                mask_array.astype(np.int64)
            )
        }

