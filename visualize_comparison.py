from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image


DATA = Path("data_focus/testing")
OUTPUT = Path("visual_comparison")

MODELS = {
    "U-Net": Path("runs/UNet/predictions"),
    "nnU-Net": Path("runs/nnUNet/predictions"),
    "U-Net + MedSAM": Path("runs/UNet_MedSAM/predictions"),
    "DCD": Path("runs/DCD/predictions"),
    "UNet_FrozenBN": Path("runs/UNet_FrozenBN/predictions"),
    "UniMatch": Path("runs/UniMatch/predictions"),
    "EchoCare_Supervised": Path("runs/EchoCare_Supervised/predictions"),
    "EchoCare_UniMatch": Path("runs/EchoCare_UniMatch/predictions"),
    "Hybrid_Supervised": Path("runs/Hybrid_Supervised/predictions"),
    "Hybrid_UniMatch": Path("runs/Hybrid_UniMatch/predictions"),

}

OUTPUT.mkdir(parents=True, exist_ok=True)


def overlay(image, mask, alpha=0.4):
    result = image.astype(np.float32).copy()

    colors = {
        1: [255, 0, 0],     # Cardiac: red
        2: [0, 100, 255]    # Thorax: blue
    }

    for class_id, color in colors.items():
        region = mask == class_id

        result[region] = (
            (1 - alpha) * result[region]
            + alpha * np.array(color)
        )

    return result.astype(np.uint8)


for path in sorted((DATA / "imgs").glob("*.png")):

    image = np.asarray(Image.open(path).convert("RGB"))

    gt = np.asarray(
        Image.open(DATA / "masks" / path.name)
    )

    ncols = len(MODELS) + 2

    fig, axes = plt.subplots(
        1, ncols, figsize=(4 * ncols, 5)
    )
    axes[0].imshow(image)
    axes[0].set_title("Original")

    axes[1].imshow(overlay(image, gt))
    axes[1].set_title("Ground Truth")

    for index, (name, folder) in enumerate(
        MODELS.items(), start=2
    ):
        mask = np.asarray(
            Image.open(folder / path.name)
        )

        axes[index].imshow(overlay(image, mask))
        axes[index].set_title(name)

    for ax in axes:
        ax.axis("off")

    fig.suptitle(path.name)
    plt.tight_layout()

    fig.savefig(
        OUTPUT / path.name,
        dpi=150,
        bbox_inches="tight"
    )

    plt.close(fig)

    print(f"Saved {path.name}")

print(f"Visualizations saved to {OUTPUT}")