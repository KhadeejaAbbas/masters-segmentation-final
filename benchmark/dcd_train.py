import argparse
import csv
import os
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from PIL import Image
from torch.utils.data import Dataset, DataLoader
from benchmark.dcd import DCD


class FocusDataset(Dataset):

    def __init__(self, root, split, size=512):
        self.root = Path(root) / split
        self.files = sorted(
            (self.root / "imgs").glob("*.png")
        )
        self.size = size

        if not self.files:
            raise ValueError(f"No images in {self.root}")

    def __len__(self):
        return len(self.files)

    def __getitem__(self, index):

        path = self.files[index]

        image = Image.open(path).convert("RGB")
        mask = Image.open(
            self.root / "masks" / path.name
        )

        image = image.resize(
            (self.size, self.size),
            Image.Resampling.BILINEAR
        )

        mask = mask.resize(
            (self.size, self.size),
            Image.Resampling.NEAREST
        )

        image = np.array(image, dtype=np.float32) / 255.0
        mask = np.array(mask, dtype=np.int64)

        image = torch.from_numpy(
            image.transpose(2, 0, 1)
        )

        mask = torch.from_numpy(mask)

        return image, mask


def dice_loss(logits, target):

    probabilities = logits.softmax(dim=1)

    target = F.one_hot(
        target, num_classes=3
    ).permute(0, 3, 1, 2).float()

    probabilities = probabilities[:, 1:]
    target = target[:, 1:]

    intersection = (
        probabilities * target
    ).sum(dim=(0, 2, 3))

    denominator = (
        probabilities + target
    ).sum(dim=(0, 2, 3))

    dice = (
        2 * intersection + 1e-6
    ) / (denominator + 1e-6)

    return 1 - dice.mean()


def segmentation_loss(logits, target):

    return (
        F.cross_entropy(logits, target)
        + dice_loss(logits, target)
    )


@torch.no_grad()
def validate(model, loader, device):

    model.eval()

    scores = []

    for images, masks in loader:

        images = images.to(device)
        masks = masks.to(device)

        predictions = model(images).argmax(dim=1)

        for prediction, target in zip(predictions, masks):

            for class_id in [1, 2]:

                pred = prediction == class_id
                gt = target == class_id

                denominator = pred.sum() + gt.sum()

                if denominator.item() == 0:
                    continue

                intersection = (pred & gt).sum()

                dice = 2 * intersection / denominator
                scores.append(dice.item())

    if not scores:
        raise RuntimeError("No eligible validation masks")

    return float(np.mean(scores))


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument("--epochs", type=int, default=400)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--patience", type=int, default=30)
    parser.add_argument("--workers", type=int, default=4)

    args = parser.parse_args()

    data_root = os.environ["BENCH_DATA_ROOT"]
    output = Path(os.environ["BENCH_OUTPUT"])
    seed = int(os.environ.get("BENCH_SEED", 42))

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print("Using device:", device)

    train_loader = DataLoader(
        FocusDataset(data_root, "training"),
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.workers,
        pin_memory=device.type == "cuda"
    )

    val_loader = DataLoader(
        FocusDataset(data_root, "validation"),
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.workers
    )

    model = DCD(
        num_classes=3,
        pretrained=False
    ).to(device)

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=5e-4
    )

    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=args.epochs,
        eta_min=5e-6
    )

    use_amp = device.type == "cuda"

    scaler = torch.amp.GradScaler(
        "cuda", enabled=use_amp
    )

    best_dice = -1.0
    stale_epochs = 0

    with open(output / "training_log.csv", "w") as file:

        writer = csv.writer(file)

        writer.writerow([
            "epoch",
            "training_loss",
            "validation_dice",
            "learning_rate"
        ])

        for epoch in range(1, args.epochs + 1):

            model.train()
            total_loss = 0.0

            for images, masks in train_loader:

                images = images.to(device)
                masks = masks.to(device)

                optimizer.zero_grad(set_to_none=True)

                with torch.autocast(
                    device_type=device.type,
                    enabled=use_amp
                ):
                    logits = model(images)
                    loss = segmentation_loss(logits, masks)

                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()

                total_loss += loss.item()

            mean_loss = total_loss / len(train_loader)

            val_dice = validate(
                model, val_loader, device
            )

            lr = optimizer.param_groups[0]["lr"]

            print(
                f"Epoch {epoch}/{args.epochs} | "
                f"Loss: {mean_loss:.4f} | "
                f"Val Dice: {val_dice:.4f} | "
                f"LR: {lr:.6f}",
                flush=True
            )

            writer.writerow([
                epoch, mean_loss, val_dice, lr
            ])

            file.flush()

            if val_dice > best_dice:

                best_dice = val_dice
                stale_epochs = 0

                torch.save(
                    model.state_dict(),
                    output / "best_model.pth"
                )

                print("Saved best checkpoint")

            else:
                stale_epochs += 1

            scheduler.step()

            if stale_epochs >= args.patience:
                print("Early stopping triggered")
                break

    print(f"Best validation Dice: {best_dice:.4f}")


if __name__ == "__main__":
    main()