
import argparse
import logging
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import optim
from torch.utils.data import DataLoader
from tqdm import tqdm

from unet import UNet
from focus_dataset import FocusDataset


DATA_DIR = Path("./data_focus")
CHECKPOINT_DIR = Path("./checkpoints")

def focus_collate_fn(batch):

    images = [item["image"] for item in batch]
    masks = [item["mask"] for item in batch]

    max_height = max(img.shape[1] for img in images)
    max_width = max(img.shape[2] for img in images)

    target_height = ((max_height + 15) // 16) * 16
    target_width = ((max_width + 15) // 16) * 16

    padded_images = []
    padded_masks = []

    for image, mask in zip(images, masks):

        height, width = mask.shape

        pad_height = target_height - height
        pad_width = target_width - width

        image = F.pad(
            image,
            (0, pad_width, 0, pad_height),
            value=0
        )

        mask = F.pad(
            mask,
            (0, pad_width, 0, pad_height),
            value=0
        )

        padded_images.append(image)
        padded_masks.append(mask)

    return {
        "image": torch.stack(padded_images),
        "mask": torch.stack(padded_masks)
    }


def calculate_dice(predictions, targets, num_classes=3):
    scores = []

    for class_id in range(1, num_classes):
        pred = predictions == class_id
        target = targets == class_id

        intersection = (pred & target).sum().item()
        denominator = pred.sum().item() + target.sum().item()

        dice = (
            2.0 * intersection / denominator
            if denominator > 0 else float("nan")
        )

        scores.append(dice)

    return scores


def evaluate_model(model, loader, device):
    model.eval()

    total_scores = [[], []]

    with torch.no_grad():
        for batch in tqdm(loader, desc="Evaluating"):
            images = batch["image"].to(device)
            masks = batch["mask"].to(device)

            predictions = model(images).argmax(dim=1)

            scores = calculate_dice(predictions, masks)

            for i, score in enumerate(scores):
                if score == score:  # Ignore NaN scores
                    total_scores[i].append(score)

    cardiac = (
        sum(total_scores[0]) / len(total_scores[0])
        if total_scores[0] else float("nan")
    )

    thorax = (
        sum(total_scores[1]) / len(total_scores[1])
        if total_scores[1] else float("nan")
    )

    return cardiac, thorax


def train_model(model, device, epochs, batch_size, learning_rate,
                img_scale, amp):

    # Load existing dataset splits
    train_set = FocusDataset(
        DATA_DIR / "training" / "imgs",
        DATA_DIR / "training" / "masks",
        img_scale
    )

    val_set = FocusDataset(
        DATA_DIR / "validation" / "imgs",
        DATA_DIR / "validation" / "masks",
        img_scale
    )

    print(f"Training images: {len(train_set)}; validation images: {len(val_set)}")

    # Batch size 1 supports different image dimensions
    train_loader = DataLoader(
        train_set,
        batch_size=batch_size,
        shuffle=True,
        num_workers=0,
        collate_fn=focus_collate_fn
    )

    val_loader = DataLoader(
        val_set,
        batch_size=1,
        shuffle=False,
        num_workers=0,
        collate_fn=focus_collate_fn
    )

    optimizer = optim.RMSprop(
        model.parameters(),
        lr=learning_rate,
        weight_decay=1e-8,
        momentum=0.9
    )

    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="max",
        patience=5
    )

    criterion = nn.CrossEntropyLoss()

    scaler = torch.amp.GradScaler(
        "cuda",
        enabled=(amp and device.type == "cuda")
    )

    best_score = -1.0

    CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)

    history = []
    for epoch in range(1, epochs + 1):

        model.train()
        epoch_loss = 0.0

        progress = tqdm(
            train_loader,
            desc=f"Epoch {epoch}/{epochs}"
        )

        for batch in progress:

            images = batch["image"].to(device)
            masks = batch["mask"].to(device)

            optimizer.zero_grad(set_to_none=True)

            with torch.autocast(
                device_type=device.type,
                enabled=(amp and device.type == "cuda")
            ):
                predictions = model(images)
                
                '''
                loss = criterion(predictions, masks)

                loss += 1.0 - (
                    2.0 * (
                        F.softmax(predictions, dim=1)
                        * F.one_hot(masks, 3).permute(0, 3, 1, 2)
                    ).sum(dim=(0, 2, 3))[1:].mean()
                    /
                    (
                        F.softmax(predictions, dim=1)[:, 1:].sum(dim=(0, 2, 3))
                        + F.one_hot(masks, 3).permute(0, 3, 1, 2)[:, 1:].sum(dim=(0, 2, 3))
                        + 1e-6
                    ).mean()
                
                )
                '''
                loss = criterion(predictions, masks)

                probs = F.softmax(predictions, dim=1)

                targets_onehot = F.one_hot(
                    masks, num_classes=3
                ).permute(0, 3, 1, 2).float()

                intersection = (probs * targets_onehot).sum(dim=(0, 2, 3))

                denominator = (
                    probs.sum(dim=(0, 2, 3))
                    + targets_onehot.sum(dim=(0, 2, 3))
                )

                dice_per_class = (
                    2.0 * intersection + 1e-6
                ) / (denominator + 1e-6)

                dice_loss_value = 1.0 - dice_per_class[1:].mean()

                loss += dice_loss_value
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)

            torch.nn.utils.clip_grad_norm_(
                model.parameters(), 1.0
            )

            scaler.step(optimizer)
            scaler.update()

            epoch_loss += loss.item()

            progress.set_postfix(loss=loss.item())

        average_loss = epoch_loss / len(train_loader)

        # Validation
        cardiac_dice, thorax_dice = evaluate_model(
            model, val_loader, device
        )

        mean_dice = (cardiac_dice + thorax_dice) / 2

        scheduler.step(mean_dice)

        print(f"\nEpoch {epoch}")
        print(f"Training loss: {average_loss:.4f}")
        print(f"Validation cardiac Dice: {cardiac_dice:.4f}")
        print(f"Validation thorax Dice: {thorax_dice:.4f}")
        print(f"Validation mean Dice: {mean_dice:.4f}")

        history.append(dict(epoch=epoch, loss=average_loss, cardiac_dice=cardiac_dice, thorax_dice=thorax_dice, mean_dice=mean_dice))
        import pandas as pd
        pd.DataFrame(history).to_csv(CHECKPOINT_DIR / "training_history.csv", index=False)
        # Save best model
        if mean_dice > best_score:
            best_score = mean_dice

            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "epoch": epoch,
                    "validation_dice": mean_dice
                },
                CHECKPOINT_DIR / "best_model.pth"
            )

            print("Best model saved!")
        torch.save({"model_state_dict": model.state_dict(), "epoch": epoch, "validation_dice": mean_dice}, CHECKPOINT_DIR / "last_model.pth")

