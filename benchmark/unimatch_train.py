# import argparse
# import csv
# import os
# import random
# from pathlib import Path

# import numpy as np
# import torch
# import torch.nn.functional as F
# from torch.utils.data import DataLoader
# from focus_dataset import FocusDataset
# from benchmark.unimatch_model import UniMatchUNet
# from benchmark.unimatch_dataset import UnlabeledDataset, views


# def supervised_loss(logits, target):
#     probs = logits.float().softmax(1)
#     truth = F.one_hot(target, 3).permute(0, 3, 1, 2).float()
#     dims = (0, 2, 3)
#     dice = (2*(probs*truth).sum(dims)+1e-6)/(probs.sum(dims)+truth.sum(dims)+1e-6)
#     return F.cross_entropy(logits, target) + 1-dice.mean()


# # def consistency(logits, labels, valid):
# #     loss = F.cross_entropy(logits, labels, reduction='none')
# #     return (loss*valid).sum()/valid.numel()
# def consistency(logits, labels, valid):
#     if not torch.isfinite(logits).all():
#         raise FloatingPointError(
#             "Non-finite logits in unsupervised branch"
#         )

#     loss = F.cross_entropy(
#         logits.float(),
#         labels,
#         reduction="none"
#     )

#     return loss[valid.bool()].sum() / valid.numel()

# def cutmix(a, b, y, z, valid, other_valid):
#     h, w = a.shape[-2:]
#     ratio = random.uniform(0.25, 0.65)**0.5
#     rh, rw = max(1,int(h*ratio)), max(1,int(w*ratio))
#     top, left = random.randint(0,h-rh), random.randint(0,w-rw)
#     region = torch.zeros_like(valid)
#     region[:,top:top+rh,left:left+rw] = True
#     return (torch.where(region[:,None], b, a), torch.where(region,z,y), torch.where(region,other_valid,valid))


# @torch.no_grad()
# def validate(model, loader, device):
#     model.eval()
#     scores = []
#     for batch in loader:
#         y = batch['mask'].to(device)
#         pred = model(batch['image'].to(device)).argmax(1)
#         for c in (1,2):
#             a,b = pred==c,y==c
#             denom = a.sum()+b.sum()
#             if denom.item():
#                 scores.append((2*(a&b).sum()/denom).item())
#     return float(np.mean(scores)) if scores else 0.0


# def main():
#     p = argparse.ArgumentParser()
#     p.add_argument('--manifest', default='configs/unimatch_unlabeled.csv')
#     p.add_argument('--epochs', type=int, default=50)
#     p.add_argument('--lr', type=float, default=1e-4)
#     p.add_argument('--threshold', type=float, default=.95)
#     args = p.parse_args()
#     seed = int(os.environ.get('BENCH_SEED',42))
#     random.seed(seed)
#     np.random.seed(seed)
#     torch.manual_seed(seed)
#     data = Path(os.environ['BENCH_DATA_ROOT'])
#     out = Path(os.environ['BENCH_OUTPUT'])
#     train = DataLoader(FocusDataset(data/'training/imgs',data/'training/masks'),batch_size=1,shuffle=True)
#     val = DataLoader(FocusDataset(data/'validation/imgs',data/'validation/masks'),batch_size=1)
#     unlabeled = UnlabeledDataset(args.manifest)
#     device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
#     model = UniMatchUNet(3,3,bilinear=False).to(device)
#     from inference.unet_inference import load_checkpoint

#     state, _ = load_checkpoint(
#         "checkpoints/best_model.pth",
#         device
#     )

#     model.load_state_dict(state)
#     optimizer = torch.optim.RMSprop(model.parameters(),lr=args.lr,weight_decay=1e-8,momentum=.9)
#     scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer,mode='max',patience=5)
#     # amp = device.type=='cuda'
#     amp = False
#     scaler = torch.amp.GradScaler('cuda',enabled=amp)
#     best = -1
#     with (out/'training_log.csv').open('w',newline='') as f:
#         writer = csv.writer(f)
#         writer.writerow(['epoch','supervised_loss','unsupervised_loss','confidence_fraction','validation_dice'])
#         for epoch in range(1,args.epochs+1):
#             model.train()
#             totals = np.zeros(3)
#             for batch in train:
#                 x,y = batch['image'].to(device),batch['mask'].to(device)
#                 i,j = random.sample(range(len(unlabeled)),2)
#                 image = unlabeled[i]
#                 w,s1,s2,v = [t.to(device) for t in views(image)]
#                 w2,t1,t2,v2 = [t.to(device) for t in views(unlabeled[j],image.size)]
#                 optimizer.zero_grad(set_to_none=True)
#                 with torch.autocast(device_type=device.type,enabled=amp):
#                     with torch.no_grad():
#                         model.eval()
#                         conf,pseudo = model(w).float().softmax(1).max(1)
#                         conf2,pseudo2 = model(w2).float().softmax(1).max(1)
#                         model.train()
#                         keep = v & (conf>=args.threshold)
#                         keep2 = v2 & (conf2>=args.threshold)
#                         s1,y1,k1 = cutmix(s1,t1,pseudo,pseudo2,keep,keep2)
#                         s2,y2,k2 = cutmix(s2,t2,pseudo,pseudo2,keep,keep2)
#                     ls = supervised_loss(model(x),y)
#                 scaler.scale(.5*ls).backward()
#                 lu = 0.0
#                 # Separate backward passes reduce peak activation memory.
#                 for image_view, label, mask, weight, fp in [(s1,y1,k1,.25,False),(s2,y2,k2,.25,False),(w,pseudo,keep,.5,True)]:
#                     with torch.autocast(device_type=device.type,enabled=amp):
#                         loss = consistency(model(image_view,feature_perturbation=fp),label,mask)
#                     scaler.scale(.5*weight*loss).backward()
#                     lu += weight*loss.item()
#                 scaler.unscale_(optimizer)
#                 torch.nn.utils.clip_grad_norm_(model.parameters(),1.0)
#                 scaler.step(optimizer)
#                 scaler.update()
#                 totals += [ls.item(),lu,keep.sum().item()/max(1,v.sum().item())]
#             score = validate(model,val,device)
#             scheduler.step(score)
#             averages = totals/len(train)
#             writer.writerow([epoch,*averages,score])
#             f.flush()
#             if score>best:
#                 best=score
#                 torch.save(model.state_dict(),out/'best_model.pth')
#             print(f'Epoch {epoch}: supervised={averages[0]:.4f}, unsupervised={averages[1]:.4f}, confident={averages[2]:.3f}, val Dice={score:.4f}, best={best:.4f}',flush=True)


# if __name__=='__main__':
#     main()

import argparse
import csv
import os
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from torch.utils.data import DataLoader
from focus_dataset import FocusDataset
from benchmark.unimatch_model import UniMatchUNet
from benchmark.unimatch_dataset import UnlabeledDataset, views
from inference.unet_inference import load_checkpoint


def supervised_loss(logits, target):
    logits = logits.float()
    probs = logits.softmax(1)

    truth = F.one_hot(target, 3)
    truth = truth.permute(0, 3, 1, 2).float()

    dims = (0, 2, 3)

    dice = (
        2 * (probs * truth).sum(dims) + 1e-6
    ) / (
        probs.sum(dims) + truth.sum(dims) + 1e-6
    )

    return F.cross_entropy(logits, target) + 1 - dice.mean()


def consistency(logits, labels, valid):
    if not torch.isfinite(logits).all():
        raise FloatingPointError(
            "Non-finite logits in unsupervised branch"
        )

    loss = F.cross_entropy(
        logits.float(),
        labels,
        reduction="none"
    )

    return loss[valid.bool()].sum() / valid.numel()


def cutmix(a, b, y, z, valid, other_valid):
    h, w = a.shape[-2:]

    ratio = random.uniform(0.25, 0.65) ** 0.5

    rh = max(1, int(h * ratio))
    rw = max(1, int(w * ratio))

    top = random.randint(0, h - rh)
    left = random.randint(0, w - rw)

    region = torch.zeros_like(valid)
    region[:, top:top + rh, left:left + rw] = True

    mixed_image = torch.where(region[:, None], b, a)
    mixed_label = torch.where(region, z, y)
    mixed_valid = torch.where(region, other_valid, valid)

    return mixed_image, mixed_label, mixed_valid


def set_training_mode(model, freeze_bn=False):
    model.train()

    if freeze_bn:
        for module in model.modules():
            if isinstance(module, nn.modules.batchnorm._BatchNorm):
                module.eval()


def unsupervised_weight(epoch, maximum, rampup_epochs):
    if rampup_epochs <= 0:
        return maximum

    return maximum * min(
        1.0,
        (epoch - 1) / rampup_epochs
    )


@torch.no_grad()
def validate(model, loader, device):
    model.eval()

    scores = {
        1: [],
        2: []
    }

    for batch in loader:
        x = batch["image"].to(device)
        y = batch["mask"].to(device)

        pred = model(x).argmax(1)

        for c in (1, 2):
            a = pred == c
            b = y == c

            denom = a.sum() + b.sum()

            if denom.item():
                dice = 2 * (a & b).sum() / denom
                scores[c].append(dice.item())

    cardiac = (
        float(np.mean(scores[1]))
        if scores[1] else 0.0
    )

    thorax = (
        float(np.mean(scores[2]))
        if scores[2] else 0.0
    )

    all_scores = scores[1] + scores[2]

    mean_dice = (
        float(np.mean(all_scores))
        if all_scores else 0.0
    )

    return mean_dice, cardiac, thorax


def main():
    p = argparse.ArgumentParser()

    p.add_argument(
        "--manifest",
        default="configs/unimatch_unlabeled.csv"
    )

    p.add_argument(
        "--init-checkpoint",
        default="checkpoints/best_model.pth"
    )

    p.add_argument("--epochs", type=int, default=50)
    p.add_argument("--lr", type=float, default=1e-5)
    p.add_argument("--threshold", type=float, default=0.95)

    p.add_argument("--lambda-u", type=float, default=0.1)
    p.add_argument("--rampup-epochs", type=int, default=10)
    p.add_argument("--freeze-bn", action="store_true")

    args = p.parse_args()

    seed = int(os.environ.get("BENCH_SEED", 42))

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    data = Path(os.environ["BENCH_DATA_ROOT"])
    out = Path(os.environ["BENCH_OUTPUT"])

    train = DataLoader(
        FocusDataset(
            data / "training/imgs",
            data / "training/masks"
        ),
        batch_size=1,
        shuffle=True
    )

    val = DataLoader(
        FocusDataset(
            data / "validation/imgs",
            data / "validation/masks"
        ),
        batch_size=1,
        shuffle=False
    )

    unlabeled = None

    if args.lambda_u > 0:
        unlabeled = UnlabeledDataset(args.manifest)

        if len(unlabeled) < 2:
            raise ValueError(
                "At least two unlabeled images are required"
            )

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    model = UniMatchUNet(
        3, 3, bilinear=False
    ).to(device)

    state, _ = load_checkpoint(
        args.init_checkpoint,
        device
    )

    model.load_state_dict(state)

    optimizer = torch.optim.RMSprop(
        model.parameters(),
        lr=args.lr,
        weight_decay=1e-8,
        momentum=0.9
    )

    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="max",
        patience=5,
        min_lr=1e-7
    )

    # FP32 training because FP16 previously produced NaNs.

    baseline, cardiac, thorax = validate(
        model, val, device
    )

    best = baseline
    best_epoch = 0

    # Preserve the starting checkpoint in case fine-tuning
    # never improves validation performance.

    torch.save(
        model.state_dict(),
        out / "best_model.pth"
    )

    print(
        f"Epoch 0: "
        f"val Dice={baseline:.4f}, "
        f"cardiac={cardiac:.4f}, "
        f"thorax={thorax:.4f}",
        flush=True
    )

    with (out / "training_log.csv").open(
        "w", newline=""
    ) as f:

        writer = csv.writer(f)

        writer.writerow([
            "epoch",
            "supervised_loss",
            "unsupervised_loss",
            "confidence_fraction",
            "validation_dice",
            "cardiac_dice",
            "thorax_dice",
            "lambda_u",
            "learning_rate",
            "pseudo_background_fraction",
            "pseudo_cardiac_fraction",
            "pseudo_thorax_fraction",
            "background_confident_fraction",
            "cardiac_confident_fraction",
            "thorax_confident_fraction",
            "best_dice",
            "best_epoch"
        ])

        writer.writerow([
            0, "", "", "",
            baseline, cardiac, thorax,
            0, args.lr,
            "", "", "",
            "", "", "",
            best, best_epoch
        ])

        f.flush()

        for epoch in range(1, args.epochs + 1):

            set_training_mode(
                model,
                args.freeze_bn
            )

            lambda_u = unsupervised_weight(
                epoch,
                args.lambda_u,
                args.rampup_epochs
            )

            totals = np.zeros(2)

            pseudo_counts = np.zeros(3)
            confident_counts = np.zeros(3)

            valid_pixels = 0

            for batch in train:

                x = batch["image"].to(device)
                y = batch["mask"].to(device)

                optimizer.zero_grad(set_to_none=True)

                # -----------------------------
                # Supervised learning
                # -----------------------------

                ls = supervised_loss(model(x), y)

                if not torch.isfinite(ls):
                    raise FloatingPointError(
                        "Non-finite supervised loss"
                    )

                # Normalization keeps equal weighting
                # equivalent to the previous implementation
                # when lambda_u = 1.

                normalization = 1 + lambda_u

                (ls / normalization).backward()

                lu = 0.0

                # -----------------------------
                # Semi-supervised learning
                # -----------------------------

                if lambda_u > 0:

                    i, j = random.sample(
                        range(len(unlabeled)), 2
                    )

                    image = unlabeled[i]

                    w, s1, s2, v = [
                        t.to(device)
                        for t in views(image)
                    ]

                    w2, t1, t2, v2 = [
                        t.to(device)
                        for t in views(
                            unlabeled[j],
                            image.size
                        )
                    ]

                    with torch.no_grad():

                        model.eval()

                        conf, pseudo = (
                            model(w)
                            .float()
                            .softmax(1)
                            .max(1)
                        )

                        conf2, pseudo2 = (
                            model(w2)
                            .float()
                            .softmax(1)
                            .max(1)
                        )

                        keep = v & (
                            conf >= args.threshold
                        )

                        keep2 = v2 & (
                            conf2 >= args.threshold
                        )

                        # Monitor predicted class distribution
                        # and confidence before CutMix.

                        for labels, valid, confident in [
                            (pseudo, v, keep),
                            (pseudo2, v2, keep2)
                        ]:

                            valid_pixels += valid.sum().item()

                            for c in range(3):

                                predicted = (
                                    (labels == c) & valid
                                )

                                pseudo_counts[c] += (
                                    predicted.sum().item()
                                )

                                confident_counts[c] += (
                                    (predicted & confident)
                                    .sum().item()
                                )

                        s1, y1, k1 = cutmix(
                            s1, t1,
                            pseudo, pseudo2,
                            keep, keep2
                        )

                        s2, y2, k2 = cutmix(
                            s2, t2,
                            pseudo, pseudo2,
                            keep, keep2
                        )

                    # Restore training mode while preserving
                    # frozen BatchNorm statistics if requested.

                    set_training_mode(
                        model,
                        args.freeze_bn
                    )

                    branches = [
                        (s1, y1, k1, 0.25, False),
                        (s2, y2, k2, 0.25, False),
                        (w, pseudo, keep, 0.5, True)
                    ]

                    for image_view, label, mask, weight, fp in branches:

                        logits = model(
                            image_view,
                            feature_perturbation=fp
                        )

                        loss = consistency(
                            logits,
                            label,
                            mask
                        )

                        weighted_loss = (
                            lambda_u * weight * loss
                            / normalization
                        )

                        weighted_loss.backward()

                        lu += weight * loss.item()

                # -----------------------------
                # Optimizer update
                # -----------------------------

                torch.nn.utils.clip_grad_norm_(
                    model.parameters(),
                    max_norm=1.0,
                    error_if_nonfinite=True
                )

                optimizer.step()

                totals += [
                    ls.item(),
                    lu
                ]

            score, cardiac, thorax = validate(
                model,
                val,
                device
            )

            current_lr = optimizer.param_groups[0]["lr"]

            scheduler.step(score)

            averages = totals / len(train)

            if valid_pixels > 0:

                confidence_fraction = (
                    confident_counts.sum() / valid_pixels
                )

                class_fractions = (
                    pseudo_counts / valid_pixels
                )

                class_confidence = np.divide(
                    confident_counts,
                    pseudo_counts,
                    out=np.full(3, np.nan),
                    where=pseudo_counts > 0
                )

            else:

                confidence_fraction = float("nan")

                class_fractions = np.full(3, np.nan)
                class_confidence = np.full(3, np.nan)

            if score > best:

                best = score
                best_epoch = epoch

                torch.save(
                    model.state_dict(),
                    out / "best_model.pth"
                )

            writer.writerow([
                epoch,
                averages[0],
                averages[1],
                confidence_fraction,
                score,
                cardiac,
                thorax,
                lambda_u,
                current_lr,
                *class_fractions,
                *class_confidence,
                best,
                best_epoch
            ])

            f.flush()

            print(
                f"Epoch {epoch}: "
                f"supervised={averages[0]:.4f}, "
                f"unsupervised={averages[1]:.4f}, "
                f"lambda={lambda_u:.3f}, "
                f"confident={confidence_fraction:.3f}, "
                f"val Dice={score:.4f}, "
                f"cardiac={cardiac:.4f}, "
                f"thorax={thorax:.4f}, "
                f"lr={current_lr:.2e}, "
                f"best={best:.4f} "
                f"(epoch {best_epoch})",
                flush=True
            )

            if valid_pixels > 0:

                print(
                    f"  Pseudo-label distribution: "
                    f"BG={class_fractions[0]:.3f}, "
                    f"Cardiac={class_fractions[1]:.3f}, "
                    f"Thorax={class_fractions[2]:.3f}",
                    flush=True
                )

                print(
                    f"  Confidence by predicted class: "
                    f"BG={class_confidence[0]:.3f}, "
                    f"Cardiac={class_confidence[1]:.3f}, "
                    f"Thorax={class_confidence[2]:.3f}",
                    flush=True
                )

        torch.save(
            model.state_dict(),
            out / "final_model.pth"
        )

    print(
        f"Training complete. "
        f"Baseline={baseline:.4f}, "
        f"best={best:.4f}, "
        f"best epoch={best_epoch}",
        flush=True
    )


if __name__ == "__main__":
    main()
