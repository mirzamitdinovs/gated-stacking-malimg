import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim

from data import DataConfig, build_datasets, build_specialist_subsets
from models import build_effb0
from plotting import save_confusion_matrix, save_train_val_curves
from utils import ensure_dir, get_device, load_config, save_checkpoint, set_seed
from metrics import compute_binary_metrics, compute_confusion


def run_epoch(model, loader, device, target_idx, optimizer=None, amp=False, scaler=None):
    is_train = optimizer is not None
    model.train() if is_train else model.eval()

    total_loss = 0.0
    y_true, y_pred, y_prob = [], [], []
    bce = nn.BCEWithLogitsLoss()

    with torch.set_grad_enabled(is_train):
        for imgs, labels in loader:
            imgs = imgs.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            target = (labels == target_idx).float()

            if is_train:
                optimizer.zero_grad(set_to_none=True)

            if amp and scaler is not None:
                with torch.cuda.amp.autocast():
                    logits = model(imgs)
                    target_logit = logits[:, target_idx]
                    loss = bce(target_logit, target)
                if is_train:
                    scaler.scale(loss).backward()
                    scaler.step(optimizer)
                    scaler.update()
            else:
                logits = model(imgs)
                target_logit = logits[:, target_idx]
                loss = bce(target_logit, target)
                if is_train:
                    loss.backward()
                    optimizer.step()

            probs = torch.sigmoid(target_logit)
            preds = (probs >= 0.5).long()

            total_loss += loss.item() * imgs.size(0)
            y_true.append(target.cpu().numpy())
            y_pred.append(preds.cpu().numpy())
            y_prob.append(probs.detach().cpu().numpy())

    y_true = np.concatenate(y_true).astype(int)
    y_pred = np.concatenate(y_pred).astype(int)
    y_prob = np.concatenate(y_prob)

    metrics = compute_binary_metrics(y_true, y_pred, y_prob)
    metrics["loss"] = total_loss / len(loader.dataset)
    return metrics, (y_true, y_pred, y_prob)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--pretrained", action="store_true")
    args = parser.parse_args()

    cfg = load_config(args.config)
    set_seed(cfg["seed"])

    output_dir = ensure_dir(Path(cfg["paths"]["output_dir"]) / "specialist_c2lop")
    ckpt_dir = ensure_dir(cfg["paths"]["checkpoints_dir"])

    dcfg = DataConfig(
        data_root=cfg["paths"]["data_root"],
        img_size=cfg["training"]["img_size"],
        batch_size=cfg["training"]["batch_size"],
        num_workers=cfg["training"]["num_workers"],
        augmentation=cfg["augmentation"],
    )

    train_ds, val_ds = build_datasets(dcfg)

    train_subset, val_subset = build_specialist_subsets(
        train_ds,
        val_ds,
        target_class=cfg["specialist"]["target_class"],
        train_limit_target=cfg["specialist"]["train_limit_target"],
        train_limit_other=cfg["specialist"]["train_limit_other"],
        val_limit_other=cfg["specialist"]["val_limit_other"],
    )

    train_loader = torch.utils.data.DataLoader(
        train_subset,
        batch_size=dcfg.batch_size,
        shuffle=True,
        num_workers=dcfg.num_workers,
        pin_memory=True,
    )
    val_loader = torch.utils.data.DataLoader(
        val_subset,
        batch_size=dcfg.batch_size,
        shuffle=False,
        num_workers=dcfg.num_workers,
        pin_memory=True,
    )

    device = get_device()
    model = build_effb0(num_classes=len(train_ds.classes), pretrained=args.pretrained).to(device)

    optimizer = optim.AdamW(
        model.parameters(),
        lr=cfg["training"]["lr_specialist"],
        weight_decay=cfg["training"]["weight_decay"],
    )
    scheduler = optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=cfg["training"]["epochs_specialist"]
    )
    scaler = torch.cuda.amp.GradScaler() if cfg["training"]["amp"] else None

    target_idx = train_ds.class_to_idx[cfg["specialist"]["target_class"]]

    best_f1 = -1.0
    history = {
        "epoch": [],
        "train_accuracy": [],
        "train_precision": [],
        "train_recall": [],
        "train_f1": [],
        "train_auc": [],
        "val_accuracy": [],
        "val_precision": [],
        "val_recall": [],
        "val_f1": [],
        "val_auc": [],
        "train_loss": [],
        "val_loss": [],
    }

    for epoch in range(1, cfg["training"]["epochs_specialist"] + 1):
        train_metrics, _ = run_epoch(
            model,
            train_loader,
            device,
            target_idx,
            optimizer=optimizer,
            amp=cfg["training"]["amp"],
            scaler=scaler,
        )
        val_metrics, (y_true, y_pred, y_prob) = run_epoch(
            model,
            val_loader,
            device,
            target_idx,
            optimizer=None,
            amp=cfg["training"]["amp"],
            scaler=scaler,
        )

        history["epoch"].append(epoch)
        history["train_accuracy"].append(train_metrics["accuracy"])
        history["train_precision"].append(train_metrics["precision"])
        history["train_recall"].append(train_metrics["recall"])
        history["train_f1"].append(train_metrics["f1"])
        history["train_auc"].append(train_metrics["auc"])
        history["train_loss"].append(train_metrics["loss"])
        history["val_accuracy"].append(val_metrics["accuracy"])
        history["val_precision"].append(val_metrics["precision"])
        history["val_recall"].append(val_metrics["recall"])
        history["val_f1"].append(val_metrics["f1"])
        history["val_auc"].append(val_metrics["auc"])
        history["val_loss"].append(val_metrics["loss"])

        if val_metrics["f1"] > best_f1:
            best_f1 = val_metrics["f1"]
            save_checkpoint(
                {"model": model.state_dict(), "class_to_idx": train_ds.class_to_idx},
                str(Path(ckpt_dir) / "efficientnet_b0_c2lop_best.pth"),
            )
            cm = compute_confusion(y_true, y_pred, labels=[0, 1])
            save_confusion_matrix(
                cm,
                class_names=["Other", cfg["specialist"]["target_class"]],
                out_path=str(output_dir / "confusion_matrix_c2lop_specialist.pdf"),
                normalize=True,
            )

        scheduler.step()

    if cfg["logging"]["save_metrics_csv"]:
        df = pd.DataFrame(history)
        df.to_csv(output_dir / "c2lop_specialist_metrics.csv", index=False)

    if cfg["logging"]["save_curves"]:
        save_train_val_curves(history, str(output_dir / "efficientnet_b0_c2lop_train_val_curves.pdf"))


if __name__ == "__main__":
    main()
