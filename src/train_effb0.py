import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.optim as optim

from data import DataConfig, build_loaders
from models import build_effb0
from plotting import save_confusion_matrix, save_train_val_curves
from train_utils import train_one_epoch, eval_epoch
from utils import ensure_dir, get_device, load_config, save_checkpoint, set_seed
from metrics import compute_confusion


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--pretrained", action="store_true")
    args = parser.parse_args()

    cfg = load_config(args.config)
    set_seed(cfg["seed"])

    output_dir = ensure_dir(Path(cfg["paths"]["output_dir"]) / "efficientnet_b0")
    ckpt_dir = ensure_dir(cfg["paths"]["checkpoints_dir"])

    dcfg = DataConfig(
        data_root=cfg["paths"]["data_root"],
        img_size=cfg["training"]["img_size"],
        batch_size=cfg["training"]["batch_size"],
        num_workers=cfg["training"]["num_workers"],
        augmentation=cfg["augmentation"],
    )

    train_ds, val_ds, train_loader, val_loader = build_loaders(dcfg)

    device = get_device()
    model = build_effb0(num_classes=len(train_ds.classes), pretrained=args.pretrained).to(device)

    optimizer = optim.AdamW(
        model.parameters(),
        lr=cfg["training"]["lr_effb0"],
        weight_decay=cfg["training"]["weight_decay"],
    )
    scheduler = optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=cfg["training"]["epochs_effb0"]
    )

    scaler = torch.cuda.amp.GradScaler() if cfg["training"]["amp"] else None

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

    for epoch in range(1, cfg["training"]["epochs_effb0"] + 1):
        train_metrics, _ = train_one_epoch(
            model,
            train_loader,
            optimizer,
            device,
            num_classes=len(train_ds.classes),
            amp=cfg["training"]["amp"],
            scaler=scaler,
        )
        val_metrics, (y_true, y_pred, y_prob) = eval_epoch(
            model, val_loader, device, num_classes=len(train_ds.classes)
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
                str(Path(ckpt_dir) / "efficientnet_b0_best.pth"),
            )
            cm = compute_confusion(y_true, y_pred, labels=list(range(len(train_ds.classes))))
            save_confusion_matrix(
                cm,
                class_names=train_ds.classes,
                out_path=str(output_dir / "confusion_matrix_efficientnet_b0.pdf"),
                normalize=True,
            )

        scheduler.step()

    if cfg["logging"]["save_metrics_csv"]:
        df = pd.DataFrame(history)
        df.to_csv(output_dir / "efficientnet_b0_metrics.csv", index=False)

    if cfg["logging"]["save_curves"]:
        save_train_val_curves(history, str(output_dir / "efficientnet_b0_train_val_curves.pdf"))


if __name__ == "__main__":
    main()
