import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader, random_split

from data import DataConfig, build_datasets
from models import build_effb0, CustomCNN025M, MLPFusion
from plotting import save_confusion_matrix
from utils import ensure_dir, get_device, load_config, load_checkpoint, save_checkpoint, set_seed
from metrics import compute_classification_metrics, compute_confusion


def extract_logits(model, loader, device):
    model.eval()
    all_logits = []
    all_labels = []
    with torch.no_grad():
        for imgs, labels in loader:
            imgs = imgs.to(device, non_blocking=True)
            logits = model(imgs)
            all_logits.append(logits.cpu())
            all_labels.append(labels)
    return torch.cat(all_logits, dim=0), torch.cat(all_labels, dim=0)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    args = parser.parse_args()

    cfg = load_config(args.config)
    set_seed(cfg["seed"])

    output_dir = ensure_dir(Path(cfg["paths"]["output_dir"]) / "mlp_fusion")
    ckpt_dir = ensure_dir(cfg["paths"]["checkpoints_dir"])

    dcfg = DataConfig(
        data_root=cfg["paths"]["data_root"],
        img_size=cfg["training"]["img_size"],
        batch_size=cfg["training"]["batch_size"],
        num_workers=cfg["training"]["num_workers"],
        augmentation=cfg["augmentation"],
    )

    train_ds, val_ds = build_datasets(dcfg)

    device = get_device()

    # Load base models
    effb0 = build_effb0(num_classes=len(train_ds.classes), pretrained=False).to(device)
    cnn = CustomCNN025M(num_classes=len(train_ds.classes)).to(device)

    eff_ckpt = load_checkpoint(Path(ckpt_dir) / "efficientnet_b0_best.pth", map_location=device)
    cnn_ckpt = load_checkpoint(Path(ckpt_dir) / "custom_cnn_best.pth", map_location=device)
    effb0.load_state_dict(eff_ckpt["model"])
    cnn.load_state_dict(cnn_ckpt["model"])

    # Build stacking dataset
    if cfg["stacking"]["use_val_for_stacking"]:
        stack_ds = val_ds
        eval_ds = val_ds
    else:
        n = len(train_ds)
        n_stack = int(n * cfg["stacking"]["split_ratio"])
        n_train = n - n_stack
        _, stack_split = random_split(train_ds, [n_train, n_stack])
        stack_ds = stack_split
        eval_ds = val_ds

    stack_loader = DataLoader(stack_ds, batch_size=dcfg.batch_size, shuffle=False, num_workers=dcfg.num_workers)
    eval_loader = DataLoader(eval_ds, batch_size=dcfg.batch_size, shuffle=False, num_workers=dcfg.num_workers)

    # Extract logits
    eff_logits, labels = extract_logits(effb0, stack_loader, device)
    cnn_logits, _ = extract_logits(cnn, stack_loader, device)
    X = torch.cat([eff_logits, cnn_logits], dim=1)
    y = labels

    dataset = TensorDataset(X, y)
    loader = DataLoader(dataset, batch_size=cfg["training"]["batch_size"], shuffle=True)

    mlp = MLPFusion(
        in_dim=X.shape[1],
        hidden_dim=cfg["mlp"]["hidden_dim"],
        num_classes=len(train_ds.classes),
        dropout=cfg["mlp"]["dropout"],
    ).to(device)

    optimizer = optim.AdamW(mlp.parameters(), lr=cfg["training"]["lr_mlp"], weight_decay=cfg["training"]["weight_decay"])
    best_f1 = -1.0
    best_metrics = None

    for epoch in range(1, cfg["training"]["epochs_mlp"] + 1):
        mlp.train()
        for xb, yb in loader:
            xb = xb.to(device)
            yb = yb.to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = mlp(xb)
            loss = nn.CrossEntropyLoss()(logits, yb)
            loss.backward()
            optimizer.step()

        # Eval on eval_ds
        eff_logits_eval, labels_eval = extract_logits(effb0, eval_loader, device)
        cnn_logits_eval, _ = extract_logits(cnn, eval_loader, device)
        X_eval = torch.cat([eff_logits_eval, cnn_logits_eval], dim=1).to(device)
        with torch.no_grad():
            logits_eval = mlp(X_eval).cpu().numpy()
        probs = torch.softmax(torch.tensor(logits_eval), dim=1).numpy()
        preds = np.argmax(probs, axis=1)
        y_true = labels_eval.numpy()
        metrics = compute_classification_metrics(y_true, preds, probs, num_classes=len(train_ds.classes))

        if metrics["f1"] > best_f1:
            best_f1 = metrics["f1"]
            best_metrics = metrics
            save_checkpoint(
                {"model": mlp.state_dict()},
                str(Path(ckpt_dir) / "ensemble_mlp_best.pth"),
            )
            cm = compute_confusion(y_true, preds, labels=list(range(len(train_ds.classes))))
            save_confusion_matrix(
                cm,
                class_names=train_ds.classes,
                out_path=str(output_dir / "confusion_matrix_proposed_ensemble.pdf"),
                normalize=True,
            )

    # Save best metrics CSV
    if best_metrics is None:
        best_metrics = metrics
    df = pd.DataFrame([best_metrics])
    df.to_csv(output_dir / "mlp_fusion_metrics.csv", index=False)


if __name__ == "__main__":
    main()
