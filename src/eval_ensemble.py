import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from data import DataConfig, build_datasets
from models import build_effb0, CustomCNN025M, MLPFusion
from plotting import save_confusion_matrix
from utils import ensure_dir, get_device, load_config, load_checkpoint, set_seed
from metrics import compute_classification_metrics, compute_confusion


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    args = parser.parse_args()

    cfg = load_config(args.config)
    set_seed(cfg["seed"])

    output_dir = ensure_dir(Path(cfg["paths"]["output_dir"]) / "ensemble_eval")
    ckpt_dir = Path(cfg["paths"]["checkpoints_dir"])

    dcfg = DataConfig(
        data_root=cfg["paths"]["data_root"],
        img_size=cfg["training"]["img_size"],
        batch_size=cfg["training"]["batch_size"],
        num_workers=cfg["training"]["num_workers"],
        augmentation=cfg["augmentation"],
    )

    train_ds, val_ds = build_datasets(dcfg)
    val_loader = torch.utils.data.DataLoader(
        val_ds,
        batch_size=dcfg.batch_size,
        shuffle=False,
        num_workers=dcfg.num_workers,
        pin_memory=True,
    )

    device = get_device()

    # Load models
    effb0 = build_effb0(num_classes=len(train_ds.classes), pretrained=False).to(device)
    cnn = CustomCNN025M(num_classes=len(train_ds.classes)).to(device)
    mlp = MLPFusion(
        in_dim=len(train_ds.classes) * 2,
        hidden_dim=cfg["mlp"]["hidden_dim"],
        num_classes=len(train_ds.classes),
        dropout=cfg["mlp"]["dropout"],
    ).to(device)

    eff_ckpt = load_checkpoint(ckpt_dir / "efficientnet_b0_best.pth", map_location=device)
    cnn_ckpt = load_checkpoint(ckpt_dir / "custom_cnn_best.pth", map_location=device)
    mlp_ckpt = load_checkpoint(ckpt_dir / "ensemble_mlp_best.pth", map_location=device)

    effb0.load_state_dict(eff_ckpt["model"])
    cnn.load_state_dict(cnn_ckpt["model"])
    mlp.load_state_dict(mlp_ckpt["model"])

    # Specialist
    spec = build_effb0(num_classes=len(train_ds.classes), pretrained=False).to(device)
    spec_ckpt = load_checkpoint(ckpt_dir / "efficientnet_b0_c2lop_best.pth", map_location=device)
    spec.load_state_dict(spec_ckpt["model"])

    target_class = cfg["specialist"]["target_class"]
    target_idx = train_ds.class_to_idx[target_class]

    effb0.eval(); cnn.eval(); mlp.eval(); spec.eval()

    all_true, all_pred, all_prob = [], [], []
    with torch.no_grad():
        for imgs, labels in val_loader:
            imgs = imgs.to(device)
            labels = labels.to(device)

            z_e = effb0(imgs)
            z_c = cnn(imgs)
            z_s = spec(imgs)

            mlp_logits = mlp(torch.cat([z_e, z_c], dim=1))
            probs = torch.softmax(mlp_logits, dim=1)
            preds = torch.argmax(probs, dim=1)

            # specialist argmax override
            spec_pred = torch.argmax(z_s, dim=1)
            override_mask = spec_pred == target_idx
            preds = torch.where(override_mask, torch.tensor(target_idx, device=preds.device), preds)

            all_true.append(labels.cpu().numpy())
            all_pred.append(preds.cpu().numpy())
            all_prob.append(probs.cpu().numpy())

    y_true = np.concatenate(all_true)
    y_pred = np.concatenate(all_pred)
    y_prob = np.concatenate(all_prob)

    metrics = compute_classification_metrics(y_true, y_pred, y_prob, num_classes=len(train_ds.classes))
    df = pd.DataFrame([metrics])
    df.to_csv(output_dir / "ensemble_metrics.csv", index=False)

    cm = compute_confusion(y_true, y_pred, labels=list(range(len(train_ds.classes))))
    save_confusion_matrix(
        cm,
        class_names=train_ds.classes,
        out_path=str(output_dir / "confusion_matrix_argmax_override_eval.pdf"),
        normalize=True,
    )


if __name__ == "__main__":
    main()
