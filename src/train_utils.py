from typing import Dict, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.cuda.amp import autocast, GradScaler

from metrics import compute_classification_metrics


def train_one_epoch(model, loader, optimizer, device, num_classes: int, scaler=None, amp=False):
    model.train()
    total_loss = 0.0
    y_true, y_pred, y_prob = [], [], []

    for imgs, labels in loader:
        imgs = imgs.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        if amp and scaler is not None:
            with autocast():
                logits = model(imgs)
                loss = nn.CrossEntropyLoss()(logits, labels)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            logits = model(imgs)
            loss = nn.CrossEntropyLoss()(logits, labels)
            loss.backward()
            optimizer.step()

        probs = torch.softmax(logits, dim=1)
        preds = torch.argmax(probs, dim=1)

        total_loss += loss.item() * imgs.size(0)
        y_true.append(labels.detach().cpu().numpy())
        y_pred.append(preds.detach().cpu().numpy())
        y_prob.append(probs.detach().cpu().numpy())

    y_true = np.concatenate(y_true)
    y_pred = np.concatenate(y_pred)
    y_prob = np.concatenate(y_prob)
    metrics = compute_classification_metrics(y_true, y_pred, y_prob, num_classes)
    metrics["loss"] = total_loss / len(loader.dataset)
    return metrics, (y_true, y_pred, y_prob)


def eval_epoch(model, loader, device, num_classes: int):
    model.eval()
    y_true, y_pred, y_prob = [], [], []
    total_loss = 0.0
    with torch.no_grad():
        for imgs, labels in loader:
            imgs = imgs.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            logits = model(imgs)
            loss = nn.CrossEntropyLoss()(logits, labels)
            probs = torch.softmax(logits, dim=1)
            preds = torch.argmax(probs, dim=1)

            total_loss += loss.item() * imgs.size(0)
            y_true.append(labels.cpu().numpy())
            y_pred.append(preds.cpu().numpy())
            y_prob.append(probs.cpu().numpy())

    y_true = np.concatenate(y_true)
    y_pred = np.concatenate(y_pred)
    y_prob = np.concatenate(y_prob)
    metrics = compute_classification_metrics(y_true, y_pred, y_prob, num_classes)
    metrics["loss"] = total_loss / len(loader.dataset)
    return metrics, (y_true, y_pred, y_prob)
