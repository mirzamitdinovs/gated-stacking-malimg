from pathlib import Path
from typing import List

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np


def save_confusion_matrix(cm: np.ndarray, class_names: List[str], out_path: str, normalize: bool = True):
    if normalize:
        cm = cm.astype(float)
        row_sums = cm.sum(axis=1, keepdims=True)
        cm = np.divide(cm, row_sums, out=np.zeros_like(cm), where=row_sums != 0)
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='.2f' if normalize else 'd', cmap='Blues', cbar=False)
    plt.xlabel('Predicted')
    plt.ylabel('True')
    plt.tight_layout()
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=300)
    plt.close()


def save_train_val_curves(history, out_path: str, title: str = None):
    metrics = ['accuracy', 'precision', 'recall', 'f1', 'auc']
    colors = {
        'accuracy': '#1f77b4',
        'precision': '#ff7f0e',
        'recall': '#2ca02c',
        'f1': '#d62728',
        'auc': '#9467bd',
    }

    epochs = history['epoch']
    plt.figure(figsize=(10.5, 5))
    for m in metrics:
        plt.plot(epochs, history[f'train_{m}'], label=f'Train {m.capitalize()}', color=colors[m])
        plt.plot(epochs, history[f'val_{m}'], label=f'Val {m.capitalize()}', color=colors[m], linestyle='--')
    if title:
        plt.title(title)
    plt.xlabel('Epoch')
    plt.ylabel('Score')
    plt.grid(True, alpha=0.3)
    plt.legend(loc='lower right', fontsize=7, frameon=False, ncol=2)
    plt.tight_layout()
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=300)
    plt.close()
