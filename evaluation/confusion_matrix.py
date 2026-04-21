"""
Phase 4 — Confusion Matrix
============================
Generates confusion matrix for chunk relevance classification.
Relevant chunk (1) vs Irrelevant chunk (0).
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from pathlib import Path
from typing import List


def compute_confusion_matrix(y_true: List[int], y_pred: List[int]) -> np.ndarray:
    """Compute 2x2 confusion matrix."""
    tp = sum(1 for t, p in zip(y_true, y_pred) if t == 1 and p == 1)
    tn = sum(1 for t, p in zip(y_true, y_pred) if t == 0 and p == 0)
    fp = sum(1 for t, p in zip(y_true, y_pred) if t == 0 and p == 1)
    fn = sum(1 for t, p in zip(y_true, y_pred) if t == 1 and p == 0)
    return np.array([[tn, fp], [fn, tp]])


def plot_confusion_matrix(cm: np.ndarray, title: str = "Chunk Relevance",
                          save_path: str = "assets/diagrams/confusion_matrix.png"):
    """Plot and save confusion matrix heatmap."""
    fig, ax = plt.subplots(figsize=(6, 5))
    fig.patch.set_facecolor("#0c0e17")
    ax.set_facecolor("#10121e")

    im = ax.imshow(cm, cmap="Blues", aspect="auto")
    plt.colorbar(im, ax=ax)

    labels = ["Irrelevant", "Relevant"]
    ax.set_xticks([0, 1]); ax.set_yticks([0, 1])
    ax.set_xticklabels(labels, color="white")
    ax.set_yticklabels(labels, color="white")
    ax.set_xlabel("Predicted", color="white", fontsize=12)
    ax.set_ylabel("Actual",    color="white", fontsize=12)
    ax.set_title(f"Confusion Matrix — {title}", color="white", fontsize=14, pad=15)
    ax.tick_params(colors="white")

    # Annotate cells
    for i in range(2):
        for j in range(2):
            ax.text(j, i, str(cm[i, j]),
                    ha="center", va="center",
                    color="white", fontsize=16, fontweight="bold")

    # Labels
    cell_labels = [["TN", "FP"], ["FN", "TP"]]
    for i in range(2):
        for j in range(2):
            ax.text(j, i + 0.35, cell_labels[i][j],
                    ha="center", va="center",
                    color="#6366f1", fontsize=9)

    plt.tight_layout()
    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(save_path, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
    print(f"Confusion matrix saved: {save_path}")
    plt.close()

    # Print metrics
    tn, fp, fn, tp = cm[0,0], cm[0,1], cm[1,0], cm[1,1]
    total = tn + fp + fn + tp
    print(f"  Accuracy:  {(tp+tn)/total:.3f}")
    print(f"  Precision: {tp/(tp+fp) if tp+fp else 0:.3f}")
    print(f"  Recall:    {tp/(tp+fn) if tp+fn else 0:.3f}")


if __name__ == "__main__":
    # Demo data
    np.random.seed(42)
    y_true = [1]*120 + [0]*80
    y_pred = [1]*108 + [0]*12 + [1]*10 + [0]*70   # ~89% accuracy
    cm = compute_confusion_matrix(y_true, y_pred)
    plot_confusion_matrix(cm)
    print("CM:\n", cm)
