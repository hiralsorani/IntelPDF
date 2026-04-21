"""
Phase 4 — Classification Report
=================================
Generates precision/recall/F1 report for model evaluation.
"""

import json
from typing import List, Dict


def classification_report(y_true: List[int], y_pred: List[int],
                           labels: List[str] = None) -> Dict:
    """
    Compute per-class precision, recall, F1, support.
    """
    classes = sorted(set(y_true + y_pred))
    if labels is None:
        labels = [str(c) for c in classes]

    report = {}
    for cls in classes:
        tp = sum(1 for t, p in zip(y_true, y_pred) if t == cls and p == cls)
        fp = sum(1 for t, p in zip(y_true, y_pred) if t != cls and p == cls)
        fn = sum(1 for t, p in zip(y_true, y_pred) if t == cls and p != cls)
        support = sum(1 for t in y_true if t == cls)

        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec  = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1   = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0

        lbl = labels[classes.index(cls)] if cls < len(labels) else str(cls)
        report[lbl] = {
            "precision": round(prec, 4),
            "recall":    round(rec,  4),
            "f1-score":  round(f1,   4),
            "support":   support
        }

    # Macro avg
    n = len(classes)
    report["macro avg"] = {
        "precision": round(sum(v["precision"] for v in report.values() if "support" in v) / n, 4),
        "recall":    round(sum(v["recall"]    for v in report.values() if "support" in v) / n, 4),
        "f1-score":  round(sum(v["f1-score"]  for v in report.values() if "support" in v) / n, 4),
        "support":   len(y_true)
    }

    return report


def print_report(report: Dict):
    """Pretty-print the classification report."""
    header = f"{'Class':<20} {'Precision':>10} {'Recall':>10} {'F1':>10} {'Support':>10}"
    print("\n" + "="*62)
    print("Classification Report")
    print("="*62)
    print(header)
    print("-"*62)
    for cls, metrics in report.items():
        print(f"{cls:<20} {metrics['precision']:>10.4f} {metrics['recall']:>10.4f} "
              f"{metrics['f1-score']:>10.4f} {metrics['support']:>10}")
    print("="*62 + "\n")


if __name__ == "__main__":
    y_true = [1]*80 + [0]*60 + [1]*10 + [0]*10
    y_pred = [1]*72 + [0]*8  + [0]*60 + [1]*8  + [0]*2 + [1]*10

    # Pad to same length
    n = min(len(y_true), len(y_pred))
    y_true, y_pred = y_true[:n], y_pred[:n]

    report = classification_report(y_true, y_pred, labels=["Irrelevant", "Relevant"])
    print_report(report)
    print(json.dumps(report, indent=2))
