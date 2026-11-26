"""Objective 2 (O2) Language Attribution Evaluation Metrics.

Computes:
- Per-language Precision, Recall, F1 for ['hi', 'en', 'other']
- Macro-averaged F1 and Weighted F1
- Confusion Matrix
"""

from __future__ import annotations

from collections import Counter
from typing import Any, Dict, List, Optional, Set


TARGET_CLASSES = ["hi", "en", "other"]


def compute_language_attribution_metrics(
    gold_labels: List[str],
    pred_labels: List[str],
    classes: Optional[List[str]] = None,
) -> Dict[str, Any]:
    """Calculate multi-class language attribution evaluation metrics."""
    if len(gold_labels) != len(pred_labels):
        raise ValueError(
            f"Length mismatch between gold ({len(gold_labels)}) and pred ({len(pred_labels)}) labels."
        )

    target_classes = classes or TARGET_CLASSES

    # Initialize confusion matrix: cm[gold][pred]
    cm: Dict[str, Dict[str, int]] = {
        g: {p: 0 for p in target_classes} for g in target_classes
    }

    total_valid = 0
    correct = 0

    for g, p in zip(gold_labels, pred_labels):
        if g not in target_classes or p not in target_classes:
            continue
        cm[g][p] += 1
        total_valid += 1
        if g == p:
            correct += 1

    per_class: Dict[str, Dict[str, float]] = {}
    f1_list: List[float] = []

    for c in target_classes:
        tp = cm[c][c]
        fp = sum(cm[g][c] for g in target_classes if g != c)
        fn = sum(cm[c][p] for p in target_classes if p != c)
        support = tp + fn

        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2 * prec * rec) / (prec + rec) if (prec + rec) > 0 else 0.0

        per_class[c] = {
            "precision": round(prec, 4),
            "recall": round(rec, 4),
            "f1": round(f1, 4),
            "support": support,
        }
        f1_list.append(f1)

    macro_f1 = sum(f1_list) / len(f1_list) if f1_list else 0.0
    accuracy = correct / total_valid if total_valid > 0 else 0.0

    # Weighted F1
    weighted_f1 = 0.0
    if total_valid > 0:
        weighted_f1 = sum(per_class[c]["f1"] * per_class[c]["support"] for c in target_classes) / total_valid

    return {
        "accuracy": round(accuracy, 4),
        "macro_f1": round(macro_f1, 4),
        "weighted_f1": round(weighted_f1, 4),
        "total_evaluated_tokens": total_valid,
        "per_class": per_class,
        "confusion_matrix": cm,
    }
