"""Objective 2 (O2) Code-Switch Boundary Evaluation Metrics.

Computes:
- Boundary Precision, Recall, F1 with configurable temporal tolerance (default +-0.25s)
- Mean and Median Absolute Boundary Timing Errors for matched boundaries
- Support for type-specific matching (e.g. hi_to_en, en_to_hi) or presence-only matching
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Tuple


def evaluate_boundaries(
    gold_boundaries: List[Dict[str, Any]],
    predicted_boundaries: List[Dict[str, Any]],
    tolerance_seconds: float = 0.25,
    match_transition_type: bool = True,
) -> Dict[str, Any]:
    """Evaluate predicted code-switch boundaries against ground-truth boundaries.

    Parameters:
    - gold_boundaries: list of dicts with 'boundary_time' and optional 'transition'
    - predicted_boundaries: list of dicts with 'boundary_time' and optional 'transition'
    - tolerance_seconds: maximum time delta for a true positive match
    - match_transition_type: whether the switch direction (e.g. hi_to_en) must match
    """
    g_matched = [False] * len(gold_boundaries)
    p_matched = [False] * len(predicted_boundaries)
    timing_errors: List[float] = []

    # Sort candidates by time
    sorted_p_indices = sorted(range(len(predicted_boundaries)), key=lambda i: predicted_boundaries[i]["boundary_time"])

    for p_idx in sorted_p_indices:
        p_bound = predicted_boundaries[p_idx]
        p_time = p_bound["boundary_time"]
        p_trans = p_bound.get("transition")

        best_g_idx = None
        best_delta = float("inf")

        for g_idx, g_bound in enumerate(gold_boundaries):
            if g_matched[g_idx]:
                continue

            g_time = g_bound["boundary_time"]
            g_trans = g_bound.get("transition")

            if match_transition_type and p_trans and g_trans and p_trans != g_trans:
                continue

            delta = abs(p_time - g_time)
            if delta <= tolerance_seconds and delta < best_delta:
                best_delta = delta
                best_g_idx = g_idx

        if best_g_idx is not None:
            g_matched[best_g_idx] = True
            p_matched[p_idx] = True
            timing_errors.append(best_delta)

    tp = sum(p_matched)
    fp = len(predicted_boundaries) - tp
    fn = len(gold_boundaries) - tp

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2 * precision * recall) / (precision + recall) if (precision + recall) > 0 else 0.0

    mean_timing_error = sum(timing_errors) / len(timing_errors) if timing_errors else None
    median_timing_error = (
        sorted(timing_errors)[len(timing_errors) // 2] if timing_errors else None
    )

    return {
        "tolerance_seconds": tolerance_seconds,
        "match_transition_type": match_transition_type,
        "true_positives": tp,
        "false_positives": fp,
        "false_negatives": fn,
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
        "mean_timing_error": round(mean_timing_error, 4) if mean_timing_error is not None else None,
        "median_timing_error": round(median_timing_error, 4) if median_timing_error is not None else None,
        "total_gold_boundaries": len(gold_boundaries),
        "total_predicted_boundaries": len(predicted_boundaries),
    }
