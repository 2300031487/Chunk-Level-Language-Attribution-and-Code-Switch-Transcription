"""Objective 2 (O2) Word-Level Timestamp Evaluation Metrics.

Computes:
- Start-time error: |pred_start - gold_start|
- End-time error: |pred_end - gold_end|
- Mean Absolute Timing Error (MAE)
- Median Absolute Timing Error
- Fraction/Percentage of word boundaries within tolerances (<0.10s, <0.25s, <0.50s)
"""

from __future__ import annotations

import statistics
from typing import Any, Dict, List, Optional


def evaluate_word_timestamps(
    gold_words: List[Dict[str, Any]],
    predicted_words: List[Dict[str, Any]],
    tolerances: Optional[List[float]] = None,
) -> Dict[str, Any]:
    """Evaluate acoustic word timestamp precision against ground truth.

    Matches words by order or word_idx/token.
    """
    if tolerances is None:
        tolerances = [0.10, 0.25, 0.50]

    paired_count = min(len(gold_words), len(predicted_words))
    if paired_count == 0:
        return {
            "evaluated_words": 0,
            "mean_start_error": None,
            "mean_end_error": None,
            "mean_absolute_error": None,
            "median_absolute_error": None,
            "within_tolerance": {f"within_{t}s": 0.0 for t in tolerances},
        }

    start_errors: List[float] = []
    end_errors: List[float] = []
    all_boundary_errors: List[float] = []

    for i in range(paired_count):
        gw = gold_words[i]
        pw = predicted_words[i]

        g_st, g_et = gw["start_time"], gw["end_time"]
        p_st, p_et = pw["start_time"], pw["end_time"]

        if g_st is not None and p_st is not None:
            s_err = round(abs(p_st - g_st), 6)
            start_errors.append(s_err)
            all_boundary_errors.append(s_err)

        if g_et is not None and p_et is not None:
            e_err = round(abs(p_et - g_et), 6)
            end_errors.append(e_err)
            all_boundary_errors.append(e_err)

    if not all_boundary_errors:
        return {
            "evaluated_words": paired_count,
            "mean_start_error": None,
            "mean_end_error": None,
            "mean_absolute_error": None,
            "median_absolute_error": None,
            "within_tolerance": {f"within_{t}s": 0.0 for t in tolerances},
        }

    mean_start = statistics.mean(start_errors) if start_errors else 0.0
    mean_end = statistics.mean(end_errors) if end_errors else 0.0
    mae = statistics.mean(all_boundary_errors)
    med_err = statistics.median(all_boundary_errors)

    within_tol: Dict[str, float] = {}
    for t in tolerances:
        pct = sum(1 for e in all_boundary_errors if e <= t) / len(all_boundary_errors)
        within_tol[f"within_{t}s"] = round(pct, 4)

    return {
        "evaluated_words": paired_count,
        "mean_start_error": round(mean_start, 4),
        "mean_end_error": round(mean_end, 4),
        "mean_absolute_error": round(mae, 4),
        "median_absolute_error": round(med_err, 4),
        "within_tolerance": within_tol,
    }
