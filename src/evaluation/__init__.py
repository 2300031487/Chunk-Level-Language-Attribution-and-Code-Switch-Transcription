"""Evaluation package for Objective 2 (O2)."""

from src.evaluation.boundary_metrics import evaluate_boundaries
from src.evaluation.failure_recorder import FailureRecorder
from src.evaluation.language_metrics import compute_language_attribution_metrics
from src.evaluation.timestamp_metrics import evaluate_word_timestamps
from src.evaluation.transcription_metrics import compute_cer, compute_wer, normalize_text

__all__ = [
    "compute_wer",
    "compute_cer",
    "normalize_text",
    "compute_language_attribution_metrics",
    "evaluate_boundaries",
    "evaluate_word_timestamps",
    "FailureRecorder",
]
