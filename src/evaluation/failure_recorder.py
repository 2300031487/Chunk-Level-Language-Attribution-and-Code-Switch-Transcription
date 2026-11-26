"""Objective 2 (O2) Failure Taxonomy and Structured Failure Recorder.

Provides structured logging and categorization for ASR, language attribution,
and boundary detection errors.
"""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional


FAILURE_CATEGORIES = [
    "hindi_translated_to_english",
    "english_translated_to_hindi",
    "romanized_hindi_error",
    "code_switch_error",
    "language_id_error",
    "word_deletion",
    "word_insertion",
    "word_substitution",
    "chunk_boundary_error",
    "timestamp_drift_error",
    "short_utterance_error",
    "noise_degradation_error",
    "speaker_coarticulation_issue",
    "proper_noun_error",
    "audio_transcript_mismatch",
]


class FailureRecorder:
    def __init__(self, log_path: str | Path = "experiments/logs/failure_cases.json"):
        self.log_path = Path(log_path)
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self.records: List[Dict[str, Any]] = self._load()

    def _load(self) -> List[Dict[str, Any]]:
        if self.log_path.exists():
            try:
                return json.loads(self.log_path.read_text(encoding="utf-8"))
            except Exception:
                return []
        return []

    def save(self) -> None:
        self.log_path.write_text(json.dumps(self.records, indent=2, ensure_ascii=False), encoding="utf-8")

    def record_failure(
        self,
        category: str,
        audio_file: str,
        utterance_id: Optional[str],
        timestamp_interval: Optional[tuple[float, float]],
        reference_text: str,
        hypothesis_text: str,
        model_name: str,
        configuration: str,
        description: str,
        severity: str = "medium",  # low, medium, high, critical
    ) -> Dict[str, Any]:
        if category not in FAILURE_CATEGORIES:
            raise ValueError(f"Unknown failure category '{category}'. Valid: {FAILURE_CATEGORIES}")

        record = {
            "failure_id": f"FAIL_{len(self.records) + 1:04d}",
            "timestamp": datetime.now().isoformat(),
            "category": category,
            "severity": severity,
            "audio_file": audio_file,
            "utterance_id": utterance_id,
            "timestamp_interval": list(timestamp_interval) if timestamp_interval else None,
            "reference_text": reference_text,
            "hypothesis_text": hypothesis_text,
            "model_name": model_name,
            "configuration": configuration,
            "description": description,
        }
        self.records.append(record)
        self.save()
        return record

    def get_summary(self) -> Dict[str, Any]:
        counts: Dict[str, int] = {cat: 0 for cat in FAILURE_CATEGORIES}
        for r in self.records:
            c = r.get("category")
            if c in counts:
                counts[c] += 1
        return {
            "total_failures_recorded": len(self.records),
            "category_distribution": counts,
        }
