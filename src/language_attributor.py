"""Stage 3.1 script-based word-level language attribution baseline."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
from statistics import mean
from typing import Any, Literal, Optional
import unicodedata


LanguageLabel = Literal["hi", "en", "other"]
SUPPORTED_LABELS: set[str] = {"hi", "en", "other"}


@dataclass(frozen=True)
class AttributionStats:
    total_words: int
    hi_words: int
    en_words: int
    other_words: int
    hi_percent: float
    en_percent: float
    other_percent: float
    min_word_probability: Optional[float]
    max_word_probability: Optional[float]
    mean_word_probability: Optional[float]

    def to_dict(self) -> dict[str, Any]:
        return {
            "total_words": self.total_words,
            "hi_words": self.hi_words,
            "en_words": self.en_words,
            "other_words": self.other_words,
            "hi_percent": self.hi_percent,
            "en_percent": self.en_percent,
            "other_percent": self.other_percent,
            "min_word_probability": self.min_word_probability,
            "max_word_probability": self.max_word_probability,
            "mean_word_probability": self.mean_word_probability,
        }


def attribute_word_language(word: str) -> LanguageLabel:
    """Assign hi/en/other using only Unicode script evidence."""

    devanagari = 0
    latin = 0
    unsupported = 0

    for char in word.strip():
        if _is_devanagari_text_char(char):
            devanagari += 1
            continue
        if not char.isalpha():
            continue
        if _is_latin(char):
            latin += 1
        else:
            unsupported += 1

    alphabetic = devanagari + latin + unsupported
    if alphabetic == 0:
        return "other"
    if devanagari > latin and devanagari > unsupported:
        return "hi"
    if latin > devanagari and latin > unsupported:
        return "en"
    return "other"


def annotate_transcription(result: dict[str, Any]) -> dict[str, Any]:
    """Return a copy of a normalized Whisper result with word language labels."""

    annotated = deepcopy(result)
    probabilities: list[float] = []
    counts = {"hi": 0, "en": 0, "other": 0}

    for segment in annotated.get("segments", []):
        for word in segment.get("words", []):
            label = attribute_word_language(str(word.get("word", "")))
            word["language"] = label
            counts[label] += 1

            probability = word.get("probability")
            if isinstance(probability, int | float):
                probabilities.append(float(probability))

    total_words = sum(counts.values())
    stats = AttributionStats(
        total_words=total_words,
        hi_words=counts["hi"],
        en_words=counts["en"],
        other_words=counts["other"],
        hi_percent=_percentage(counts["hi"], total_words),
        en_percent=_percentage(counts["en"], total_words),
        other_percent=_percentage(counts["other"], total_words),
        min_word_probability=min(probabilities) if probabilities else None,
        max_word_probability=max(probabilities) if probabilities else None,
        mean_word_probability=mean(probabilities) if probabilities else None,
    )

    annotated["language_attribution"] = {
        "stage": "3.1",
        "method": "unicode_script_baseline",
        "description": (
            "Stage 3.1 - Script-Based Language Attribution Baseline. "
            "This intentionally simple method uses Unicode script counts only "
            "and does not solve code-switch language attribution."
        ),
        "labels": sorted(SUPPORTED_LABELS),
        "stats": stats.to_dict(),
    }
    return annotated


def validate_attribution(
    baseline: dict[str, Any],
    annotated: dict[str, Any],
) -> list[str]:
    """Validate that attribution preserved baseline structure and key values."""

    errors: list[str] = []
    baseline_segments = baseline.get("segments", [])
    annotated_segments = annotated.get("segments", [])

    if len(baseline_segments) != len(annotated_segments):
        errors.append("Segment count changed")
        return errors

    baseline_words = _flatten_words(baseline)
    annotated_words = _flatten_words(annotated)
    if len(baseline_words) != len(annotated_words):
        errors.append("Word count changed")

    for index, (baseline_word, annotated_word) in enumerate(zip(baseline_words, annotated_words)):
        label = annotated_word.get("language")
        if label not in SUPPORTED_LABELS:
            errors.append(f"Word {index} has invalid language label: {label}")
        if "language" not in annotated_word:
            errors.append(f"Word {index} is missing a language label")
        for field in ("word", "start", "end", "probability"):
            if baseline_word.get(field) != annotated_word.get(field):
                errors.append(f"Word {index} changed field: {field}")

    return errors


def _flatten_words(result: dict[str, Any]) -> list[dict[str, Any]]:
    return [
        word
        for segment in result.get("segments", [])
        for word in segment.get("words", [])
    ]


def _is_devanagari(char: str) -> bool:
    return "\u0900" <= char <= "\u097f"


def _is_devanagari_text_char(char: str) -> bool:
    return _is_devanagari(char) and unicodedata.category(char)[0] in {"L", "M"}


def _is_latin(char: str) -> bool:
    with_context = unicodedata.name(char, "")
    return "LATIN" in with_context


def _percentage(count: int, total: int) -> float:
    if total == 0:
        return 0.0
    return round((count / total) * 100, 4)
