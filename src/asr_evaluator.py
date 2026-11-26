"""ASR benchmark utilities for MUCS reference comparison."""

from __future__ import annotations

import json
import re
import unicodedata
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional


DEVANAGARI_RE = re.compile(r"[\u0900-\u097F]")
LATIN_RE = re.compile(r"[A-Za-z]")


@dataclass(frozen=True)
class ReferenceSegment:
    utterance_id: str
    recording_id: str
    start: float
    end: float
    text: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "utterance_id": self.utterance_id,
            "recording_id": self.recording_id,
            "start": self.start,
            "end": self.end,
            "text": self.text,
        }


def normalize_for_asr_eval(text: str) -> str:
    """Normalize ASR text while preserving script and language identity."""

    text = unicodedata.normalize("NFC", text)
    text = text.casefold()
    text = re.sub(r"[^\w\s\u0900-\u097F]", " ", text, flags=re.UNICODE)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def tokenize_for_wer(text: str) -> list[str]:
    normalized = normalize_for_asr_eval(text)
    return normalized.split() if normalized else []


def chars_for_cer(text: str) -> list[str]:
    normalized = normalize_for_asr_eval(text)
    return list(normalized.replace(" ", ""))


def edit_distance(reference: list[str], prediction: list[str]) -> int:
    return edit_operations(reference, prediction)["distance"]


def edit_operations(reference: list[str], prediction: list[str]) -> dict[str, int]:
    """Return Levenshtein distance plus operation counts."""

    costs: list[list[int]] = [[0] * (len(prediction) + 1) for _ in range(len(reference) + 1)]
    ops: list[list[str]] = [[""] * (len(prediction) + 1) for _ in range(len(reference) + 1)]
    for i in range(1, len(reference) + 1):
        costs[i][0] = i
        ops[i][0] = "delete"
    for j in range(1, len(prediction) + 1):
        costs[0][j] = j
        ops[0][j] = "insert"

    for i, ref_item in enumerate(reference, start=1):
        for j, pred_item in enumerate(prediction, start=1):
            candidates = [
                (costs[i - 1][j] + 1, "delete"),
                (costs[i][j - 1] + 1, "insert"),
                (costs[i - 1][j - 1] + (0 if ref_item == pred_item else 1), "match" if ref_item == pred_item else "substitute"),
            ]
            costs[i][j], ops[i][j] = min(candidates, key=lambda item: item[0])

    i = len(reference)
    j = len(prediction)
    substitutions = deletions = insertions = 0
    while i > 0 or j > 0:
        op = ops[i][j]
        if op == "match":
            i -= 1
            j -= 1
        elif op == "substitute":
            substitutions += 1
            i -= 1
            j -= 1
        elif op == "delete":
            deletions += 1
            i -= 1
        elif op == "insert":
            insertions += 1
            j -= 1
        else:
            break

    return {
        "distance": costs[-1][-1],
        "substitutions": substitutions,
        "deletions": deletions,
        "insertions": insertions,
    }


def _legacy_edit_distance(reference: list[str], prediction: list[str]) -> int:
    previous = list(range(len(prediction) + 1))
    for i, ref_item in enumerate(reference, start=1):
        current = [i] + [0] * len(prediction)
        for j, pred_item in enumerate(prediction, start=1):
            substitution_cost = 0 if ref_item == pred_item else 1
            current[j] = min(
                previous[j] + 1,
                current[j - 1] + 1,
                previous[j - 1] + substitution_cost,
            )
        previous = current
    return previous[-1]


def error_rate(reference: list[str], prediction: list[str]) -> Optional[float]:
    if not reference:
        return None
    return edit_distance(reference, prediction) / len(reference)


def load_mucs_reference(
    transcripts_dir: str | Path,
    recording_id: str,
    *,
    start_time: float = 0.0,
    max_duration: Optional[float] = None,
) -> tuple[list[ReferenceSegment], str]:
    """Load MUCS segment transcripts overlapping the requested audio interval."""

    transcript_path = Path(transcripts_dir)
    segment_lines = (transcript_path / "segments").read_text(encoding="utf-8").splitlines()
    text_lines = (transcript_path / "text").read_text(encoding="utf-8").splitlines()

    text_by_utterance: dict[str, str] = {}
    for line in text_lines:
        utterance_id, text = line.split(maxsplit=1)
        text_by_utterance[utterance_id] = text

    end_time = None if max_duration is None else start_time + max_duration
    reference_segments: list[ReferenceSegment] = []
    for line in segment_lines:
        utterance_id, segment_recording_id, raw_start, raw_end = line.split()
        if segment_recording_id != recording_id:
            continue

        segment_start = float(raw_start)
        segment_end = float(raw_end)
        if segment_end <= start_time:
            continue
        if end_time is not None and segment_start >= end_time:
            continue

        reference_segments.append(
            ReferenceSegment(
                utterance_id=utterance_id,
                recording_id=segment_recording_id,
                start=segment_start,
                end=segment_end,
                text=text_by_utterance[utterance_id],
            )
        )

    reference_text = " ".join(segment.text for segment in reference_segments)
    return reference_segments, reference_text


def script_token_counts(text: str) -> dict[str, int]:
    counts = {"hi": 0, "latin": 0, "other": 0, "mixed": 0}
    for token in tokenize_for_wer(text):
        has_devanagari = bool(DEVANAGARI_RE.search(token))
        has_latin = bool(LATIN_RE.search(token))
        if has_devanagari and has_latin:
            counts["mixed"] += 1
        elif has_devanagari:
            counts["hi"] += 1
        elif has_latin:
            counts["latin"] += 1
        else:
            counts["other"] += 1
    return counts


def evaluate_transcript(reference_text: str, prediction_text: str) -> dict[str, Any]:
    reference_words = tokenize_for_wer(reference_text)
    prediction_words = tokenize_for_wer(prediction_text)
    reference_chars = chars_for_cer(reference_text)
    prediction_chars = chars_for_cer(prediction_text)
    reference_script_counts = script_token_counts(reference_text)
    prediction_script_counts = script_token_counts(prediction_text)
    word_ops = edit_operations(reference_words, prediction_words)
    char_ops = edit_operations(reference_chars, prediction_chars)

    return {
        "wer": error_rate(reference_words, prediction_words),
        "cer": error_rate(reference_chars, prediction_chars),
        "word_substitutions": word_ops["substitutions"],
        "word_deletions": word_ops["deletions"],
        "word_insertions": word_ops["insertions"],
        "char_substitutions": char_ops["substitutions"],
        "char_deletions": char_ops["deletions"],
        "char_insertions": char_ops["insertions"],
        "reference_word_count": len(reference_words),
        "prediction_word_count": len(prediction_words),
        "prediction_reference_word_ratio": (
            len(prediction_words) / len(reference_words) if reference_words else None
        ),
        "reference_hindi_script_tokens": reference_script_counts["hi"],
        "reference_latin_script_tokens": reference_script_counts["latin"],
        "prediction_devanagari_tokens": prediction_script_counts["hi"],
        "prediction_latin_tokens": prediction_script_counts["latin"],
        "reference_other_tokens": reference_script_counts["other"],
        "prediction_other_tokens": prediction_script_counts["other"],
        "reference_mixed_script_tokens": reference_script_counts["mixed"],
        "prediction_mixed_script_tokens": prediction_script_counts["mixed"],
    }


def qualitative_analysis(reference_text: str, prediction_text: str) -> dict[str, Any]:
    reference_tokens = tokenize_for_wer(reference_text)
    prediction_tokens = tokenize_for_wer(prediction_text)
    prediction_set = set(prediction_tokens)
    reference_set = set(reference_tokens)

    reference_hindi = [token for token in reference_tokens if DEVANAGARI_RE.search(token)]
    reference_latin = [token for token in reference_tokens if LATIN_RE.search(token) and not DEVANAGARI_RE.search(token)]
    prediction_devanagari = [token for token in prediction_tokens if DEVANAGARI_RE.search(token)]
    prediction_latin = [token for token in prediction_tokens if LATIN_RE.search(token) and not DEVANAGARI_RE.search(token)]

    preserved_hindi = [token for token in reference_hindi if token in prediction_set]
    preserved_english = [token for token in reference_latin if token in prediction_set]
    omitted_examples = [token for token in reference_tokens if token not in prediction_set][:30]
    insertion_examples = [token for token in prediction_tokens if token not in reference_set][:30]

    return {
        "hindi_reference_tokens_sample": reference_hindi[:30],
        "hindi_tokens_preserved_sample": preserved_hindi[:30],
        "english_reference_tokens_sample": reference_latin[:30],
        "english_terms_preserved_sample": preserved_english[:30],
        "prediction_devanagari_tokens_sample": prediction_devanagari[:30],
        "prediction_latin_tokens_sample": prediction_latin[:30],
        "omission_examples": omitted_examples,
        "insertion_examples": insertion_examples,
        "hindi_appears_translated_or_normalized_to_english": bool(reference_hindi)
        and not bool(prediction_devanagari),
    }


def write_json(path: str | Path, payload: dict[str, Any]) -> Path:
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    return output_path
