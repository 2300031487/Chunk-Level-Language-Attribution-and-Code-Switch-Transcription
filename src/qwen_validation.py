"""Qwen Hinglish validation utilities for MUCS segment-level ASR benchmarking."""

from __future__ import annotations

import json
import random
import time
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path
from statistics import mean
from typing import Any, Iterable, Optional

import numpy as np
import soundfile as sf

from .asr_evaluator import (
    chars_for_cer,
    edit_operations,
    evaluate_transcript,
    normalize_for_asr_eval,
    tokenize_for_wer,
)


DEFAULT_MODEL = "moorlee/qwen3-asr-0.6b-hinglish-openslr104-v2"
TECHNICAL_TERMS = {
    "libreoffice",
    "liberoffice",
    "libre",
    "office",
    "impress",
    "slide",
    "slides",
    "master",
    "design",
    "tutorial",
    "operating",
    "system",
    "background",
    "backgrounds",
    "layout",
    "layouts",
    "linux",
    "gnu",
    "suite",
}


@dataclass(frozen=True)
class MUCSSegment:
    utt_id: str
    recording_id: str
    speaker_id: str
    start: float
    end: float
    reference: str

    @property
    def duration(self) -> float:
        return self.end - self.start

    def to_manifest_dict(self, categories: list[str]) -> dict[str, Any]:
        return {
            "utt_id": self.utt_id,
            "recording_id": self.recording_id,
            "speaker_id": self.speaker_id,
            "start": self.start,
            "end": self.end,
            "duration": self.duration,
            "categories": categories,
        }


def parse_wav_scp(path: str | Path) -> dict[str, str]:
    mapping = {}
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        recording_id, wav_path = line.split(maxsplit=1)
        mapping[recording_id] = wav_path
    return mapping


def parse_text(path: str | Path) -> dict[str, str]:
    mapping = {}
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        utt_id, text = line.split(maxsplit=1)
        mapping[utt_id] = text
    return mapping


def parse_utt2spk(path: str | Path) -> dict[str, str]:
    mapping = {}
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        utt_id, speaker_id = line.split(maxsplit=1)
        mapping[utt_id] = speaker_id
    return mapping


def parse_segments(path: str | Path) -> list[tuple[str, str, float, float]]:
    rows = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        utt_id, recording_id, raw_start, raw_end = line.split()
        start = float(raw_start)
        end = float(raw_end)
        validate_timestamps(start, end, utt_id)
        rows.append((utt_id, recording_id, start, end))
    return rows


def validate_timestamps(start: float, end: float, utt_id: str = "") -> None:
    if start < 0:
        raise ValueError(f"Segment {utt_id} has negative start: {start}")
    if end <= start:
        raise ValueError(f"Segment {utt_id} has non-positive duration: {start}-{end}")


def load_mucs_segments(dataset_dir: str | Path) -> tuple[dict[str, str], list[MUCSSegment]]:
    dataset_path = Path(dataset_dir)
    transcripts = dataset_path / "transcripts"
    wav_map = parse_wav_scp(transcripts / "wav.scp")
    text_map = parse_text(transcripts / "text")
    utt2spk = parse_utt2spk(transcripts / "utt2spk")
    rows = parse_segments(transcripts / "segments")

    segments = [
        MUCSSegment(
            utt_id=utt_id,
            recording_id=recording_id,
            speaker_id=utt2spk[utt_id],
            start=start,
            end=end,
            reference=text_map[utt_id],
        )
        for utt_id, recording_id, start, end in rows
    ]
    return wav_map, segments


def token_script(token: str) -> str:
    has_devanagari = any("\u0900" <= char <= "\u097f" for char in token)
    has_latin = any(("a" <= char <= "z") or ("A" <= char <= "Z") for char in token)
    if has_devanagari and has_latin:
        return "mixed"
    if has_devanagari:
        return "devanagari"
    if has_latin:
        return "latin"
    return "other"


def script_statistics(text: str) -> dict[str, Any]:
    tokens = tokenize_for_wer(text)
    scripts = [token_script(token) for token in tokens]
    counts = Counter(scripts)
    transitions = sum(
        1
        for left, right in zip(scripts, scripts[1:])
        if left in {"devanagari", "latin"} and right in {"devanagari", "latin"} and left != right
    )
    return {
        "total_tokens": len(tokens),
        "devanagari_tokens": counts["devanagari"],
        "latin_tokens": counts["latin"],
        "other_tokens": counts["other"],
        "mixed_tokens": counts["mixed"],
        "has_code_switch": counts["devanagari"] > 0 and counts["latin"] > 0,
        "script_transitions": transitions,
    }


def assign_categories(segment: MUCSSegment) -> list[str]:
    stats = script_statistics(segment.reference)
    total = max(stats["total_tokens"], 1)
    latin_ratio = stats["latin_tokens"] / total
    devanagari_ratio = stats["devanagari_tokens"] / total
    normalized_tokens = set(tokenize_for_wer(segment.reference))

    categories = []
    if devanagari_ratio >= 0.75:
        categories.append("hindi_dominant")
    if stats["devanagari_tokens"] > 0 and stats["latin_tokens"] > 0:
        categories.append("mixed")
    if latin_ratio >= 0.35:
        categories.append("latin_heavy")
    if stats["script_transitions"] >= 3:
        categories.append("frequent_switch")
    if normalized_tokens & TECHNICAL_TERMS:
        categories.append("technical")
    return categories or ["other"]


def select_representative_segments(
    segments: list[MUCSSegment],
    num_segments: int,
    seed: int,
) -> list[MUCSSegment]:
    rng = random.Random(seed)
    shuffled = list(segments)
    rng.shuffle(shuffled)

    by_category: dict[str, list[MUCSSegment]] = defaultdict(list)
    category_order = ["hindi_dominant", "mixed", "latin_heavy", "frequent_switch", "technical"]
    for segment in shuffled:
        for category in assign_categories(segment):
            if category in category_order:
                by_category[category].append(segment)

    selected: list[MUCSSegment] = []
    selected_ids: set[str] = set()
    speaker_counts: Counter[str] = Counter()
    recording_counts: Counter[str] = Counter()

    while len(selected) < num_segments:
        added_this_round = False
        for category in category_order:
            candidates = [
                segment
                for segment in by_category.get(category, [])
                if segment.utt_id not in selected_ids
            ]
            if not candidates:
                continue
            candidates.sort(key=lambda segment: (speaker_counts[segment.speaker_id], recording_counts[segment.recording_id], segment.utt_id))
            chosen = candidates[0]
            selected.append(chosen)
            selected_ids.add(chosen.utt_id)
            speaker_counts[chosen.speaker_id] += 1
            recording_counts[chosen.recording_id] += 1
            added_this_round = True
            if len(selected) >= num_segments:
                break
        if not added_this_round:
            break

    if len(selected) < num_segments:
        remaining = [segment for segment in shuffled if segment.utt_id not in selected_ids]
        remaining.sort(key=lambda segment: (speaker_counts[segment.speaker_id], recording_counts[segment.recording_id], segment.utt_id))
        selected.extend(remaining[: num_segments - len(selected)])

    return selected[:num_segments]


def load_audio_segment(dataset_dir: str | Path, wav_map: dict[str, str], segment: MUCSSegment) -> tuple[np.ndarray, int]:
    dataset_path = Path(dataset_dir)
    wav_path = Path(wav_map[segment.recording_id])
    if not wav_path.is_absolute():
        wav_path = dataset_path / wav_path
    samples, sample_rate = sf.read(str(wav_path), dtype="float32")
    if samples.ndim > 1:
        samples = samples.mean(axis=1)
    start_sample = int(round(segment.start * sample_rate))
    end_sample = int(round(segment.end * sample_rate))
    return np.asarray(samples[start_sample:end_sample], dtype=np.float32), sample_rate


def align_tokens(reference: list[str], prediction: list[str]) -> list[tuple[str | None, str | None]]:
    costs = [[0] * (len(prediction) + 1) for _ in range(len(reference) + 1)]
    ops = [[""] * (len(prediction) + 1) for _ in range(len(reference) + 1)]
    for i in range(1, len(reference) + 1):
        costs[i][0] = i
        ops[i][0] = "delete"
    for j in range(1, len(prediction) + 1):
        costs[0][j] = j
        ops[0][j] = "insert"
    for i, ref in enumerate(reference, start=1):
        for j, pred in enumerate(prediction, start=1):
            choices = [
                (costs[i - 1][j] + 1, "delete"),
                (costs[i][j - 1] + 1, "insert"),
                (costs[i - 1][j - 1] + (0 if ref == pred else 1), "match" if ref == pred else "substitute"),
            ]
            costs[i][j], ops[i][j] = min(choices, key=lambda item: item[0])

    aligned = []
    i = len(reference)
    j = len(prediction)
    while i > 0 or j > 0:
        op = ops[i][j]
        if op in {"match", "substitute"}:
            aligned.append((reference[i - 1], prediction[j - 1]))
            i -= 1
            j -= 1
        elif op == "delete":
            aligned.append((reference[i - 1], None))
            i -= 1
        elif op == "insert":
            aligned.append((None, prediction[j - 1]))
            j -= 1
        else:
            break
    return list(reversed(aligned))


def script_preservation_diagnostic(reference: str, prediction: str) -> dict[str, Any]:
    aligned = align_tokens(tokenize_for_wer(reference), tokenize_for_wer(prediction))
    totals = {
        "eligible_devanagari_reference_tokens": 0,
        "devanagari_reference_tokens_aligned_to_devanagari_prediction": 0,
        "eligible_latin_reference_tokens": 0,
        "latin_reference_tokens_aligned_to_latin_prediction": 0,
    }
    for ref, pred in aligned:
        if ref is None:
            continue
        ref_script = token_script(ref)
        pred_script = token_script(pred) if pred is not None else "deleted"
        if ref_script == "devanagari":
            totals["eligible_devanagari_reference_tokens"] += 1
            if pred_script == "devanagari":
                totals["devanagari_reference_tokens_aligned_to_devanagari_prediction"] += 1
        elif ref_script == "latin":
            totals["eligible_latin_reference_tokens"] += 1
            if pred_script == "latin":
                totals["latin_reference_tokens_aligned_to_latin_prediction"] += 1

    dev_total = totals["eligible_devanagari_reference_tokens"]
    lat_total = totals["eligible_latin_reference_tokens"]
    totals["devanagari_script_preservation_rate"] = (
        totals["devanagari_reference_tokens_aligned_to_devanagari_prediction"] / dev_total if dev_total else None
    )
    totals["latin_script_preservation_rate"] = (
        totals["latin_reference_tokens_aligned_to_latin_prediction"] / lat_total if lat_total else None
    )
    totals["note"] = "Project-specific diagnostic using edit-distance token alignment; not a standard ASR metric."
    return totals


def evaluate_segment(segment: MUCSSegment, prediction: str, categories: list[str]) -> dict[str, Any]:
    metrics = evaluate_transcript(segment.reference, prediction)
    ref_stats = script_statistics(segment.reference)
    pred_stats = script_statistics(prediction)
    preservation = script_preservation_diagnostic(segment.reference, prediction)
    return {
        "utt_id": segment.utt_id,
        "recording_id": segment.recording_id,
        "speaker_id": segment.speaker_id,
        "start": segment.start,
        "end": segment.end,
        "duration": segment.duration,
        "category": categories[0],
        "categories": categories,
        "reference": segment.reference,
        "prediction": prediction,
        "wer": metrics["wer"],
        "cer": metrics["cer"],
        "substitutions": metrics["word_substitutions"],
        "deletions": metrics["word_deletions"],
        "insertions": metrics["word_insertions"],
        "reference_word_count": metrics["reference_word_count"],
        "predicted_word_count": metrics["prediction_word_count"],
        "prediction_reference_ratio": metrics["prediction_reference_word_ratio"],
        "reference_devanagari_tokens": ref_stats["devanagari_tokens"],
        "reference_latin_tokens": ref_stats["latin_tokens"],
        "reference_other_tokens": ref_stats["other_tokens"],
        "predicted_devanagari_tokens": pred_stats["devanagari_tokens"],
        "predicted_latin_tokens": pred_stats["latin_tokens"],
        "predicted_other_tokens": pred_stats["other_tokens"],
        "reference_has_code_switch": ref_stats["has_code_switch"],
        "reference_script_transitions": ref_stats["script_transitions"],
        "prediction_has_code_switch": pred_stats["has_code_switch"],
        "prediction_script_transitions": pred_stats["script_transitions"],
        "script_preservation_diagnostics": preservation,
        "status": "success",
    }


def aggregate_results(segment_results: list[dict[str, Any]], requested: int) -> dict[str, Any]:
    successes = [result for result in segment_results if result.get("status") == "success"]
    failures = [result for result in segment_results if result.get("status") != "success"]

    total_reference_words = sum(result["reference_word_count"] for result in successes)
    total_predicted_words = sum(result["predicted_word_count"] for result in successes)
    total_reference_chars = sum(len(chars_for_cer(result["reference"])) for result in successes)
    total_char_ops = Counter()
    for result in successes:
        ops = edit_operations(chars_for_cer(result["reference"]), chars_for_cer(result["prediction"]))
        total_char_ops.update({
            "substitutions": ops["substitutions"],
            "deletions": ops["deletions"],
            "insertions": ops["insertions"],
        })

    total_substitutions = sum(result["substitutions"] for result in successes)
    total_deletions = sum(result["deletions"] for result in successes)
    total_insertions = sum(result["insertions"] for result in successes)
    preservation = aggregate_preservation(successes)

    aggregate = {
        "total_segments_requested": requested,
        "total_segments_successful": len(successes),
        "total_segments_failed": len(failures),
        "total_reference_words": total_reference_words,
        "total_predicted_words": total_predicted_words,
        "overall_WER": (
            (total_substitutions + total_deletions + total_insertions) / total_reference_words
            if total_reference_words
            else None
        ),
        "overall_CER": (
            (total_char_ops["substitutions"] + total_char_ops["deletions"] + total_char_ops["insertions"]) / total_reference_chars
            if total_reference_chars
            else None
        ),
        "total_substitutions": total_substitutions,
        "total_deletions": total_deletions,
        "total_insertions": total_insertions,
        "overall_prediction_reference_ratio": (
            total_predicted_words / total_reference_words if total_reference_words else None
        ),
        "total_reference_devanagari_tokens": sum(result["reference_devanagari_tokens"] for result in successes),
        "total_reference_latin_tokens": sum(result["reference_latin_tokens"] for result in successes),
        "total_predicted_devanagari_tokens": sum(result["predicted_devanagari_tokens"] for result in successes),
        "total_predicted_latin_tokens": sum(result["predicted_latin_tokens"] for result in successes),
        "script_preservation_diagnostics": preservation,
        "code_switch_segment_count": sum(1 for result in successes if result["reference_has_code_switch"]),
        "mean_segment_duration": mean([result["duration"] for result in successes]) if successes else None,
        "category_breakdown": aggregate_by_category(successes),
    }
    return aggregate


def aggregate_preservation(results: list[dict[str, Any]]) -> dict[str, Any]:
    keys = [
        "eligible_devanagari_reference_tokens",
        "devanagari_reference_tokens_aligned_to_devanagari_prediction",
        "eligible_latin_reference_tokens",
        "latin_reference_tokens_aligned_to_latin_prediction",
    ]
    totals = {key: sum(result["script_preservation_diagnostics"][key] for result in results) for key in keys}
    dev_total = totals["eligible_devanagari_reference_tokens"]
    lat_total = totals["eligible_latin_reference_tokens"]
    totals["devanagari_script_preservation_rate"] = (
        totals["devanagari_reference_tokens_aligned_to_devanagari_prediction"] / dev_total if dev_total else None
    )
    totals["latin_script_preservation_rate"] = (
        totals["latin_reference_tokens_aligned_to_latin_prediction"] / lat_total if lat_total else None
    )
    totals["note"] = "Project-specific diagnostic using edit-distance token alignment; not a standard ASR metric."
    return totals


def aggregate_by_category(results: list[dict[str, Any]]) -> dict[str, Any]:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for result in results:
        for category in result.get("categories", [result["category"]]):
            grouped[category].append(result)

    breakdown = {}
    for category, rows in grouped.items():
        ref_words = sum(row["reference_word_count"] for row in rows)
        pred_words = sum(row["predicted_word_count"] for row in rows)
        subs = sum(row["substitutions"] for row in rows)
        dels = sum(row["deletions"] for row in rows)
        ins = sum(row["insertions"] for row in rows)
        breakdown[category] = {
            "segments": len(rows),
            "reference_words": ref_words,
            "predicted_words": pred_words,
            "wer": (subs + dels + ins) / ref_words if ref_words else None,
            "prediction_reference_ratio": pred_words / ref_words if ref_words else None,
            "mean_segment_duration": mean([row["duration"] for row in rows]) if rows else None,
            "reference_devanagari_tokens": sum(row["reference_devanagari_tokens"] for row in rows),
            "reference_latin_tokens": sum(row["reference_latin_tokens"] for row in rows),
            "predicted_devanagari_tokens": sum(row["predicted_devanagari_tokens"] for row in rows),
            "predicted_latin_tokens": sum(row["predicted_latin_tokens"] for row in rows),
        }
    return breakdown


def write_json(path: str | Path, payload: Any) -> Path:
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    return output_path


def create_summary_text(model: str, dataset: str, seed: int, requested: int, aggregate: dict[str, Any]) -> str:
    lines = [
        "Qwen Hinglish ASR Validation",
        "=============================",
        "",
        f"Model: {model}",
        f"Dataset: {dataset}",
        f"Subset: {requested} segments",
        f"Seed: {seed}",
        "",
        f"Successful: {aggregate['total_segments_successful']}",
        f"Failed: {aggregate['total_segments_failed']}",
        "",
        f"Overall WER: {aggregate['overall_WER']}",
        f"Overall CER: {aggregate['overall_CER']}",
        f"Substitutions: {aggregate['total_substitutions']}",
        f"Deletions: {aggregate['total_deletions']}",
        f"Insertions: {aggregate['total_insertions']}",
        f"Reference words: {aggregate['total_reference_words']}",
        f"Predicted words: {aggregate['total_predicted_words']}",
        f"Prediction/reference ratio: {aggregate['overall_prediction_reference_ratio']}",
        "",
        f"Reference Devanagari: {aggregate['total_reference_devanagari_tokens']}",
        f"Reference Latin: {aggregate['total_reference_latin_tokens']}",
        f"Predicted Devanagari: {aggregate['total_predicted_devanagari_tokens']}",
        f"Predicted Latin: {aggregate['total_predicted_latin_tokens']}",
        f"Code-switch segments: {aggregate['code_switch_segment_count']}",
        "",
        "Category breakdown:",
    ]
    for category, stats in sorted(aggregate["category_breakdown"].items()):
        lines.append(
            f"- {category}: segments={stats['segments']}, WER={stats['wer']}, "
            f"ref_words={stats['reference_words']}, pred_words={stats['predicted_words']}"
        )
    lines.extend(
        [
            "",
            "Limitations:",
            "- This subset is not the complete MUCS dataset.",
            "- Script preservation is a project-specific diagnostic, not a standard ASR metric.",
            "- Script does not necessarily equal spoken language.",
            "- The dataset does not provide explicit word-level language ground truth.",
            "- This benchmark evaluates ASR only; it does not evaluate language attribution.",
        ]
    )
    return "\n".join(lines) + "\n"


def ensure_dataset_preserved(dataset_dir: str | Path, before: dict[str, tuple[int, float]]) -> bool:
    for relative, (size, mtime) in before.items():
        path = Path(dataset_dir) / relative
        stat = path.stat()
        if stat.st_size != size or stat.st_mtime != mtime:
            return False
    return True


def dataset_safety_snapshot(dataset_dir: str | Path) -> dict[str, tuple[int, float]]:
    dataset_path = Path(dataset_dir)
    files = [
        Path("transcripts/wav.scp"),
        Path("transcripts/segments"),
        Path("transcripts/text"),
        Path("transcripts/utt2spk"),
        Path("transcripts/spk2utt"),
        Path("transcripts/spkr_list"),
    ]
    snapshot = {}
    for relative in files:
        stat = (dataset_path / relative).stat()
        snapshot[str(relative)] = (stat.st_size, stat.st_mtime)
    return snapshot

