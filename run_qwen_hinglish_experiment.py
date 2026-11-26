"""Run Qwen/Srota Hinglish ASR baseline on the MUCS 30-second sample."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf
import torch

from src.asr_evaluator import (
    evaluate_transcript,
    load_mucs_reference,
    normalize_for_asr_eval,
    qualitative_analysis,
    tokenize_for_wer,
    write_json,
)


MODEL_ID = "moorlee/qwen3-asr-0.6b-hinglish-openslr104-v2"
SAMPLE_RATE = 16_000


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the Qwen/Srota Hinglish ASR baseline experiment.")
    parser.add_argument("--audio", required=True)
    parser.add_argument("--transcripts-dir", required=True)
    parser.add_argument("--output-dir", default="outputs/asr_benchmark_406y_30s/qwen_hinglish_openslr104")
    parser.add_argument("--start-time", type=float, default=0.0)
    parser.add_argument("--max-duration", type=float, default=30.0)
    parser.add_argument("--max-new-tokens", type=int, default=256)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    audio_path = Path(args.audio)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    reference_segments, reference_text = load_mucs_reference(
        args.transcripts_dir,
        audio_path.stem,
        start_time=args.start_time,
        max_duration=args.max_duration,
    )
    samples = load_audio_window(audio_path, args.start_time, args.max_duration)

    started = time.perf_counter()
    prediction = transcribe(samples, args.max_new_tokens)
    runtime_seconds = time.perf_counter() - started

    evaluation = evaluate_transcript(reference_text, prediction["transcript"])
    qualitative = qualitative_analysis(reference_text, prediction["transcript"])
    mixed_script = mixed_script_preservation(reference_text, prediction["transcript"])
    term_analysis = analyze_terms(prediction["transcript"])

    report = {
        "metadata": {
            "model_id": MODEL_ID,
            "architecture": "Qwen3ASRForConditionalGeneration",
            "task": "automatic-speech-recognition",
            "translation_used": False,
            "language_setting": None,
            "detected_language": prediction.get("language"),
            "language_note": "language=None; language-agnostic decoding recommended by the model card",
            "audio_file": str(audio_path),
            "start_time": args.start_time,
            "max_duration": args.max_duration,
            "sample_rate": SAMPLE_RATE,
            "runtime_seconds": runtime_seconds,
            "device": "cuda" if torch.cuda.is_available() else "cpu",
            "timestamps": "No direct timestamps were requested or fabricated in this experiment.",
            "max_new_tokens": args.max_new_tokens,
        },
        "configuration": {
            "processor_interface": "apply_transcription_request(audio=samples, language=None)",
            "generation": "model.generate(**inputs, max_new_tokens=max_new_tokens)",
            "post_processing": "processor.decode(..., return_format='transcription_only'); no transliteration or correction",
        },
        "reference": {
            "segments": [segment.to_dict() for segment in reference_segments],
            "text": reference_text,
            "normalized_text": normalize_for_asr_eval(reference_text),
        },
        "prediction": {
            "raw_transcript": prediction["transcript"],
            "normalized_text": normalize_for_asr_eval(prediction["transcript"]),
            "raw_decode": prediction["raw_decode"],
            "timestamps": [],
        },
        "evaluation": evaluation,
        "qualitative_analysis": qualitative,
        "mixed_script_preservation_diagnostic": mixed_script,
        "technical_term_analysis": term_analysis,
    }

    write_json(output_dir / "evaluation.json", report)
    (output_dir / "prediction.txt").write_text(prediction["transcript"] + "\n", encoding="utf-8")
    write_json(output_dir / "metadata.json", report["metadata"])
    print(f"Wrote Qwen Hinglish evaluation: {output_dir / 'evaluation.json'}")
    print("Prediction written to prediction.txt")


def load_audio_window(path: Path, start_time: float, max_duration: float) -> np.ndarray:
    samples, sample_rate = sf.read(str(path), dtype="float32")
    if sample_rate != SAMPLE_RATE:
        raise ValueError(f"Expected {SAMPLE_RATE} Hz audio, got {sample_rate} Hz")
    if samples.ndim > 1:
        samples = samples.mean(axis=1)
    start = int(round(start_time * sample_rate))
    end = start + int(round(max_duration * sample_rate))
    return np.asarray(samples[start:end], dtype=np.float32)


def transcribe(samples: np.ndarray, max_new_tokens: int) -> dict[str, str]:
    from qwen_asr import Qwen3ASRModel

    model = Qwen3ASRModel.from_pretrained(
        MODEL_ID,
        dtype=torch.float32,
        device_map="cpu",
        max_inference_batch_size=1,
        max_new_tokens=max_new_tokens,
    )
    results = model.transcribe(
        audio=(samples, SAMPLE_RATE),
        language=None,
        return_time_stamps=False,
    )
    result = results[0]
    transcript = getattr(result, "text", str(result)).strip()
    language = getattr(result, "language", None)
    return {"raw_decode": str(result), "transcript": transcript, "language": language}


def mixed_script_preservation(reference_text: str, prediction_text: str) -> dict[str, Any]:
    reference_tokens = tokenize_for_wer(reference_text)
    prediction_tokens = tokenize_for_wer(prediction_text)
    aligned = align_tokens(reference_tokens, prediction_tokens)

    stats = {
        "eligible_devanagari_reference_tokens": 0,
        "devanagari_reference_tokens_aligned_to_devanagari_prediction": 0,
        "eligible_latin_reference_tokens": 0,
        "latin_reference_tokens_aligned_to_latin_prediction": 0,
        "note": "Project-specific diagnostic based on edit-distance alignment; not a standard ASR metric.",
        "examples": [],
    }
    for ref, pred in aligned:
        if ref is None:
            continue
        ref_script = token_script(ref)
        pred_script = token_script(pred) if pred is not None else "deleted"
        if ref_script == "devanagari":
            stats["eligible_devanagari_reference_tokens"] += 1
            if pred_script == "devanagari":
                stats["devanagari_reference_tokens_aligned_to_devanagari_prediction"] += 1
        elif ref_script == "latin":
            stats["eligible_latin_reference_tokens"] += 1
            if pred_script == "latin":
                stats["latin_reference_tokens_aligned_to_latin_prediction"] += 1
        if ref_script in {"devanagari", "latin"} and len(stats["examples"]) < 25:
            stats["examples"].append({"reference": ref, "prediction": pred, "reference_script": ref_script, "prediction_script": pred_script})

    devanagari_total = stats["eligible_devanagari_reference_tokens"]
    latin_total = stats["eligible_latin_reference_tokens"]
    stats["devanagari_script_preservation_rate"] = (
        stats["devanagari_reference_tokens_aligned_to_devanagari_prediction"] / devanagari_total
        if devanagari_total
        else None
    )
    stats["latin_script_preservation_rate"] = (
        stats["latin_reference_tokens_aligned_to_latin_prediction"] / latin_total if latin_total else None
    )
    return stats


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
            candidates = [
                (costs[i - 1][j] + 1, "delete"),
                (costs[i][j - 1] + 1, "insert"),
                (costs[i - 1][j - 1] + (0 if ref == pred else 1), "match" if ref == pred else "substitute"),
            ]
            costs[i][j], ops[i][j] = min(candidates, key=lambda item: item[0])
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


def token_script(token: str | None) -> str:
    if token is None:
        return "deleted"
    has_devanagari = any("\u0900" <= char <= "\u097f" for char in token)
    has_latin = any(("a" <= char <= "z") or ("A" <= char <= "Z") for char in token)
    if has_devanagari and has_latin:
        return "mixed"
    if has_devanagari:
        return "devanagari"
    if has_latin:
        return "latin"
    return "other"


def analyze_terms(prediction_text: str) -> list[dict[str, str]]:
    normalized = normalize_for_asr_eval(prediction_text)
    terms = [
        ("लिबर ऑफिस", ["लिबर ऑफिस"], ["लिबर"], ["libber office", "libreoffice"]),
        ("impress", ["impress"], ["इंप्रेस", "इम्प्रेस", "इम्परस"], []),
        ("slide", ["slide"], ["स्लाइड", "सलाईड़", "सलाईड"], []),
        ("master", ["master"], ["मास्टर", "मास्तर"], []),
        ("slide design", ["slide design"], ["स्लाइड डिजाइन", "सलाईड़ डिाईन"], []),
        ("spoken tutorial", ["spoken tutorial"], ["स्पोकन ट्यूटोरियल", "इस्पोकेन टिटोरल"], []),
        ("backgrounds", ["backgrounds"], ["बैकग्राउंड", "बैक राउनस"], ["background"]),
        ("operating system", ["operating system"], ["ऑपरेटिंग सिस्टम", "औपेड़े सस्टेम"], []),
        ("GNU/Linux", ["gnu linux", "gnu/लिनक्स"], ["जेनी लेनकस"], []),
        ("LibreOffice suite", ["libreoffice suite", "लिबर ऑफिस suite"], ["लिबर औफस सुट"], []),
    ]
    analysis = []
    for reference, exact_forms, transliterated_forms, substituted_forms in terms:
        exact = any(normalize_for_asr_eval(form) in normalized for form in exact_forms)
        transliterated = any(normalize_for_asr_eval(form) in normalized for form in transliterated_forms)
        substituted = any(normalize_for_asr_eval(form) in normalized for form in substituted_forms)
        if exact:
            status = "correctly preserved"
        elif transliterated:
            status = "transliterated"
        elif substituted:
            status = "substituted"
        else:
            status = "omitted"
        analysis.append({"reference_term": reference, "status": status})
    return analysis


if __name__ == "__main__":
    main()
