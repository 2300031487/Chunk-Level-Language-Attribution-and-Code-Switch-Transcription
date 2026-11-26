"""Run the selected XLSR Hindi ASR baseline experiment."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import torch

from src.asr_evaluator import (
    evaluate_transcript,
    load_mucs_reference,
    normalize_for_asr_eval,
    qualitative_analysis,
    write_json,
)
from src.audio_loader import WHISPER_SAMPLE_RATE, load_audio


MODEL_ID = "theainerd/Wav2Vec2-large-xlsr-hindi"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run XLSR Hindi ASR experiment on a MUCS sample.")
    parser.add_argument("--audio", required=True)
    parser.add_argument("--transcripts-dir", required=True)
    parser.add_argument("--output-dir", default="outputs/asr_benchmark_406y_30s/xlsr_hindi")
    parser.add_argument("--start-time", type=float, default=0.0)
    parser.add_argument("--max-duration", type=float, default=30.0)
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
    loaded_audio = load_audio(audio_path, start_time=args.start_time, max_duration=args.max_duration)

    started = time.perf_counter()
    prediction = transcribe_with_xlsr(loaded_audio.samples)
    runtime_seconds = time.perf_counter() - started

    evaluation = evaluate_transcript(reference_text, prediction["text"])
    qualitative = qualitative_analysis(reference_text, prediction["text"])
    term_analysis = analyze_terms(prediction["text"])

    report = {
        "metadata": {
            "model_id": MODEL_ID,
            "architecture": "Wav2Vec2/XLSR CTC",
            "task": "automatic-speech-recognition",
            "translation_used": False,
            "audio_file": str(audio_path),
            "start_time": args.start_time,
            "max_duration": args.max_duration,
            "sample_rate": WHISPER_SAMPLE_RATE,
            "runtime_seconds": runtime_seconds,
            "device": "cuda" if torch.cuda.is_available() else "cpu",
            "word_timestamps": prediction["timestamp_note"],
        },
        "reference": {
            "segments": [segment.to_dict() for segment in reference_segments],
            "text": reference_text,
            "normalized_text": normalize_for_asr_eval(reference_text),
        },
        "prediction": {
            "text": prediction["text"],
            "normalized_text": normalize_for_asr_eval(prediction["text"]),
            "word_timestamps": prediction["word_timestamps"],
            "raw": prediction["raw"],
        },
        "evaluation": evaluation,
        "qualitative_analysis": qualitative,
        "technical_term_analysis": term_analysis,
    }

    write_json(output_dir / "evaluation.json", report)
    (output_dir / "prediction.txt").write_text(prediction["text"] + "\n", encoding="utf-8")
    write_json(output_dir / "word_timestamps.json", {"word_timestamps": prediction["word_timestamps"]})
    print(f"Wrote XLSR Hindi evaluation: {output_dir / 'evaluation.json'}")
    print("Prediction written to prediction.txt")


def transcribe_with_xlsr(samples) -> dict[str, Any]:
    from transformers import pipeline

    recognizer = pipeline(
        "automatic-speech-recognition",
        model=MODEL_ID,
        device=-1,
    )
    output = recognizer(
        {"raw": samples, "sampling_rate": WHISPER_SAMPLE_RATE},
        return_timestamps="word",
    )
    chunks = output.get("chunks") or []
    word_timestamps = [
        {
            "word": chunk.get("text", "").strip(),
            "start": _timestamp_value(chunk.get("timestamp"), 0),
            "end": _timestamp_value(chunk.get("timestamp"), 1),
            "timestamp_source": "ctc_pipeline_approximate",
        }
        for chunk in chunks
        if chunk.get("text", "").strip()
    ]
    return {
        "text": output.get("text", "").strip(),
        "word_timestamps": word_timestamps,
        "timestamp_note": "Approximate CTC-derived word timestamps from the Hugging Face ASR pipeline.",
        "raw": output,
    }


def analyze_terms(prediction_text: str) -> list[dict[str, str]]:
    normalized_prediction = normalize_for_asr_eval(prediction_text)
    term_expectations = [
        ("लिबर ऑफिस", ["लिबर ऑफिस"], ["libber office", "libre office"]),
        ("impress", ["impress"], ["इंप्रेस", "इंप्रस"]),
        ("slide", ["slide"], ["स्लाइड"]),
        ("master", ["master"], ["मास्टर"]),
        ("slide design", ["slide design"], ["स्लाइड design", "स्लाइड डिजाइन"]),
        ("spoken tutorial", ["spoken tutorial"], ["स्पोकन tutorial", "स्पोकन ट्यूटोरियल"]),
        ("backgrounds", ["backgrounds"], ["बैकग्राउंड", "background"]),
        ("operating system", ["operating system"], ["ऑपरेटिंग सिस्टम"]),
    ]
    analysis = []
    for reference_term, exact_forms, alternate_script_forms in term_expectations:
        exact = any(normalize_for_asr_eval(form) in normalized_prediction for form in exact_forms)
        alternate = any(normalize_for_asr_eval(form) in normalized_prediction for form in alternate_script_forms)
        if exact:
            status = "preserved correctly"
        elif alternate:
            status = "transliterated or substituted into another script/form"
        else:
            status = "omitted"
        analysis.append({"reference_term": reference_term, "status": status})
    return analysis


def _timestamp_value(timestamp: Any, index: int):
    if not timestamp or len(timestamp) <= index:
        return None
    return timestamp[index]


if __name__ == "__main__":
    main()
