"""Run controlled Whisper ASR benchmarks against MUCS references."""

from __future__ import annotations

import argparse
import json
import shutil
import time
from pathlib import Path
from typing import Any, Optional

from src.asr_evaluator import (
    evaluate_transcript,
    load_mucs_reference,
    qualitative_analysis,
    write_json,
)
from src.audio_loader import load_audio
from src.output_writer import write_outputs
from src.transcriber import TranscriptionConfig, WhisperTranscriber


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run ASR benchmark experiments against MUCS references.")
    parser.add_argument("--audio", required=True, help="Path to the MUCS audio file.")
    parser.add_argument("--transcripts-dir", required=True, help="Path to MUCS transcript metadata directory.")
    parser.add_argument("--output-dir", default="outputs/asr_benchmark", help="Benchmark output directory.")
    parser.add_argument("--max-duration", type=float, default=30.0, help="Maximum audio duration in seconds.")
    parser.add_argument("--start-time", type=float, default=0.0, help="Start time in seconds.")
    parser.add_argument(
        "--reuse-base-auto",
        default="outputs/experiment_a_auto/406yMKxIdSDHRf8H_base.json",
        help="Existing JSON for base automatic-language experiment.",
    )
    parser.add_argument(
        "--reuse-base-hi",
        default="outputs/experiment_b_hi/406yMKxIdSDHRf8H_base.json",
        help="Existing JSON for base language=hi experiment.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    audio_path = Path(args.audio)
    output_dir = Path(args.output_dir)
    recording_id = audio_path.stem

    reference_segments, reference_text = load_mucs_reference(
        args.transcripts_dir,
        recording_id,
        start_time=args.start_time,
        max_duration=args.max_duration,
    )
    reference_payload = {
        "recording_id": recording_id,
        "start_time": args.start_time,
        "max_duration": args.max_duration,
        "segments": [segment.to_dict() for segment in reference_segments],
        "text": reference_text,
    }
    write_json(output_dir / "reference.json", reference_payload)

    experiments = [
        {
            "id": "A_base_auto",
            "model": "base",
            "language": None,
            "task": "transcribe",
            "reuse_path": Path(args.reuse_base_auto),
        },
        {
            "id": "B_base_hi",
            "model": "base",
            "language": "hi",
            "task": "transcribe",
            "reuse_path": Path(args.reuse_base_hi),
        },
        {
            "id": "C_small_auto",
            "model": "small",
            "language": None,
            "task": "transcribe",
            "reuse_path": None,
        },
        {
            "id": "D_small_hi",
            "model": "small",
            "language": "hi",
            "task": "transcribe",
            "reuse_path": None,
        },
    ]

    summary: list[dict[str, Any]] = []
    loaded_audio = None
    for experiment in experiments:
        experiment_dir = output_dir / experiment["id"]
        experiment_dir.mkdir(parents=True, exist_ok=True)

        if experiment["reuse_path"] and experiment["reuse_path"].exists():
            result = _load_json(experiment["reuse_path"])
            runtime_seconds = None
            source = "reused_existing_output"
            json_path = experiment_dir / f"{recording_id}_{experiment['model']}.json"
            txt_path = experiment_dir / f"{recording_id}_{experiment['model']}.txt"
            shutil.copy2(experiment["reuse_path"], json_path)
            write_outputs(result, experiment_dir, f"{recording_id}_{experiment['model']}")
        else:
            if loaded_audio is None:
                loaded_audio = load_audio(
                    audio_path,
                    start_time=args.start_time,
                    max_duration=args.max_duration,
                )
            config = TranscriptionConfig(
                model_name=experiment["model"],
                language=experiment["language"],
                task=experiment["task"],
                word_timestamps=True,
            )
            transcriber = WhisperTranscriber(config)
            started = time.perf_counter()
            result = transcriber.transcribe(loaded_audio.samples, loaded_audio.metadata)
            runtime_seconds = time.perf_counter() - started
            source = "new_run"
            json_path, txt_path = write_outputs(result, experiment_dir, f"{recording_id}_{experiment['model']}")

        evaluation = evaluate_transcript(reference_text, result.get("text", ""))
        qualitative = qualitative_analysis(reference_text, result.get("text", ""))
        metadata = {
            "experiment_id": experiment["id"],
            "model": experiment["model"],
            "language_setting": experiment["language"] or "auto",
            "task": experiment["task"],
            "detected_language": result.get("metadata", {}).get("detected_language"),
            "runtime_seconds": runtime_seconds,
            "source": source,
            "json_output_path": str(json_path),
            "txt_output_path": str(txt_path),
        }
        experiment_report = {
            "metadata": metadata,
            "reference": reference_payload,
            "prediction": {
                "text": result.get("text", ""),
                "segments": result.get("segments", []),
            },
            "evaluation": evaluation,
            "qualitative_analysis": qualitative,
        }
        write_json(experiment_dir / "evaluation.json", experiment_report)
        summary.append({**metadata, **evaluation, "qualitative_analysis": qualitative})

    write_json(
        output_dir / "summary.json",
        {
            "audio": str(audio_path),
            "reference_path": str(output_dir / "reference.json"),
            "normalization": (
                "NFC Unicode normalization, casefolding, punctuation removal, and whitespace "
                "collapse. Devanagari is preserved and is not transliterated to Latin."
            ),
            "experiments": summary,
        },
    )
    print(f"Wrote benchmark summary: {output_dir / 'summary.json'}")


def _load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()

