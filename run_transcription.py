"""Command-line entry point for the Whisper baseline pipeline."""

from __future__ import annotations

import argparse
from pathlib import Path

from src.audio_loader import load_audio
from src.language_attributor import annotate_transcription, validate_attribution
from src.output_writer import write_outputs
from src.transcriber import TranscriptionConfig, WhisperTranscriber


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the Whisper baseline transcription pipeline.")
    parser.add_argument("--audio", required=True, help="Path to an input audio file.")
    parser.add_argument("--model", default="base", help="Whisper model name, e.g. tiny, base, small.")
    parser.add_argument("--output-dir", default="outputs", help="Directory for JSON and TXT outputs.")
    parser.add_argument(
        "--stage",
        choices=["whisper", "3", "3.1"],
        default="whisper",
        help="Pipeline stage to run. Use 3 or 3.1 for script-based language attribution.",
    )
    parser.add_argument("--start-time", type=float, default=0.0, help="Optional start time in seconds.")
    parser.add_argument("--max-duration", type=float, default=None, help="Optional maximum duration in seconds.")
    parser.add_argument("--language", default=None, help="Optional Whisper language hint, e.g. en or hi.")
    parser.add_argument(
        "--no-word-timestamps",
        action="store_true",
        help="Disable word-level timestamp requests.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    audio_path = Path(args.audio)

    loaded_audio = load_audio(
        audio_path,
        start_time=args.start_time,
        max_duration=args.max_duration,
    )
    config = TranscriptionConfig(
        model_name=args.model,
        language=args.language,
        word_timestamps=not args.no_word_timestamps,
    )
    transcriber = WhisperTranscriber(config)
    result = transcriber.transcribe(loaded_audio.samples, loaded_audio.metadata)

    if args.stage in {"3", "3.1"}:
        annotated_result = annotate_transcription(result)
        validation_errors = validate_attribution(result, annotated_result)
        if validation_errors:
            raise ValueError("Stage 3.1 validation failed: " + "; ".join(validation_errors))
        result = annotated_result
        if args.output_dir == "outputs":
            args.output_dir = str(Path("outputs") / "stage3")

    output_stem = f"{audio_path.stem}_{args.model}"
    json_path, txt_path = write_outputs(result, args.output_dir, output_stem)
    print(f"Wrote JSON: {json_path}")
    print(f"Wrote text: {txt_path}")
    if args.stage in {"3", "3.1"}:
        stats = result["language_attribution"]["stats"]
        print(
            "Stage 3.1 language attribution: "
            f"total={stats['total_words']}, hi={stats['hi_words']}, "
            f"en={stats['en_words']}, other={stats['other_words']}"
        )


if __name__ == "__main__":
    main()
