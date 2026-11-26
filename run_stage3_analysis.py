"""Run Stage 3.1 Qwen transcript script/error analysis."""

from __future__ import annotations

import argparse

from src.stage3_analysis import run_analysis


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run Stage 3.1 script analysis over Qwen validation outputs.")
    parser.add_argument("--input-file", default="outputs/qwen_validation/segment_results.json")
    parser.add_argument("--output-dir", default="outputs/stage3_1")
    parser.add_argument("--model-name", default="moorlee/qwen3-asr-0.6b-hinglish-openslr104-v2")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    aggregate = run_analysis(args.input_file, args.output_dir, args.model_name)
    print(f"Analyzed {aggregate['segments_analyzed']} segments")
    print(f"Wrote Stage 3.1 outputs to {args.output_dir}")


if __name__ == "__main__":
    main()

