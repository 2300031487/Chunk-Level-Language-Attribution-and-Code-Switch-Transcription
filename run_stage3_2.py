"""Run Stage 3.2 multi-signal language-attribution baseline."""

from __future__ import annotations

import argparse
import json

from src.language_attribution import run_analysis


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run Stage 3.2 language-attribution baseline.")
    parser.add_argument(
        "--input",
        default="outputs/qwen_validation/segment_results.json",
        help="Qwen validation segment_results.json path.",
    )
    parser.add_argument(
        "--output-dir",
        default="outputs/stage3_2",
        help="Directory for Stage 3.2 outputs.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    aggregate = run_analysis(args.input, args.output_dir)
    print(json.dumps(aggregate, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
