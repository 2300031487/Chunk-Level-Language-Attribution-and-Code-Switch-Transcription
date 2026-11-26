"""Run Stage 3.2A controlled lexical-normalization analysis."""

from __future__ import annotations

import argparse
import json

from src.lexical_normalization import run_analysis


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run Stage 3.2A lexical-normalization analysis.")
    parser.add_argument(
        "--input",
        default="outputs/stage3_1/segment_analysis.json",
        help="Stage 3.1 segment_analysis.json path.",
    )
    parser.add_argument(
        "--output-dir",
        default="outputs/stage3_2a",
        help="Directory for Stage 3.2A analysis outputs.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    aggregate = run_analysis(args.input, args.output_dir)
    print(json.dumps(aggregate, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
