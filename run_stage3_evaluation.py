"""Run Stage 3 language-attribution evaluation against gold labels."""

from __future__ import annotations

import argparse
import json

from src.stage3_evaluation import run_evaluation


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate Stage 3.1 and Stage 3.2 against human gold labels.")
    parser.add_argument("--gold-file", default="outputs/annotation_gold/preannotation_filled.json")
    parser.add_argument("--output-dir", default="outputs/stage3_evaluation")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    result = run_evaluation(args.gold_file, args.output_dir)
    print(
        json.dumps(
            {
                "gold_validation": result["gold_validation"],
                "stage3_1_strict": {
                    "accuracy": result["stage3_1"]["strict"]["accuracy"],
                    "macro_f1": result["stage3_1"]["strict"]["macro_f1"],
                    "weighted_f1": result["stage3_1"]["strict"]["weighted_f1"],
                },
                "stage3_2_strict": {
                    "accuracy": result["stage3_2"]["strict"]["accuracy"],
                    "macro_f1": result["stage3_2"]["strict"]["macro_f1"],
                    "weighted_f1": result["stage3_2"]["strict"]["weighted_f1"],
                },
                "comparison_strict": result["comparison"]["strict"],
                "error_counts": result["error_analysis"]["counts"],
            },
            indent=2,
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
