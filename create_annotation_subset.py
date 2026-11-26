"""Create and export the reproducible 100-utterance annotation subset.

Adheres to Objective 1 reproducibility guidelines:
- Uses a fixed random seed (default 42).
- Preserves speaker and recording IDs.
- Preserves original dataset files intact.
- Every utterance is traceable to its original recording and timestamps.
- Exports to annotations/annotation_manifest.csv and annotations/annotation_manifest.json.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

from src.qwen_validation import (
    assign_categories,
    load_mucs_segments,
    select_representative_segments,
)


def export_subset(
    dataset_dir: str | Path = "dataset/Hindi-English_test/test",
    output_dir: str | Path = "annotations",
    num_utterances: int = 100,
    seed: int = 42,
) -> Path:
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    wav_map, all_segments = load_mucs_segments(dataset_dir)
    selected = select_representative_segments(all_segments, num_utterances, seed)

    csv_path = out_path / "annotation_manifest.csv"
    json_path = out_path / "annotation_manifest.json"

    # Write CSV
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow([
            "utterance_id",
            "recording_id",
            "speaker_id",
            "start_time",
            "end_time",
            "duration",
            "reference_text",
            "status",
            "annotator",
            "notes",
        ])
        for seg in selected:
            writer.writerow([
                seg.utt_id,
                seg.recording_id,
                seg.speaker_id,
                f"{seg.start:.2f}",
                f"{seg.end:.2f}",
                f"{seg.end - seg.start:.2f}",
                seg.reference,
                "pending",
                "",
                "",
            ])

    # Write JSON metadata
    manifest_data = {
        "metadata": {
            "dataset": str(dataset_dir),
            "num_utterances": len(selected),
            "seed": seed,
            "version": "1.0",
            "status_distribution": {"pending": len(selected), "annotated": 0, "needs_review": 0, "unusable": 0},
        },
        "utterances": [
            {
                "utterance_id": seg.utt_id,
                "recording_id": seg.recording_id,
                "speaker_id": seg.speaker_id,
                "start_time": seg.start,
                "end_time": seg.end,
                "duration": round(seg.end - seg.start, 2),
                "reference_text": seg.reference,
                "categories": assign_categories(seg),
                "status": "pending",
                "annotator": None,
                "notes": "",
            }
            for seg in selected
        ],
    }
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(manifest_data, f, indent=2, ensure_ascii=False)

    print(f"Exported {len(selected)} utterances to {csv_path} and {json_path}")
    return csv_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate reproducible annotation subset.")
    parser.add_argument("--dataset", default="dataset/Hindi-English_test/test", help="Path to MUCS test folder")
    parser.add_argument("--output-dir", default="annotations", help="Destination folder")
    parser.add_argument("--num-utterances", type=int, default=100, help="Number of utterances")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    args = parser.parse_args()

    export_subset(
        dataset_dir=args.dataset,
        output_dir=args.output_dir,
        num_utterances=args.num_utterances,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
