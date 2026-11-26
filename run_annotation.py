"""Create and manage the word-level language annotation subset."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from src.annotation_workflow import (
    annotation_status,
    gold_annotation_status,
    load_json,
    refresh_statuses,
    run_create,
    run_create_gold,
    update_token_annotation,
    validate_annotations,
    validate_gold_annotations,
    write_json,
)


DEFAULT_QWEN = "outputs/qwen_validation/segment_results.json"
DEFAULT_STAGE3_2 = "outputs/stage3_2/segment_attributions.json"
DEFAULT_CROSS_SCRIPT = "outputs/stage3_2a/cross_script_pairs.json"
DEFAULT_OUTPUT_DIR = "outputs/annotation"
DEFAULT_ANNOTATIONS = "outputs/annotation/annotations.json"
DEFAULT_GOLD_OUTPUT_DIR = "outputs/annotation_gold"
DEFAULT_GOLD_ANNOTATIONS = "outputs/annotation_gold/gold_annotations.json"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Annotation workflow for word-level language labels.")
    subparsers = parser.add_subparsers(dest="command", required=False)

    create = subparsers.add_parser("create", help="Create the initial annotation subset.")
    create.add_argument("--qwen-file", default=DEFAULT_QWEN)
    create.add_argument("--stage3-2-file", default=DEFAULT_STAGE3_2)
    create.add_argument("--cross-script-file", default=DEFAULT_CROSS_SCRIPT)
    create.add_argument("--output-dir", default=DEFAULT_OUTPUT_DIR)
    create.add_argument("--seed", type=int, default=42)
    create.add_argument("--segments", type=int, default=30)

    validate = subparsers.add_parser("validate", help="Validate annotations.json.")
    validate.add_argument("--annotations", default=DEFAULT_ANNOTATIONS)
    validate.add_argument("--require-complete", action="store_true")

    status = subparsers.add_parser("status", help="Show annotation progress.")
    status.add_argument("--annotations", default=DEFAULT_ANNOTATIONS)

    gold_create = subparsers.add_parser("gold-create", help="Create the token-level gold evaluation subset.")
    gold_create.add_argument("--source-annotations", default=DEFAULT_ANNOTATIONS)
    gold_create.add_argument("--cross-script-file", default=DEFAULT_CROSS_SCRIPT)
    gold_create.add_argument("--output-dir", default=DEFAULT_GOLD_OUTPUT_DIR)
    gold_create.add_argument("--seed", type=int, default=42)
    gold_create.add_argument("--tokens", type=int, default=200)

    gold_validate = subparsers.add_parser("gold-validate", help="Validate the token-level gold subset.")
    gold_validate.add_argument("--annotations", default=DEFAULT_GOLD_ANNOTATIONS)
    gold_validate.add_argument("--require-complete", action="store_true")

    gold_status = subparsers.add_parser("gold-status", help="Show token-level gold subset progress.")
    gold_status.add_argument("--annotations", default=DEFAULT_GOLD_ANNOTATIONS)

    set_label = subparsers.add_parser("set-label", help="Set one token annotation and save progress.")
    set_label.add_argument("token_id")
    set_label.add_argument("label", choices=["hi", "en", "other", "uncertain"])
    set_label.add_argument("confidence", choices=["high", "medium", "low"])
    set_label.add_argument("--annotations", default=DEFAULT_ANNOTATIONS)
    set_label.add_argument("--annotator", default="annotator_1")
    set_label.add_argument("--notes", default="")

    return parser.parse_args()


def main() -> None:
    args = parse_args()
    command = args.command or "create"

    if command == "create":
        result = run_create(
            args.qwen_file,
            args.stage3_2_file,
            args.cross_script_file,
            args.output_dir,
            seed=args.seed,
            requested_segments=args.segments,
        )
        print(json.dumps(result["statistics"], indent=2, ensure_ascii=False))
        return

    if command == "validate":
        annotations = load_json(args.annotations)
        refreshed = refresh_statuses(annotations)
        if refreshed != annotations:
            write_json(args.annotations, refreshed)
        print(json.dumps(validate_annotations(refreshed, require_complete=args.require_complete), indent=2, ensure_ascii=False))
        return

    if command == "status":
        annotations = load_json(args.annotations)
        print(json.dumps(annotation_status(annotations), indent=2, ensure_ascii=False))
        return

    if command == "gold-create":
        result = run_create_gold(
            args.source_annotations,
            args.cross_script_file,
            args.output_dir,
            seed=args.seed,
            requested_tokens=args.tokens,
        )
        print(json.dumps(result["statistics"], indent=2, ensure_ascii=False))
        return

    if command == "gold-validate":
        annotations = load_json(args.annotations)
        print(json.dumps(validate_gold_annotations(annotations, require_complete=args.require_complete), indent=2, ensure_ascii=False))
        return

    if command == "gold-status":
        annotations = load_json(args.annotations)
        print(json.dumps(gold_annotation_status(annotations), indent=2, ensure_ascii=False))
        return

    if command == "set-label":
        annotations_path = Path(args.annotations)
        annotations = load_json(annotations_path)
        updated = update_token_annotation(
            annotations,
            args.token_id,
            args.label,
            args.confidence,
            annotator=args.annotator,
            notes=args.notes,
        )
        write_json(annotations_path, updated)
        print(json.dumps(annotation_status(updated), indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
