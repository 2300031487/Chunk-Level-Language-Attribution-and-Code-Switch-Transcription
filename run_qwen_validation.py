"""Validate Qwen Hinglish ASR on a deterministic MUCS segment subset."""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import torch
if not hasattr(torch.utils._pytree, "register_pytree_node") and hasattr(torch.utils._pytree, "_register_pytree_node"):
    def _patched_register_pytree_node(typ, flatten_func, unflatten_func, **kwargs):
        return torch.utils._pytree._register_pytree_node(typ, flatten_func, unflatten_func)
    torch.utils._pytree.register_pytree_node = _patched_register_pytree_node

from src.qwen_validation import (
    DEFAULT_MODEL,
    aggregate_results,
    assign_categories,
    create_summary_text,
    dataset_safety_snapshot,
    ensure_dataset_preserved,
    evaluate_segment,
    load_audio_segment,
    load_mucs_segments,
    select_representative_segments,
    write_json,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run Qwen Hinglish validation on MUCS segments.")
    parser.add_argument("--dataset", default="dataset/Hindi-English_test/test")
    parser.add_argument("--num-segments", type=int, default=100)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--output-dir", default="outputs/qwen_validation")
    parser.add_argument("--max-new-tokens", type=int, default=256)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    safety_before = dataset_safety_snapshot(args.dataset)

    wav_map, all_segments = load_mucs_segments(args.dataset)
    selected_segments = select_representative_segments(all_segments, args.num_segments, args.seed)
    manifest = {
        "seed": args.seed,
        "requested_num_segments": args.num_segments,
        "model": args.model,
        "selected_segments": [
            segment.to_manifest_dict(assign_categories(segment))
            for segment in selected_segments
        ],
    }
    write_json(output_dir / "selection_manifest.json", manifest)

    print(f"Selected {len(selected_segments)} segments. Loading model once...")
    model = load_qwen_model(args.model, args.max_new_tokens)
    segment_results = []
    predictions = []

    for index, segment in enumerate(selected_segments, start=1):
        categories = assign_categories(segment)
        print(f"[{index}/{len(selected_segments)}] {segment.utt_id} ({segment.duration:.2f}s, {','.join(categories)})")
        started = time.perf_counter()
        try:
            audio, sample_rate = load_audio_segment(args.dataset, wav_map, segment)
            transcript = transcribe(model, audio, sample_rate)
            result = evaluate_segment(segment, transcript, categories)
            result["runtime_seconds"] = time.perf_counter() - started
            predictions.append({"utt_id": segment.utt_id, "prediction": transcript, "reference": segment.reference})
        except Exception as exc:
            result = {
                "utt_id": segment.utt_id,
                "recording_id": segment.recording_id,
                "speaker_id": segment.speaker_id,
                "start": segment.start,
                "end": segment.end,
                "duration": segment.duration,
                "category": categories[0],
                "categories": categories,
                "reference": segment.reference,
                "prediction": "",
                "status": "failed",
                "error": repr(exc),
                "runtime_seconds": time.perf_counter() - started,
            }
        segment_results.append(result)
        if index % 10 == 0:
            write_json(output_dir / "segment_results.json", segment_results)
            write_json(output_dir / "predictions.json", predictions)

    aggregate = aggregate_results(segment_results, args.num_segments)
    aggregate["dataset_preserved"] = ensure_dataset_preserved(args.dataset, safety_before)
    write_json(output_dir / "segment_results.json", segment_results)
    write_json(output_dir / "predictions.json", predictions)
    write_json(output_dir / "aggregate_metrics.json", aggregate)
    (output_dir / "summary.txt").write_text(
        create_summary_text(args.model, "MUCS Hindi-English test", args.seed, args.num_segments, aggregate),
        encoding="utf-8",
    )
    print(f"Wrote validation outputs to {output_dir}")


def load_qwen_model(model_id: str, max_new_tokens: int):
    from qwen_asr import Qwen3ASRModel

    return Qwen3ASRModel.from_pretrained(
        model_id,
        dtype="float32",
        device_map="cpu",
        max_inference_batch_size=1,
        max_new_tokens=max_new_tokens,
    )


def transcribe(model, audio, sample_rate: int) -> str:
    results = model.transcribe(
        audio=(audio, sample_rate),
        language=None,
        return_time_stamps=False,
    )
    result = results[0]
    return getattr(result, "text", str(result)).strip()


if __name__ == "__main__":
    main()

