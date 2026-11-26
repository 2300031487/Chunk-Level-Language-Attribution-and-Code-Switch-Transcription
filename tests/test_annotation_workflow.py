from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from src.annotation_workflow import (
    annotation_status,
    compare_gold_annotation_documents,
    create_annotation_document,
    create_gold_annotation_document,
    gold_annotation_status,
    gold_subset_statistics,
    refresh_statuses,
    run_create,
    run_create_gold,
    select_segments,
    select_gold_tokens,
    update_token_annotation,
    validate_annotations,
    validate_gold_annotations,
    whitespace_tokens,
)
from src.stage3_analysis import classify_script


def sample_qwen_segments() -> list[dict]:
    return [
        {
            "utt_id": "utt1",
            "speaker_id": "spk1",
            "recording_id": "rec1",
            "start": 0.0,
            "end": 4.0,
            "categories": ["hindi_dominant", "mixed", "technical"],
            "reference": "इस स्लाइड में",
            "prediction": "इस slide में",
            "status": "success",
        },
        {
            "utt_id": "utt2",
            "speaker_id": "spk2",
            "recording_id": "rec2",
            "start": 4.0,
            "end": 8.0,
            "categories": ["latin_heavy", "frequent_switch", "technical"],
            "reference": "slide master",
            "prediction": "स्लाइड master",
            "status": "success",
        },
        {
            "utt_id": "utt3",
            "speaker_id": "spk3",
            "recording_id": "rec3",
            "start": 8.0,
            "end": 12.0,
            "categories": ["mixed"],
            "reference": "नमस्कार",
            "prediction": "नमस्कार",
            "status": "success",
        },
    ]


def sample_stage3_2_segments() -> list[dict]:
    return [
        {
            "utt_id": "utt1",
            "tokens": [
                {"position": 0, "token": "इस", "script": "hi", "language": "hi", "attribution_confidence": 0.9},
                {"position": 1, "token": "slide", "script": "en", "language": "en", "attribution_confidence": 0.9},
                {"position": 2, "token": "में", "script": "hi", "language": "hi", "attribution_confidence": 0.9},
            ],
        },
        {
            "utt_id": "utt2",
            "tokens": [
                {"position": 0, "token": "स्लाइड", "script": "hi", "language": "en", "attribution_confidence": 0.4},
                {"position": 1, "token": "master", "script": "en", "language": "en", "attribution_confidence": 0.9},
            ],
        },
        {
            "utt_id": "utt3",
            "tokens": [
                {"position": 0, "token": "नमस्कार", "script": "hi", "language": "hi", "attribution_confidence": 0.9},
            ],
        },
    ]


def sample_cross_script_pairs() -> list[dict]:
    return [
        {
            "utt_id": "utt2",
            "reference_token": "slide",
            "prediction_token": "स्लाइड",
            "direction": "en_to_hi",
            "classification": "likely_same_lexical_item",
        }
    ]


class AnnotationWorkflowTests(unittest.TestCase):
    def test_deterministic_selection(self) -> None:
        first, _ = select_segments(sample_qwen_segments(), sample_stage3_2_segments(), sample_cross_script_pairs(), seed=42, requested_segments=2)
        second, _ = select_segments(sample_qwen_segments(), sample_stage3_2_segments(), sample_cross_script_pairs(), seed=42, requested_segments=2)

        self.assertEqual([item["utt_id"] for item in first], [item["utt_id"] for item in second])

    def test_token_extraction(self) -> None:
        self.assertEqual(whitespace_tokens("इस slide में"), ["इस", "slide", "में"])

    def test_script_detection(self) -> None:
        self.assertEqual(classify_script("स्लाइड"), "hi")
        self.assertEqual(classify_script("slide"), "en")

    def test_annotation_schema(self) -> None:
        doc = create_annotation_document(sample_qwen_segments()[:1], sample_stage3_2_segments(), seed=42)
        token = doc["segments"][0]["tokens"][0]

        self.assertIn("gold_language", token)
        self.assertIsNone(token["gold_language"])
        self.assertIn("annotations", token)
        self.assertIn("annotator_1", token["annotations"])

    def test_save_load_and_run_create(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            qwen = root / "qwen.json"
            stage = root / "stage.json"
            cross = root / "cross.json"
            out = root / "annotation"
            qwen.write_text(json.dumps(sample_qwen_segments(), ensure_ascii=False), encoding="utf-8")
            stage.write_text(json.dumps(sample_stage3_2_segments(), ensure_ascii=False), encoding="utf-8")
            cross.write_text(json.dumps(sample_cross_script_pairs(), ensure_ascii=False), encoding="utf-8")

            result = run_create(qwen, stage, cross, out, seed=42, requested_segments=2)

            self.assertTrue((out / "annotations.json").exists())
            loaded = json.loads((out / "annotations.json").read_text(encoding="utf-8"))
            self.assertEqual(len(loaded["segments"]), 2)
            self.assertTrue(result["validation"]["valid"])

    def test_validation_detects_missing_labels_only_when_required(self) -> None:
        doc = create_annotation_document(sample_qwen_segments()[:1], sample_stage3_2_segments(), seed=42)

        self.assertTrue(validate_annotations(doc)["valid"])
        self.assertFalse(validate_annotations(doc, require_complete=True)["valid"])

    def test_invalid_label_rejection(self) -> None:
        doc = create_annotation_document(sample_qwen_segments()[:1], sample_stage3_2_segments(), seed=42)
        doc["segments"][0]["tokens"][0]["gold_language"] = "bad"

        self.assertFalse(validate_annotations(doc)["valid"])

    def test_status_tracking(self) -> None:
        doc = create_annotation_document(sample_qwen_segments()[:1], sample_stage3_2_segments(), seed=42)
        token_id = doc["segments"][0]["tokens"][0]["token_id"]

        updated = update_token_annotation(doc, token_id, "hi", "high")

        self.assertEqual(updated["segments"][0]["status"], "in_progress")
        self.assertEqual(annotation_status(updated)["labeled_tokens"], 1)

    def test_resume_behavior_preserves_existing_annotation(self) -> None:
        doc = create_annotation_document(sample_qwen_segments()[:1], sample_stage3_2_segments(), seed=42)
        token_id = doc["segments"][0]["tokens"][0]["token_id"]
        update_token_annotation(doc, token_id, "hi", "high", notes="checked")
        refreshed = refresh_statuses(doc)

        self.assertEqual(refreshed["segments"][0]["tokens"][0]["gold_language"], "hi")
        self.assertEqual(refreshed["segments"][0]["tokens"][0]["notes"], "checked")

    def test_multi_annotator_schema(self) -> None:
        doc = create_annotation_document(sample_qwen_segments()[:1], sample_stage3_2_segments(), seed=42, annotator="annotator_a")

        self.assertIn("annotator_a", doc["segments"][0]["tokens"][0]["annotations"])

    def test_no_qwen_dependency(self) -> None:
        self.assertNotIn("qwen_asr", sys.modules)

    def test_dataset_preservation_paths_are_not_outputs(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            qwen = root / "qwen.json"
            stage = root / "stage.json"
            cross = root / "cross.json"
            out = root / "annotation"
            qwen.write_text(json.dumps(sample_qwen_segments(), ensure_ascii=False), encoding="utf-8")
            stage.write_text(json.dumps(sample_stage3_2_segments(), ensure_ascii=False), encoding="utf-8")
            cross.write_text(json.dumps(sample_cross_script_pairs(), ensure_ascii=False), encoding="utf-8")
            run_create(qwen, stage, cross, out, seed=42, requested_segments=2)

            self.assertTrue((out / "annotations.json").exists())
            self.assertFalse((root / "dataset").exists())

    def test_gold_selection_exact_requested_tokens_and_unique_ids(self) -> None:
        doc = create_annotation_document(sample_qwen_segments(), sample_stage3_2_segments(), seed=42)
        selected = select_gold_tokens(doc, sample_cross_script_pairs(), seed=42, requested_tokens=4)

        self.assertEqual(len(selected), 4)
        self.assertEqual(len({token["token_id"] for token in selected}), 4)

    def test_gold_selection_is_deterministic(self) -> None:
        doc = create_annotation_document(sample_qwen_segments(), sample_stage3_2_segments(), seed=42)
        first = select_gold_tokens(doc, sample_cross_script_pairs(), seed=42, requested_tokens=4)
        second = select_gold_tokens(doc, sample_cross_script_pairs(), seed=42, requested_tokens=4)

        self.assertEqual([token["token_id"] for token in first], [token["token_id"] for token in second])

    def test_gold_document_required_fields_and_blank_labels(self) -> None:
        doc = create_annotation_document(sample_qwen_segments(), sample_stage3_2_segments(), seed=42)
        selected = select_gold_tokens(doc, sample_cross_script_pairs(), seed=42, requested_tokens=3)
        gold_doc = create_gold_annotation_document(selected, seed=42)
        token = gold_doc["tokens"][0]

        for field in ["token_id", "segment_id", "position", "token", "script", "stage3_1_prediction", "stage3_2_prediction", "gold_language", "annotator_confidence", "notes", "status"]:
            self.assertIn(field, token)
        self.assertIsNone(token["gold_language"])
        self.assertIsNone(token["annotator_confidence"])
        self.assertEqual(token["status"], "pending")
        self.assertNotIn(token.get("stage3_2_prediction"), [token.get("gold_language")])

    def test_gold_validation_rejects_invalid_values(self) -> None:
        doc = create_annotation_document(sample_qwen_segments(), sample_stage3_2_segments(), seed=42)
        gold_doc = create_gold_annotation_document(select_gold_tokens(doc, sample_cross_script_pairs(), seed=42, requested_tokens=2), seed=42)
        gold_doc["tokens"][0]["gold_language"] = "bad"

        self.assertFalse(validate_gold_annotations(gold_doc)["valid"])

    def test_gold_stratification_includes_available_important_categories(self) -> None:
        doc = create_annotation_document(sample_qwen_segments(), sample_stage3_2_segments(), seed=42)
        selected = select_gold_tokens(doc, sample_cross_script_pairs(), seed=42, requested_tokens=5)
        categories = {category for token in selected for category in token["selection_categories"]}

        self.assertIn("cross_script", categories)
        self.assertIn("stage3_disagreement", categories)
        self.assertIn("technical_token", categories)
        self.assertIn("mixed_segment", categories)

    def test_gold_statistics_contains_requested_counts(self) -> None:
        doc = create_annotation_document(sample_qwen_segments(), sample_stage3_2_segments(), seed=42)
        gold_doc = create_gold_annotation_document(select_gold_tokens(doc, sample_cross_script_pairs(), seed=42, requested_tokens=5), seed=42)
        stats = gold_subset_statistics(gold_doc)

        self.assertEqual(stats["total_tokens"], 5)
        self.assertIn("script_distribution", stats)
        self.assertIn("stage3_disagreement_count", stats)
        self.assertIn("lexical_normalization_counts", stats)

    def test_run_create_gold_separate_output_and_preserves_source(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            source = root / "annotations.json"
            cross = root / "cross.json"
            out = root / "annotation_gold"
            source_doc = create_annotation_document(sample_qwen_segments(), sample_stage3_2_segments(), seed=42)
            source_text = json.dumps(source_doc, ensure_ascii=False)
            source.write_text(source_text, encoding="utf-8")
            cross.write_text(json.dumps(sample_cross_script_pairs(), ensure_ascii=False), encoding="utf-8")

            result = run_create_gold(source, cross, out, seed=42, requested_tokens=4)

            self.assertTrue((out / "gold_annotations.json").exists())
            self.assertTrue((out / "selection_manifest.json").exists())
            self.assertTrue((out / "subset_statistics.json").exists())
            self.assertFalse((root / "annotation" / "annotations.json").exists())
            self.assertEqual(source.read_text(encoding="utf-8"), source_text)
            self.assertTrue(result["validation"]["valid"])

    def test_gold_status_counts_pending_tokens(self) -> None:
        doc = create_annotation_document(sample_qwen_segments(), sample_stage3_2_segments(), seed=42)
        gold_doc = create_gold_annotation_document(select_gold_tokens(doc, sample_cross_script_pairs(), seed=42, requested_tokens=4), seed=42)

        self.assertEqual(gold_annotation_status(gold_doc)["pending"], 4)

    def test_gold_cli_status_and_validation_work(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            source = root / "annotations.json"
            cross = root / "cross.json"
            out = root / "annotation_gold"
            source.write_text(json.dumps(create_annotation_document(sample_qwen_segments(), sample_stage3_2_segments(), seed=42), ensure_ascii=False), encoding="utf-8")
            cross.write_text(json.dumps(sample_cross_script_pairs(), ensure_ascii=False), encoding="utf-8")
            script = Path(__file__).resolve().parents[1] / "run_annotation.py"

            subprocess.run(
                [
                    sys.executable,
                    str(script),
                    "gold-create",
                    "--source-annotations",
                    str(source),
                    "--cross-script-file",
                    str(cross),
                    "--output-dir",
                    str(out),
                    "--tokens",
                    "4",
                ],
                check=True,
                capture_output=True,
                text=True,
            )
            status = subprocess.run(
                [sys.executable, str(script), "gold-status", "--annotations", str(out / "gold_annotations.json")],
                check=True,
                capture_output=True,
                text=True,
            )
            validation = subprocess.run(
                [sys.executable, str(script), "gold-validate", "--annotations", str(out / "gold_annotations.json")],
                check=True,
                capture_output=True,
                text=True,
            )

            self.assertIn('"total_gold_subset_tokens": 4', status.stdout)
            self.assertIn('"valid": true', validation.stdout)

    def test_gold_compare_requires_complete_human_annotations(self) -> None:
        doc = create_annotation_document(sample_qwen_segments(), sample_stage3_2_segments(), seed=42)
        selected = select_gold_tokens(doc, sample_cross_script_pairs(), seed=42, requested_tokens=2)
        template = create_gold_annotation_document(selected, seed=42)
        candidate = json.loads(json.dumps(template))
        for token in candidate["tokens"]:
            token["gold_language"] = "hi"
            token["annotator_confidence"] = "high"
            token["status"] = "in_progress"

        result = compare_gold_annotation_documents(template, candidate)

        self.assertFalse(result["valid"])
        self.assertTrue(any("expected 'complete'" in error for error in result["errors"]))


if __name__ == "__main__":
    unittest.main()
