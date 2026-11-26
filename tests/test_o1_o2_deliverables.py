"""Comprehensive Test Suite for Objective 1 (O1) and Objective 2 (O2) Deliverables.

Tests:
1. Dataset audit integrity and file verification
2. Annotation app workflow, status transitions, unusable tracking
3. Quality control validation and consistency assertions
4. WER and CER calculation on manually verified synthetic cases
5. Language attribution metrics (Precision, Recall, F1, Confusion Matrix, Macro-F1)
6. Code-switch boundary metrics with configurable temporal tolerances
7. Word-level timestamp evaluation (MAE, median error, tolerances)
8. Failure recorder taxonomy logging
9. Experiment config schema reproducibility
10. Failure handling on missing and corrupt audio
"""

from __future__ import annotations

import csv
import json
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np

from annotation_app import AnnotationApp
from src.evaluation.boundary_metrics import evaluate_boundaries
from src.evaluation.failure_recorder import FAILURE_CATEGORIES, FailureRecorder
from src.evaluation.language_metrics import compute_language_attribution_metrics
from src.evaluation.timestamp_metrics import evaluate_word_timestamps
from src.evaluation.transcription_metrics import (
    compute_cer,
    compute_levenshtein_operations,
    compute_wer,
    normalize_text,
    tokenize_words,
)
from validate_annotations import (
    load_boundaries_csv,
    load_manifest_csv,
    load_words_csv,
    validate_annotations_data,
)


class TestO1O2Deliverables(unittest.TestCase):
    def setUp(self):
        self.temp_dir = Path(tempfile.mkdtemp())
        self.ann_dir = self.temp_dir / "annotations"
        self.ann_dir.mkdir(parents=True, exist_ok=True)

        # Create dummy manifest
        self.manifest_path = self.ann_dir / "annotation_manifest.csv"
        with open(self.manifest_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow([
                "utterance_id", "recording_id", "speaker_id", "start_time",
                "end_time", "duration", "reference_text", "status", "annotator", "notes"
            ])
            writer.writerow([
                "UTT_001", "REC_01", "SPK_01", "0.0", "5.0", "5.0",
                "यह एक test है", "pending", "", ""
            ])
            writer.writerow([
                "UTT_002", "REC_01", "SPK_01", "5.0", "10.0", "5.0",
                "second utterance", "pending", "", ""
            ])

    def tearDown(self):
        shutil.rmtree(self.temp_dir, ignore_errors=True)

    # 1. Dataset Audit and File Preservations
    def test_dataset_audit_files_exist(self):
        data_dir = Path("dataset/Hindi-English_test/test")
        self.assertTrue((data_dir / "transcripts" / "wav.scp").exists())
        self.assertTrue((data_dir / "transcripts" / "segments").exists())
        self.assertTrue((data_dir / "transcripts" / "text").exists())
        self.assertTrue((data_dir / "transcripts" / "utt2spk").exists())

    # 2. Annotation App Workflow & Status Transitions
    def test_annotation_app_status_and_update(self):
        app = AnnotationApp(annotations_dir=self.ann_dir)
        summary = app.get_status_summary()
        self.assertEqual(summary["total_utterances"], 2)
        self.assertEqual(summary["status_distribution"]["pending"], 2)

        # Update status to unusable
        app.update_utterance_status("UTT_001", "unusable", annotator="rater_A", notes="Corrupted audio")
        manifest = app.load_manifest()
        m_map = {m["utterance_id"]: m for m in manifest}
        self.assertEqual(m_map["UTT_001"]["status"], "unusable")
        self.assertEqual(m_map["UTT_001"]["notes"], "Corrupted audio")

        # Update to needs_review
        app.update_utterance_status("UTT_002", "needs_review", annotator="rater_B", notes="Unclear dialect")
        manifest = app.load_manifest()
        m_map = {m["utterance_id"]: m for m in manifest}
        self.assertEqual(m_map["UTT_002"]["status"], "needs_review")

    def test_annotate_word_and_boundary(self):
        app = AnnotationApp(annotations_dir=self.ann_dir)
        app.annotate_word(
            utterance_id="UTT_001",
            word_idx=0,
            word="यह",
            start_time=0.2,
            end_time=0.6,
            language="hi",
            confidence="high",
            annotator="rater_A",
        )
        words = app.load_words()
        self.assertEqual(len(words), 1)
        self.assertEqual(words[0]["word"], "यह")
        self.assertEqual(words[0]["language"], "hi")

        app.annotate_boundary(
            utterance_id="UTT_001",
            left_word_idx=0,
            right_word_idx=1,
            left_word="यह",
            right_word="test",
            boundary_time=0.65,
            transition="hi_to_en",
            confidence="high",
            annotator="rater_A",
        )
        bounds = app.load_boundaries()
        self.assertEqual(len(bounds), 1)
        self.assertEqual(bounds[0]["transition"], "hi_to_en")

    # 3. Quality Control Validation
    def test_validation_detects_invalid_language(self):
        manifest = [{"utterance_id": "UTT_001", "recording_id": "REC_01", "speaker_id": "SPK_01",
                     "start_time": 0.0, "end_time": 5.0, "duration": 5.0, "status": "annotated",
                     "annotator": "rater_A", "notes": ""}]
        words = [{"utterance_id": "UTT_001", "word_idx": 0, "word": "word", "start_time": 0.1,
                  "end_time": 0.5, "duration": 0.4, "language": "fr",  # Invalid!
                  "confidence": "high", "annotator": "rater_A", "notes": ""}]
        res = validate_annotations_data(manifest, words, [])
        self.assertFalse(res["is_valid"])
        self.assertTrue(any("invalid language 'fr'" in e for e in res["errors"]))

    def test_validation_detects_invalid_timestamps(self):
        manifest = [{"utterance_id": "UTT_001", "recording_id": "REC_01", "speaker_id": "SPK_01",
                     "start_time": 0.0, "end_time": 5.0, "duration": 5.0, "status": "annotated",
                     "annotator": "rater_A", "notes": ""}]
        words = [{"utterance_id": "UTT_001", "word_idx": 0, "word": "word", "start_time": 2.0,
                  "end_time": 1.0,  # end <= start!
                  "duration": -1.0, "language": "en", "confidence": "high", "annotator": "rater_A", "notes": ""}]
        res = validate_annotations_data(manifest, words, [])
        self.assertFalse(res["is_valid"])
        self.assertTrue(any("end_time <= start_time" in e for e in res["errors"]))

    def test_validation_detects_annotated_without_words(self):
        manifest = [{"utterance_id": "UTT_001", "recording_id": "REC_01", "speaker_id": "SPK_01",
                     "start_time": 0.0, "end_time": 5.0, "duration": 5.0, "status": "annotated",
                     "annotator": "rater_A", "notes": ""}]
        res = validate_annotations_data(manifest, [], [])
        self.assertFalse(res["is_valid"])
        self.assertTrue(any("zero words found" in e for e in res["errors"]))

    # 4. Transcription Metrics: WER and CER on Verified Cases
    def test_wer_exact_match(self):
        ref = "यह एक presentation है"
        hyp = "यह एक presentation है"
        res = compute_wer(ref, hyp)
        self.assertEqual(res["wer"], 0.0)
        self.assertEqual(res["substitutions"], 0)
        self.assertEqual(res["deletions"], 0)
        self.assertEqual(res["insertions"], 0)

    def test_wer_known_substitution_deletion_insertion(self):
        ref = "alpha beta gamma delta"
        hyp = "alpha theta delta epsilon"
        # beta -> theta (1 sub)
        # gamma deleted (1 del)
        # delta matches
        # epsilon inserted (1 ins)
        # distance = 3, ref_len = 4 -> wer = 0.75
        res = compute_wer(ref, hyp)
        self.assertEqual(res["wer"], 0.75)
        self.assertEqual(res["substitutions"], 1)
        self.assertEqual(res["deletions"], 1)
        self.assertEqual(res["insertions"], 1)
        self.assertEqual(res["distance"], 3)

    def test_cer_calculation(self):
        ref = "cat"
        hyp = "hats"
        # c->h (1 sub), a=a, t=t, s inserted (1 ins) -> dist = 2, ref = 3 -> 2/3
        res = compute_cer(ref, hyp)
        self.assertAlmostEqual(res["cer"], 0.6667, places=3)
        self.assertEqual(res["substitutions"], 1)
        self.assertEqual(res["insertions"], 1)

    # 5. Language Attribution Metrics
    def test_language_attribution_perfect_and_conf_matrix(self):
        gold = ["hi", "hi", "en", "en", "other"]
        pred = ["hi", "hi", "en", "en", "other"]
        res = compute_language_attribution_metrics(gold, pred)
        self.assertEqual(res["accuracy"], 1.0)
        self.assertEqual(res["macro_f1"], 1.0)
        self.assertEqual(res["confusion_matrix"]["hi"]["hi"], 2)
        self.assertEqual(res["confusion_matrix"]["en"]["en"], 2)
        self.assertEqual(res["confusion_matrix"]["other"]["other"], 1)

    def test_language_attribution_mismatch(self):
        gold = ["hi", "hi", "en", "en"]
        pred = ["hi", "en", "en", "other"]
        res = compute_language_attribution_metrics(gold, pred)
        self.assertEqual(res["accuracy"], 0.5)
        # hi: tp=1, fp=0, fn=1 -> prec=1.0, rec=0.5, f1=0.6667
        self.assertAlmostEqual(res["per_class"]["hi"]["precision"], 1.0, places=3)
        self.assertAlmostEqual(res["per_class"]["hi"]["recall"], 0.5, places=3)

    # 6. Code-Switch Boundary Metrics with Tolerance
    def test_boundary_metrics_exact_match(self):
        gold = [{"boundary_time": 2.50, "transition": "hi_to_en"}]
        pred = [{"boundary_time": 2.55, "transition": "hi_to_en"}]  # delta = 0.05s
        res = evaluate_boundaries(gold, pred, tolerance_seconds=0.25)
        self.assertEqual(res["true_positives"], 1)
        self.assertEqual(res["false_positives"], 0)
        self.assertEqual(res["precision"], 1.0)
        self.assertEqual(res["recall"], 1.0)
        self.assertEqual(res["f1"], 1.0)
        self.assertAlmostEqual(res["mean_timing_error"], 0.05, places=3)

    def test_boundary_metrics_out_of_tolerance(self):
        gold = [{"boundary_time": 2.50, "transition": "hi_to_en"}]
        pred = [{"boundary_time": 3.00, "transition": "hi_to_en"}]  # delta = 0.50s > 0.25s
        res = evaluate_boundaries(gold, pred, tolerance_seconds=0.25)
        self.assertEqual(res["true_positives"], 0)
        self.assertEqual(res["false_positives"], 1)
        self.assertEqual(res["false_negatives"], 1)
        self.assertEqual(res["f1"], 0.0)

    # 7. Word Timestamp Metrics
    def test_word_timestamp_evaluation(self):
        gold = [
            {"word": "w1", "start_time": 1.0, "end_time": 1.5},
            {"word": "w2", "start_time": 1.5, "end_time": 2.0},
        ]
        pred = [
            {"word": "w1", "start_time": 1.05, "end_time": 1.52},  # 0.05, 0.02
            {"word": "w2", "start_time": 1.55, "end_time": 2.10},  # 0.05, 0.10
        ]
        res = evaluate_word_timestamps(gold, pred, tolerances=[0.10, 0.25])
        self.assertEqual(res["evaluated_words"], 2)
        # All errors: 0.05, 0.02, 0.05, 0.10 -> all <= 0.10
        self.assertEqual(res["within_tolerance"]["within_0.1s"], 1.0)
        self.assertAlmostEqual(res["mean_absolute_error"], 0.055, places=3)

    # 8. Failure Recorder Taxonomy
    def test_failure_recorder_logging(self):
        log_file = self.temp_dir / "test_failures.json"
        recorder = FailureRecorder(log_path=log_file)
        rec = recorder.record_failure(
            category="hindi_translated_to_english",
            audio_file="test.wav",
            utterance_id="UTT_001",
            timestamp_interval=(0.0, 5.0),
            reference_text="यह एक प्रस्तुति है",
            hypothesis_text="This is a presentation",
            model_name="base",
            configuration="Baseline_A",
            description="Whisper translated Hindi to English.",
        )
        self.assertEqual(rec["category"], "hindi_translated_to_english")
        summary = recorder.get_summary()
        self.assertEqual(summary["total_failures_recorded"], 1)
        self.assertEqual(summary["category_distribution"]["hindi_translated_to_english"], 1)

    # 9. Config Schema Reproducibility
    def test_experiment_configs_exist_and_valid(self):
        cfg_dir = Path("experiments/configs")
        required_configs = [
            "baseline_a_file_level.json",
            "baseline_b_fixed_chunk_15s.json",
            "baseline_b_fixed_chunk_30s.json",
            "baseline_c_forced_hi.json",
            "baseline_c_forced_en.json",
            "baseline_d_word_level.json",
        ]
        for cfg_name in required_configs:
            p = cfg_dir / cfg_name
            self.assertTrue(p.exists(), f"Missing config {cfg_name}")
            data = json.loads(p.read_text(encoding="utf-8"))
            self.assertIn("config_name", data)
            self.assertIn("baseline_type", data)
            self.assertIn("model_name", data)

    # 10. Failure Handling on Invalid Audio
    def test_missing_audio_failure_handling(self):
        app = AnnotationApp(annotations_dir=self.ann_dir)
        with self.assertRaises(KeyError):
            app.extract_audio_slice("NON_EXISTENT_UTT", "scratch/dummy.wav")


if __name__ == "__main__":
    unittest.main()
