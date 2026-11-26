from __future__ import annotations

import copy
import unittest

from src.stage3_evaluation import (
    compare_metrics,
    error_analysis,
    evaluate_prediction_field,
    validate_gold_annotations,
)


def sample_tokens() -> list[dict]:
    return [
        {
            "token_id": "s1::tok_0000",
            "segment_id": "s1",
            "position": 0,
            "token": "इस",
            "script": "hi",
            "gold_language": "hi",
            "annotator_confidence": "high",
            "status": "complete",
            "stage3_1_prediction": "hi",
            "stage3_2_prediction": "hi",
        },
        {
            "token_id": "s1::tok_0001",
            "segment_id": "s1",
            "position": 1,
            "token": "slide",
            "script": "en",
            "gold_language": "en",
            "annotator_confidence": "high",
            "status": "complete",
            "stage3_1_prediction": "en",
            "stage3_2_prediction": "en",
        },
        {
            "token_id": "s1::tok_0002",
            "segment_id": "s1",
            "position": 2,
            "token": "डिजाइन",
            "script": "hi",
            "gold_language": "en",
            "annotator_confidence": "medium",
            "status": "complete",
            "stage3_1_prediction": "hi",
            "stage3_2_prediction": "en",
        },
        {
            "token_id": "s1::tok_0003",
            "segment_id": "s1",
            "position": 3,
            "token": "334",
            "script": "other",
            "gold_language": "other",
            "annotator_confidence": "high",
            "status": "complete",
            "stage3_1_prediction": "other",
            "stage3_2_prediction": "en",
        },
        {
            "token_id": "s1::tok_0004",
            "segment_id": "s1",
            "position": 4,
            "token": "ambig",
            "script": "en",
            "gold_language": "uncertain",
            "annotator_confidence": "low",
            "status": "complete",
            "stage3_1_prediction": "en",
            "stage3_2_prediction": "hi",
        },
    ]


class Stage3EvaluationTests(unittest.TestCase):
    def test_gold_validation_accepts_complete_gold(self) -> None:
        result = validate_gold_annotations({"tokens": sample_tokens()}, expected_tokens=5)

        self.assertTrue(result["valid"])
        self.assertEqual(result["gold_label_distribution"]["en"], 2)
        self.assertEqual(result["gold_label_distribution"]["uncertain"], 1)

    def test_gold_validation_detects_duplicate_token_ids(self) -> None:
        tokens = sample_tokens()
        tokens[1]["token_id"] = tokens[0]["token_id"]

        self.assertFalse(validate_gold_annotations({"tokens": tokens}, expected_tokens=5)["valid"])

    def test_gold_validation_detects_missing_labels(self) -> None:
        tokens = sample_tokens()
        tokens[0]["gold_language"] = None

        self.assertFalse(validate_gold_annotations({"tokens": tokens}, expected_tokens=5)["valid"])

    def test_gold_validation_detects_invalid_labels(self) -> None:
        tokens = sample_tokens()
        tokens[0]["gold_language"] = "bad"

        self.assertFalse(validate_gold_annotations({"tokens": tokens}, expected_tokens=5)["valid"])

    def test_gold_validation_detects_incomplete_annotations(self) -> None:
        tokens = sample_tokens()
        tokens[0]["status"] = "in_progress"

        self.assertFalse(validate_gold_annotations({"tokens": tokens}, expected_tokens=5)["valid"])

    def test_strict_evaluation_metrics_and_confusion_matrix(self) -> None:
        metrics = evaluate_prediction_field(sample_tokens(), "stage3_1_prediction")["strict"]

        self.assertAlmostEqual(metrics["accuracy"], 3 / 5)
        self.assertAlmostEqual(metrics["precision"], 3 / 5)
        self.assertAlmostEqual(metrics["recall"], 3 / 5)
        self.assertAlmostEqual(metrics["f1"], 3 / 5)
        self.assertEqual(metrics["confusion_matrix"]["en"]["hi"], 1)
        self.assertEqual(metrics["confusion_matrix"]["uncertain"]["en"], 1)

    def test_clear_label_evaluation_excludes_uncertain(self) -> None:
        metrics = evaluate_prediction_field(sample_tokens(), "stage3_1_prediction")["clear_label"]

        self.assertEqual(metrics["total_tokens"], 4)
        self.assertAlmostEqual(metrics["accuracy"], 3 / 4)

    def test_macro_and_weighted_f1(self) -> None:
        metrics = evaluate_prediction_field(sample_tokens(), "stage3_2_prediction")["clear_label"]

        self.assertIn("macro_precision", metrics)
        self.assertIn("macro_recall", metrics)
        self.assertIn("macro_f1", metrics)
        self.assertIn("weighted_f1", metrics)
        self.assertGreater(metrics["macro_f1"], 0)

    def test_stage3_comparison(self) -> None:
        stage3_1 = evaluate_prediction_field(sample_tokens(), "stage3_1_prediction")
        stage3_2 = evaluate_prediction_field(sample_tokens(), "stage3_2_prediction")
        comparison = compare_metrics(stage3_1, stage3_2)

        self.assertAlmostEqual(
            comparison["clear_label"]["accuracy"]["stage3_2_minus_stage3_1"],
            stage3_2["clear_label"]["accuracy"] - stage3_1["clear_label"]["accuracy"],
        )

    def test_error_categorization(self) -> None:
        analysis = error_analysis(sample_tokens())

        self.assertEqual(analysis["counts"]["stage3_1_wrong_stage3_2_correct"], 1)
        self.assertEqual(analysis["counts"]["stage3_1_correct_stage3_2_wrong"], 1)
        self.assertEqual(analysis["counts"]["both_wrong"], 1)
        self.assertEqual(analysis["counts"]["both_correct"], 2)


if __name__ == "__main__":
    unittest.main()
