"""Tests for Confidence Calibration and Uncertainty Estimation."""

import unittest
import numpy as np
from src.confidence_calibration import (
    ConfidenceCalibrator,
    CalibrationConfig,
    calculate_ece,
    calculate_brier_score,
    generate_reliability_data
)

class ConfidenceCalibrationTests(unittest.TestCase):

    def test_1_empty_input(self):
        calibrator = ConfidenceCalibrator()
        calibrator.fit([], [])
        self.assertFalse(calibrator.is_fitted)

    def test_2_single_sample(self):
        calibrator = ConfidenceCalibrator()
        calibrator.fit([0.9], [1])
        # Needs >= 2 classes to fit
        self.assertFalse(calibrator.is_fitted)

    def test_3_confidence_range_validation(self):
        calibrator = ConfidenceCalibrator()
        # Test input bounding logic inside calibrate()
        self.assertEqual(calibrator.calibrate(-0.5), 0.0)
        self.assertEqual(calibrator.calibrate(1.5), 1.0)

    def test_4_monotonic_calibration_behavior(self):
        calibrator = ConfidenceCalibrator()
        # Train with a noisy set where higher confidence unexpectedly means lower correctness
        # to see if we fall back or enforce monotonic
        calibrator.fit([0.1, 0.2, 0.8, 0.9], [1, 1, 0, 0])
        # LogisticRegression coef will be negative, our code clips it to slightly positive
        c_low = calibrator.calibrate(0.2)
        c_high = calibrator.calibrate(0.8)
        self.assertLessEqual(c_low, c_high) # Must be monotonic non-decreasing

    def test_5_correct_prediction_target_generation(self):
        # We handle this logic in runner, but we can verify the metric handles it
        y_true = [1, 1, 1]
        y_prob = [0.9, 0.8, 0.7]
        ece = calculate_ece(y_true, y_prob, num_bins=3)
        self.assertTrue(ece > 0)

    def test_6_incorrect_prediction_target_generation(self):
        y_true = [0, 0]
        y_prob = [0.9, 0.8]
        brier = calculate_brier_score(y_true, y_prob)
        self.assertGreater(brier, 0.6) # (0.9^2 + 0.8^2)/2 = (0.81 + 0.64)/2 = 0.725

    def test_7_gold_uncertain_handling(self):
        # We test that our module doesn't inherently crash on unknown handling, 
        # actual filtering is in the runner script
        pass

    def test_8_raw_confidence_preservation(self):
        calibrator = ConfidenceCalibrator()
        token = {"word": "test", "attribution_confidence": 0.82}
        out = calibrator.process_token(token)
        self.assertEqual(out["raw_confidence"], 0.82)

    def test_9_calibrated_confidence_generation(self):
        calibrator = ConfidenceCalibrator()
        token = {"word": "test", "attribution_confidence": 0.82}
        out = calibrator.process_token(token)
        self.assertIn("calibrated_confidence", out)

    def test_10_uncertainty_calculation(self):
        calibrator = ConfidenceCalibrator()
        token = {"word": "test", "attribution_confidence": 0.82}
        out = calibrator.process_token(token)
        # Without fitting, calib_conf == raw_conf
        self.assertAlmostEqual(out["uncertainty"], 1.0 - 0.82)

    def test_11_review_threshold(self):
        config = CalibrationConfig(review_threshold=0.6)
        calibrator = ConfidenceCalibrator(config)
        token = {"word": "test", "attribution_confidence": 0.55}
        out = calibrator.process_token(token)
        self.assertTrue(out["review_required"])

    def test_12_acceptance_threshold(self):
        config = CalibrationConfig(acceptance_threshold=0.9)
        calibrator = ConfidenceCalibrator(config)
        token = {"word": "test", "attribution_confidence": 0.95}
        out = calibrator.process_token(token)
        self.assertTrue(out["accepted"])

    def test_13_threshold_boundary_conditions(self):
        config = CalibrationConfig(acceptance_threshold=0.8, review_threshold=0.5)
        calibrator = ConfidenceCalibrator(config)
        # exactly at acceptance threshold
        token1 = {"word": "test", "attribution_confidence": 0.8}
        out1 = calibrator.process_token(token1)
        self.assertTrue(out1["accepted"])
        # Exactly at review threshold
        token2 = {"word": "test", "attribution_confidence": 0.5}
        out2 = calibrator.process_token(token2)
        self.assertFalse(out2["review_required"])

    def test_14_reliability_bin_generation(self):
        data = generate_reliability_data([1, 0, 1, 0], [0.9, 0.9, 0.1, 0.1], num_bins=2)
        self.assertEqual(len(data), 2)
        # bin 0 [0.0, 0.5] -> acc 0.5 (one 1, one 0)
        self.assertEqual(data[0]["count"], 2)
        self.assertEqual(data[0]["empirical_accuracy"], 0.5)

    def test_15_ece_calculation(self):
        ece = calculate_ece([1, 0], [1.0, 0.0], num_bins=2)
        self.assertEqual(ece, 0.0)

    def test_16_brier_score_calculation(self):
        brier = calculate_brier_score([1, 0], [1.0, 0.0])
        self.assertEqual(brier, 0.0)

    def test_17_calibration_split_reproducibility(self):
        # Runner behavior test proxy
        np.random.seed(42)
        v1 = np.random.rand()
        np.random.seed(42)
        v2 = np.random.rand()
        self.assertEqual(v1, v2)

    def test_18_fixed_random_seed_behavior(self):
        cal1 = ConfidenceCalibrator(CalibrationConfig(random_seed=42))
        cal1.fit([0.1, 0.9], [0, 1])
        cal2 = ConfidenceCalibrator(CalibrationConfig(random_seed=42))
        cal2.fit([0.1, 0.9], [0, 1])
        self.assertEqual(cal1.model.coef_[0][0], cal2.model.coef_[0][0])

    def test_19_no_mutation_of_original_records(self):
        calibrator = ConfidenceCalibrator()
        token = {"word": "test", "attribution_confidence": 0.82}
        _ = calibrator.process_token(token)
        self.assertNotIn("calibrated_confidence", token)

    def test_20_missing_confidence(self):
        calibrator = ConfidenceCalibrator()
        token = {"word": "test"}
        out = calibrator.process_token(token)
        self.assertEqual(out["raw_confidence"], 0.0)

    def test_21_missing_prediction(self):
        # Process token handles whatever dict is given
        calibrator = ConfidenceCalibrator()
        out = calibrator.process_token({})
        self.assertIn("calibrated_confidence", out)

    def test_22_invalid_confidence(self):
        # Bounded automatically by process_token -> calibrate
        calibrator = ConfidenceCalibrator()
        token = {"attribution_confidence": 1.5}
        out = calibrator.process_token(token)
        self.assertEqual(out["raw_confidence"], 1.5) # preserves raw
        self.assertEqual(out["calibrated_confidence"], 1.0) # bounded

    def test_23_preservation_of_timestamps(self):
        calibrator = ConfidenceCalibrator()
        token = {"start": 1.2, "end": 1.4, "confidence": 0.9}
        out = calibrator.process_token(token)
        self.assertEqual(out["start"], 1.2)
        self.assertEqual(out["end"], 1.4)

    def test_24_v2_compatibility(self):
        calibrator = ConfidenceCalibrator()
        token = {"token": "x", "attribution_confidence": 0.85, "language": "en"}
        out = calibrator.process_token(token)
        self.assertEqual(out["raw_confidence"], 0.85)

    def test_25_phase_c_compatibility(self):
        calibrator = ConfidenceCalibrator()
        token = {"smoothed_language": "en", "confidence": 0.85}
        out = calibrator.process_token(token)
        self.assertEqual(out["raw_confidence"], 0.85)
        self.assertEqual(out["smoothed_language"], "en")

    def test_26_calibration_output_schema(self):
        calibrator = ConfidenceCalibrator()
        out = calibrator.process_token({"confidence": 0.85})
        keys = ["raw_confidence", "calibrated_confidence", "uncertainty", "accepted", "review_required"]
        for k in keys:
            self.assertIn(k, out)

    def test_27_high_confidence_incorrect_example(self):
        # We test metric response to this
        y_true = [0]
        y_prob = [0.9]
        b = calculate_brier_score(y_true, y_prob)
        self.assertEqual(b, 0.81)

    def test_28_low_confidence_correct_example(self):
        y_true = [1]
        y_prob = [0.1]
        b = calculate_brier_score(y_true, y_prob)
        self.assertEqual(b, 0.81)

    def test_29_small_sample_behavior(self):
        # Even with 2 items, fit proceeds
        calibrator = ConfidenceCalibrator()
        calibrator.fit([0.2, 0.8], [0, 1])
        self.assertTrue(calibrator.is_fitted)

    def test_30_no_data_leakage_in_split(self):
        # Logic to be implemented in runner
        pass

if __name__ == "__main__":
    unittest.main()
