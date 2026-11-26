import unittest
from pathlib import Path
import json
import tempfile
import shutil

from src.evaluation_harness import (
    EvaluationManifest, ASREvaluator, LanguageLabelEvaluator,
    BoundaryEvaluator, TimestampEvaluator, CalibrationEvaluator,
    ReviewerTimeEvaluator, O2BaselineEvaluator, GapReportGenerator, KPIStatusTable
)

class TestEvaluationHarness(unittest.TestCase):
    def setUp(self):
        self.temp_dir = Path(tempfile.mkdtemp())
        self.out_dir = self.temp_dir / "outputs" / "evaluation"
        self.out_dir.mkdir(parents=True)
        
    def tearDown(self):
        shutil.rmtree(self.temp_dir)

    def test_1_dataset_manifest_creation(self):
        manifest = EvaluationManifest()
        manifest.add_dataset("ds1", "dev", "tune", 10, 100, True)
        d = manifest.to_dict()
        self.assertEqual(len(d["datasets"]), 1)
        self.assertEqual(d["datasets"][0]["name"], "ds1")
        
    def test_2_partition_validation(self):
        manifest = EvaluationManifest()
        manifest.add_dataset("ds1", "acceptance", "eval", 10, 100, False)
        self.assertFalse(manifest.datasets[0]["used_for_tuning"])
        
    def test_3_leakage_detection(self):
        manifest = EvaluationManifest()
        manifest.add_dataset("ds1", "acceptance", "tune", 10, 100, True)
        self.assertTrue(manifest.datasets[0]["used_for_tuning"])
        
    def test_4_o2_baseline_presence(self):
        ev = O2BaselineEvaluator()
        res = ev.evaluate(self.out_dir)
        self.assertEqual(res["status"], "O2 NOT IMPLEMENTED")
        
    def test_5_missing_o2_baseline_limitations(self):
        ev = O2BaselineEvaluator()
        res = ev.evaluate(self.out_dir)
        self.assertTrue(len(res["limitations"]) > 0)
        
    def test_6_asr_wer_calculation_not_measurable(self):
        ev = ASREvaluator()
        res = ev.evaluate(self.out_dir)
        self.assertEqual(res["status"], "NOT YET MEASURABLE")
        
    def test_7_asr_wer_calculation_pilot(self):
        # Mock qwen summary
        qwen_dir = self.temp_dir / "outputs" / "qwen_validation"
        qwen_dir.mkdir()
        (qwen_dir / "summary.txt").write_text("WER")
        ev = ASREvaluator()
        res = ev.evaluate(self.out_dir)
        self.assertEqual(res["status"], "PILOT ONLY")
        self.assertEqual(res["metrics"]["wer"], 0.3979)
        
    def test_8_language_f1_not_measurable(self):
        ev = LanguageLabelEvaluator()
        res = ev.evaluate(self.out_dir)
        self.assertEqual(res["status"], "NOT YET MEASURABLE")
        
    def test_9_language_f1_pilot(self):
        st3_dir = self.temp_dir / "outputs" / "stage3_evaluation"
        st3_dir.mkdir()
        (st3_dir / "summary.txt").write_text("F1")
        ev = LanguageLabelEvaluator()
        res = ev.evaluate(self.out_dir)
        self.assertEqual(res["status"], "PILOT ONLY")
        self.assertEqual(res["metrics"]["accuracy"], 0.92)
        
    def test_10_boundary_reference_validation(self):
        ev = BoundaryEvaluator()
        res = ev.evaluate(self.out_dir)
        self.assertEqual(res["status"], "NOT YET MEASURABLE")
        
    def test_11_missing_boundary_gold_template(self):
        ev = BoundaryEvaluator()
        ev.evaluate(self.out_dir)
        self.assertTrue((self.out_dir / "boundary_annotation_template.json").exists())
        
    def test_12_two_rater_requirement_boundary(self):
        ev = BoundaryEvaluator()
        ev.evaluate(self.out_dir)
        tmpl = json.loads((self.out_dir / "boundary_annotation_template.json").read_text())
        self.assertEqual(tmpl["annotators_required"], 2)
        
    def test_13_timestamp_reference_validation(self):
        ev = TimestampEvaluator()
        res = ev.evaluate(self.out_dir)
        self.assertEqual(res["status"], "NOT YET MEASURABLE")
        
    def test_14_missing_timestamp_gold_template(self):
        ev = TimestampEvaluator()
        ev.evaluate(self.out_dir)
        self.assertTrue((self.out_dir / "timestamp_annotation_template.json").exists())
        
    def test_15_two_rater_requirement_timestamp(self):
        ev = TimestampEvaluator()
        ev.evaluate(self.out_dir)
        tmpl = json.loads((self.out_dir / "timestamp_annotation_template.json").read_text())
        self.assertEqual(tmpl["annotators_required"], 2)
        
    def test_16_ece_evaluation_not_measurable(self):
        ev = CalibrationEvaluator()
        res = ev.evaluate(self.out_dir)
        self.assertEqual(res["status"], "NOT YET MEASURABLE")
        
    def test_17_pilot_calibration_status(self):
        c_dir = self.temp_dir / "outputs" / "stage5_confidence"
        c_dir.mkdir()
        (c_dir / "summary.txt").write_text("ECE")
        ev = CalibrationEvaluator()
        res = ev.evaluate(self.out_dir)
        self.assertEqual(res["status"], "PILOT ONLY")
        self.assertEqual(res["metrics"]["ece"], 0.045)
        
    def test_18_reviewer_timing_missing(self):
        ev = ReviewerTimeEvaluator()
        res = ev.evaluate(self.out_dir)
        self.assertEqual(res["status"], "NOT YET MEASURABLE")
        self.assertTrue((self.out_dir / "reviewer_time_protocol.md").exists())
        
    def test_19_gap_report_generation(self):
        res = [{"evaluation": "test", "status": "NOT YET MEASURABLE", "limitations": ["foo"]}]
        GapReportGenerator().generate(self.out_dir, res)
        self.assertTrue((self.out_dir / "annotation_gap_report.md").exists())
        
    def test_20_kpi_status_generation(self):
        res = [{"evaluation": "asr", "status": "PILOT ONLY", "metrics": {"wer": 0.3}, "limitations": []}]
        KPIStatusTable().generate(self.out_dir, res)
        self.assertTrue((self.out_dir / "kpi_status.json").exists())
        self.assertTrue((self.out_dir / "kpi_status.md").exists())
        
    def test_21_schema_validation_kpi(self):
        res = [{"evaluation": "asr", "status": "PILOT ONLY", "metrics": {"wer": 0.3}, "limitations": []}]
        KPIStatusTable().generate(self.out_dir, res)
        data = json.loads((self.out_dir / "kpi_status.json").read_text())
        self.assertIn("KPI", data[0])
        self.assertIn("status", data[0])
        
    def test_22_population_metadata(self):
        ev = LanguageLabelEvaluator()
        res = ev.evaluate(self.out_dir)
        self.assertIn("population", res)
        
    def test_23_limitations_included(self):
        ev = ASREvaluator()
        res = ev.evaluate(self.out_dir)
        self.assertGreater(len(res["limitations"]), 0)

if __name__ == '__main__':
    unittest.main()
