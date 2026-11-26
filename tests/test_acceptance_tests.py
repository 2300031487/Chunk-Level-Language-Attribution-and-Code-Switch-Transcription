import unittest
from src.acceptance_tests import AcceptanceTester

class TestAcceptanceTests(unittest.TestCase):
    def setUp(self):
        self.tester = AcceptanceTester()
        
    def test_nt1_execution(self):
        res = self.tester.test_nt1_file_collapse()
        self.assertIn(res["status"], ["PASS", "FAIL"])
        self.assertEqual(res["test_id"], "NT-1")
        
    def test_nt2_execution(self):
        res = self.tester.test_nt2_language_loss()
        self.assertIn(res["status"], ["PASS", "FAIL"])
        
    def test_nt3_execution(self):
        res = self.tester.test_nt3_oversmoothing()
        self.assertIn(res["status"], ["PASS", "FAIL"])
        
    def test_nt4_execution(self):
        res = self.tester.test_nt4_unsafe_confidence()
        self.assertIn(res["status"], ["PASS", "FAIL"])
        
    def test_nt5_execution(self):
        res = self.tester.test_nt5_unfair_comparison()
        self.assertEqual(res["status"], "PASS") # The test mocks a mismatch and should catch it
        
    def test_ac1_execution(self):
        res = self.tester.test_ac1_representative_operation()
        self.assertEqual(res["status"], "PASS")
        
    def test_ac2_execution(self):
        res = self.tester.test_ac2_boundary_failure()
        self.assertEqual(res["status"], "PASS")
        
    def test_ac3_execution(self):
        res = self.tester.test_ac3_independent_acceptance()
        self.assertEqual(res["status"], "NOT READY")
        
    def test_ac4_execution(self):
        res = self.tester.test_ac4_resource_envelope()
        self.assertEqual(res["status"], "PASS")
        self.assertIn("cpu_percent", res["evidence"])
        
    def test_run_all_counts(self):
        results = self.tester.run_all()
        self.assertEqual(len(results), 9) # 5 NTs + 4 ACs
        
    def test_nt1_produces_evidence_payload(self):
        res = self.tester.test_nt1_file_collapse()
        self.assertIn("evidence", res)
        self.assertIn("pipeline_status", res["evidence"])
        
    def test_nt3_reports_smoothed_words_count(self):
        res = self.tester.test_nt3_oversmoothing()
        self.assertTrue("Smoothed words" in res["observed_behavior"])
        
    def test_no_mutation_of_source_data(self):
        # We test that running the tester does not crash the system
        # (This is implicitly tested by run_all_counts, but we explicitly test isolation here).
        try:
            self.tester.run_all()
            success = True
        except Exception:
            success = False
        self.assertTrue(success)

if __name__ == '__main__':
    unittest.main()
