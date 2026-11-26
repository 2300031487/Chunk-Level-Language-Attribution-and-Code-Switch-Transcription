import unittest
import json
from pathlib import Path
from src.independent_annotation_workflow import AnnotationWorkflow

class TestTimestampVerification(unittest.TestCase):
    def setUp(self):
        self.rater_a = AnnotationWorkflow("rater_A")
        self.rater_b = AnnotationWorkflow("rater_B")
        try:
            self.rater_a.initialize()
        except ValueError:
            pass
        try:
            self.rater_b.initialize()
        except ValueError:
            pass
        
        self.rec_id = "n3lwFhZkSdbJkOa0"
        
        # Ensure manifests exist
        self.ver_manifest = Path("outputs/independent_evaluation/timestamp_verification_manifest.json")
        self.assertTrue(self.ver_manifest.exists())
        self.v_data = json.loads(self.ver_manifest.read_text("utf-8"))
        
    def test_sample_is_deterministic_and_shared(self):
        # 6. Timestamp verification sample is deterministic.
        # 7. Both raters receive the same frozen verification sample.
        self.assertEqual(self.v_data["random_seed"], 42)
        self.assertEqual(len(self.v_data["sampled_tokens"]), 50)
        
        # Load for both raters
        data_a = self.rater_a.load_recording(self.rec_id)
        data_b = self.rater_b.load_recording(self.rec_id)
        
        ver_tokens_a = [t for t in data_a["tokens"] if t.get("_requires_timestamp_verification")]
        ver_tokens_b = [t for t in data_b["tokens"] if t.get("_requires_timestamp_verification")]
        
        self.assertEqual(len(ver_tokens_a), len(ver_tokens_b))
        for a, b in zip(ver_tokens_a, ver_tokens_b):
            self.assertEqual(a["token_id"], b["token_id"])
            
    def test_automatic_timestamps_native(self):
        # 1. Automatic timestamps do not require human acceptance.
        # 2. Automatic timestamps remain marked automatic.
        data = self.rater_a.load_recording(self.rec_id)
        
        aligned = [t for t in data["tokens"] if t.get("_alignment_status") == "aligned"]
        self.assertTrue(len(aligned) > 0)
        
        for t in aligned:
            # Should have natively populated start/end without accept
            if not t.get("human_timestamp_action"):
                self.assertIsNotNone(t["start"])
                self.assertIsNotNone(t["end"])
                self.assertEqual(t["timestamp_source"], "automatic_dtw")
                
    def test_failed_alignments_remain_none(self):
        # 5. Failed alignments remain None.
        # 10. No timestamp interpolation occurs.
        data = self.rater_a.load_recording(self.rec_id)
        
        failed = [t for t in data["tokens"] if t.get("_alignment_status") == "failed"]
        for t in failed:
            self.assertIsNone(t["start"])
            self.assertIsNone(t["end"])
            self.assertEqual(t["timestamp_source"], "alignment_failed")
            
    def test_human_correction_preserves_proposal(self):
        # 4. Human correction preserves the original automatic timestamp.
        data = self.rater_a.load_recording(self.rec_id)
        t = [tok for tok in data["tokens"] if tok.get("_alignment_status") == "aligned"][0]
        
        orig_start = t["_proposed_start"]
        t["start"] = orig_start + 1.0
        t["human_timestamp_action"] = "corrected"
        
        # Save and reload
        self.rater_a.save_recording(self.rec_id, data)
        data2 = self.rater_a.load_recording(self.rec_id)
        
        t2 = [tok for tok in data2["tokens"] if tok["token_id"] == t["token_id"]][0]
        self.assertEqual(t2["start"], orig_start + 1.0)
        self.assertEqual(t2["_proposed_start"], orig_start)
        self.assertEqual(t2["human_timestamp_action"], "corrected")
        
        # Cleanup
        t2["start"] = orig_start
        del t2["human_timestamp_action"]
        self.rater_a.save_recording(self.rec_id, data2)
        
    def test_rater_isolation(self):
        # 8. Rater A/B isolation remains intact.
        data_a = self.rater_a.load_recording(self.rec_id)
        data_b = self.rater_b.load_recording(self.rec_id)
        
        t_a = data_a["tokens"][0]
        t_a["notes"] = "rater A note"
        self.rater_a.save_recording(self.rec_id, data_a)
        
        data_b_re = self.rater_b.load_recording(self.rec_id)
        t_b = data_b_re["tokens"][0]
        self.assertNotEqual(t_b.get("notes"), "rater A note")
        
        # Cleanup
        t_a["notes"] = ""
        self.rater_a.save_recording(self.rec_id, data_a)

if __name__ == '__main__':
    unittest.main()
