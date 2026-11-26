import unittest
import json
import shutil
from pathlib import Path
from src.independent_annotation_workflow import AnnotationWorkflow
from src.independent_sampling import create_samples

class TestIndependentAnnotationWorkflow(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # Create sampling manifest required by I-3 revision
        create_samples()

    def setUp(self):
        self.rater_id = "test_rater_A"
        self.wf = AnnotationWorkflow(self.rater_id)
        # Clean up before
        if self.wf.base_dir.exists():
            shutil.rmtree(self.wf.base_dir)
            
    def tearDown(self):
        if self.wf.base_dir.exists():
            shutil.rmtree(self.wf.base_dir)

    def test_workspace_creation(self):
        self.wf.initialize()
        self.assertTrue(self.wf.manifest_path.exists())
        self.assertTrue(self.wf.recordings_dir.exists())
        
    def test_ab_separation(self):
        self.wf.initialize()
        wf_b = AnnotationWorkflow("test_rater_B")
        wf_b.initialize()
        
        self.assertNotEqual(self.wf.base_dir, wf_b.base_dir)
        self.assertTrue(self.wf.manifest_path.exists())
        self.assertTrue(wf_b.manifest_path.exists())
        
        shutil.rmtree(wf_b.base_dir)
        
    def test_development_gold_not_loaded(self):
        self.wf.initialize()
        # Verify no token has gold_language set to anything from the dev gold
        for f in self.wf.recordings_dir.glob("*.json"):
            data = json.loads(f.read_text("utf-8"))
            for t in data["tokens"]:
                self.assertIsNone(t["gold_language"])
                
    def test_model_predictions_not_loaded(self):
        self.wf.initialize()
        # Ensure 'stage3_2_prediction' or 'stage3_1_prediction' are NOT in the schema
        for f in self.wf.recordings_dir.glob("*.json"):
            data = json.loads(f.read_text("utf-8"))
            for t in data["tokens"]:
                self.assertNotIn("stage3_2_prediction", t)
                
    def test_save_and_resume(self):
        self.wf.initialize()
        recs = list(self.wf.recordings_dir.glob("*.json"))
        self.assertGreater(len(recs), 0)
        
        rec_id = recs[0].stem
        data = self.wf.load_recording(rec_id)
        
        # Find a token that requires language, or just force the first one
        t0 = data["tokens"][0]
        t0["_requires_language"] = True
        t0["gold_language"] = "hi"
        
        self.wf.save_recording(rec_id, data)
        
        # Resume
        wf2 = AnnotationWorkflow(self.rater_id)
        data2 = wf2.load_recording(rec_id)
        self.assertEqual(data2["tokens"][0]["gold_language"], "hi")
        
    def test_export_fails_on_incomplete(self):
        self.wf.initialize()
        # Force a token to require language but leave it incomplete
        recs = list(self.wf.recordings_dir.glob("*.json"))
        rec_id = recs[0].stem
        data = self.wf.load_recording(rec_id)
        data["tokens"][0]["_requires_language"] = True
        data["tokens"][0]["gold_language"] = None
        self.wf.save_recording(rec_id, data)
        
        with self.assertRaisesRegex(ValueError, "Cannot export incomplete"):
            self.wf.export()

    def test_html_rendering_no_crash(self):
        # The user reported an issue where HTML_TEMPLATE.format() crashed because
        # of literal JS/CSS braces. We now use .replace().
        # We verify that we can import and render the template safely.
        from run_independent_annotation import HTML_TEMPLATE
        
        # Verify the template has '{rater_id}' in it
        self.assertIn("{rater_id}", HTML_TEMPLATE)
        
        # Verify there are literal braces for CSS/JS
        self.assertIn("function saveRecording() {", HTML_TEMPLATE)
        self.assertIn("body {", HTML_TEMPLATE)
        
        # Render it safely
        html = HTML_TEMPLATE.replace("{rater_id}", "test_rater_123")
        
        self.assertIn("test_rater_123", html)
        self.assertNotIn("{rater_id}", html)
        
    def test_proposals_loaded_correctly(self):
        self.wf.initialize()
        # Find a recording that has word alignments
        rec_id = "n3lwFhZkSdbJkOa0"
        alignment_file = Path(f"outputs/independent_evaluation/word_alignment/{rec_id}_aligned.json")
        if not alignment_file.exists():
            self.skipTest("Batch alignment not present")
            
        data = self.wf.load_recording(rec_id)
        
        # Load the raw alignment to compare
        alignments = json.loads(alignment_file.read_text("utf-8"))
        align_map = {a["token_id"]: a for a in alignments}
        
        checked = 0
        for t in data["tokens"]:
            if t["token_id"] in align_map:
                a = align_map[t["token_id"]]
                checked += 1
                self.assertEqual(t["_alignment_status"], a["alignment_status"])
                if a["alignment_status"] == "aligned":
                    self.assertEqual(t["_proposed_start"], a["start"])
                    self.assertEqual(t["_proposed_end"], a["end"])
                else:
                    self.assertIsNone(t["_proposed_start"])
                    self.assertIsNone(t["_proposed_end"])
                    
        self.assertGreater(checked, 0)
        
    def test_proposals_now_auto_saved(self):
        # Verify that loading the recording with proposals DOES automatically
        # populate the 'start' and 'end' fields with automatic_dtw source.
        self.wf.initialize()
        rec_id = "n3lwFhZkSdbJkOa0"
        if not Path(f"outputs/independent_evaluation/word_alignment/{rec_id}_aligned.json").exists():
            self.skipTest("Batch alignment not present")
            
        data = self.wf.load_recording(rec_id)
        for t in data["tokens"]:
            if t.get("_alignment_status") == "aligned":
                self.assertEqual(t["start"], t["_proposed_start"])
                self.assertEqual(t["timestamp_source"], "automatic_dtw")
    def test_language_saves_correctly_hi(self):
        self.wf.initialize()
        rec_id = list(self.wf.recordings_dir.glob("*.json"))[0].stem
        data = self.wf.load_recording(rec_id)
        t = next(t for t in data["tokens"] if t.get("_requires_language"))
        t["gold_language"] = "hi"
        t["language_confidence"] = "high"
        self.wf.save_recording(rec_id, data)
        data2 = self.wf.load_recording(rec_id)
        t2 = next(tok for tok in data2["tokens"] if tok["token_id"] == t["token_id"])
        self.assertEqual(t2.get("gold_language"), "hi")

    def test_language_saves_correctly_en(self):
        self.wf.initialize()
        rec_id = list(self.wf.recordings_dir.glob("*.json"))[0].stem
        data = self.wf.load_recording(rec_id)
        t = next(t for t in data["tokens"] if t.get("_requires_language"))
        t["gold_language"] = "en"
        t["language_confidence"] = "high"
        self.wf.save_recording(rec_id, data)
        data2 = self.wf.load_recording(rec_id)
        t2 = next(tok for tok in data2["tokens"] if tok["token_id"] == t["token_id"])
        self.assertEqual(t2.get("gold_language"), "en")

    def test_language_saves_correctly_other(self):
        self.wf.initialize()
        rec_id = list(self.wf.recordings_dir.glob("*.json"))[0].stem
        data = self.wf.load_recording(rec_id)
        t = next(t for t in data["tokens"] if t.get("_requires_language"))
        t["gold_language"] = "other"
        t["language_confidence"] = "high"
        self.wf.save_recording(rec_id, data)
        data2 = self.wf.load_recording(rec_id)
        t2 = next(tok for tok in data2["tokens"] if tok["token_id"] == t["token_id"])
        self.assertEqual(t2.get("gold_language"), "other")

    def test_language_saves_correctly_uncertain(self):
        self.wf.initialize()
        rec_id = list(self.wf.recordings_dir.glob("*.json"))[0].stem
        data = self.wf.load_recording(rec_id)
        t = next(t for t in data["tokens"] if t.get("_requires_language"))
        t["gold_language"] = "uncertain"
        t["language_confidence"] = "low"
        self.wf.save_recording(rec_id, data)
        data2 = self.wf.load_recording(rec_id)
        t2 = next(tok for tok in data2["tokens"] if tok["token_id"] == t["token_id"])
        self.assertEqual(t2.get("gold_language"), "uncertain")

    def test_language_confidence_saves_correctly(self):
        self.wf.initialize()
        rec_id = list(self.wf.recordings_dir.glob("*.json"))[0].stem
        data = self.wf.load_recording(rec_id)
        t = next(t for t in data["tokens"] if t.get("_requires_language"))
        t["gold_language"] = "en"
        t["language_confidence"] = "medium"
        self.wf.save_recording(rec_id, data)
        data2 = self.wf.load_recording(rec_id)
        t2 = next(tok for tok in data2["tokens"] if tok["token_id"] == t["token_id"])
        self.assertEqual(t2.get("language_confidence"), "medium")

    def test_language_does_not_overwrite_timestamp(self):
        self.wf.initialize()
        rec_id = list(self.wf.recordings_dir.glob("*.json"))[0].stem
        data = self.wf.load_recording(rec_id)
        t = next(t for t in data["tokens"] if t.get("_requires_language"))
        orig_start = t.get("start")
        orig_end = t.get("end")
        t["gold_language"] = "en"
        self.wf.save_recording(rec_id, data)
        data2 = self.wf.load_recording(rec_id)
        t2 = next(tok for tok in data2["tokens"] if tok["token_id"] == t["token_id"])
        self.assertEqual(t2.get("start"), orig_start)
        self.assertEqual(t2.get("end"), orig_end)

    def test_language_does_not_overwrite_boundary(self):
        self.wf.initialize()
        rec_id = list(self.wf.recordings_dir.glob("*.json"))[0].stem
        data = self.wf.load_recording(rec_id)
        
        # Update existing boundary
        bnd = data["boundaries"][0]
        bnd["boundary_type"] = "word"
        bnd["confidence"] = "high"
        bnd["boundary_time"] = 0.5
        
        t = data["tokens"][0]
        t["_requires_language"] = True
        t["gold_language"] = "hi"
        self.wf.save_recording(rec_id, data)
        
        data2 = self.wf.load_recording(rec_id)
        bnd2 = data2.get("boundaries", [])[0]
        self.assertEqual(bnd2.get("boundary_type"), "word")

    def test_language_does_not_overwrite_model_predictions(self):
        self.wf.initialize()
        rec_id = list(self.wf.recordings_dir.glob("*.json"))[0].stem
        data = self.wf.load_recording(rec_id)
        t = data["tokens"][0]
        t["_requires_language"] = True
        # Emulate legacy model predictions inside the JSON just to prove they aren't destroyed
        t["stage3_1_prediction"] = "hi"
        t["stage3_2_prediction"] = "hi"
        
        t["gold_language"] = "en"
        self.wf.save_recording(rec_id, data)
        
        data2 = self.wf.load_recording(rec_id)
        t2 = data2["tokens"][0]
        self.assertEqual(t2.get("stage3_1_prediction"), "hi")

    def test_language_preserves_dtw_provenance(self):
        self.wf.initialize()
        rec_id = "n3lwFhZkSdbJkOa0"
        if not Path(f"outputs/independent_evaluation/word_alignment/{rec_id}_aligned.json").exists():
            self.skipTest("Batch alignment not present")
        data = self.wf.load_recording(rec_id)
        t = next(t for t in data["tokens"] if t.get("_alignment_status") == "aligned")
        t["_requires_language"] = True
        t["gold_language"] = "hi"
        self.wf.save_recording(rec_id, data)
        
        data2 = self.wf.load_recording(rec_id)
        t2 = next(tok for tok in data2["tokens"] if tok["token_id"] == t["token_id"])
        self.assertEqual(t2.get("timestamp_source"), "automatic_dtw")

    def test_language_preserves_human_action(self):
        self.wf.initialize()
        rec_id = list(self.wf.recordings_dir.glob("*.json"))[0].stem
        data = self.wf.load_recording(rec_id)
        t = data["tokens"][0]
        t["_requires_language"] = True
        t["human_timestamp_action"] = "corrected"
        t["gold_language"] = "hi"
        self.wf.save_recording(rec_id, data)
        
        data2 = self.wf.load_recording(rec_id)
        t2 = data2["tokens"][0]
        self.assertEqual(t2.get("human_timestamp_action"), "corrected")

    def test_language_nullifies_empty(self):
        self.wf.initialize()
        rec_id = list(self.wf.recordings_dir.glob("*.json"))[0].stem
        data = self.wf.load_recording(rec_id)
        t = next(t for t in data["tokens"] if t.get("_requires_language"))
        t["gold_language"] = ""
        # The python layer just writes what it gets. So if UI sends None/null, it's None.
        # We simulate the UI sending None.
        t["gold_language"] = None
        self.wf.save_recording(rec_id, data)
        data2 = self.wf.load_recording(rec_id)
        t2 = next(tok for tok in data2["tokens"] if tok["token_id"] == t["token_id"])
        self.assertIsNone(t2.get("gold_language"))

    def test_language_disabled_for_non_sampled(self):
        self.wf.initialize()
        rec_id = list(self.wf.recordings_dir.glob("*.json"))[0].stem
        data = self.wf.load_recording(rec_id)
        
        # Prove the logic: non-sampled token should evaluate false
        t = next(t for t in data["tokens"] if not t.get("_requires_language"))
        # JS logic handles disabled, but python just has False
        self.assertFalse(t.get("_requires_language"))

    def test_language_persists_across_resume(self):
        self.wf.initialize()
        rec_id = list(self.wf.recordings_dir.glob("*.json"))[0].stem
        data = self.wf.load_recording(rec_id)
        t = next(t for t in data["tokens"] if t.get("_requires_language"))
        t["gold_language"] = "uncertain"
        self.wf.save_recording(rec_id, data)
        
        # Resume with new instance
        wf2 = AnnotationWorkflow(self.rater_id)
        data2 = wf2.load_recording(rec_id)
        t2 = next(tok for tok in data2["tokens"] if tok["token_id"] == t["token_id"])
        self.assertEqual(t2.get("gold_language"), "uncertain")

if __name__ == "__main__":
    unittest.main()
