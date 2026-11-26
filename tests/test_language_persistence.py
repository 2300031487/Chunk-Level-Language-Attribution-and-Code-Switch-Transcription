import unittest
import json
from src.independent_annotation_workflow import AnnotationWorkflow

import shutil

class TestLanguagePersistence(unittest.TestCase):
    def setUp(self):
        self.wf = AnnotationWorkflow("rater_test_lang")
        if self.wf.base_dir.exists():
            shutil.rmtree(self.wf.base_dir, ignore_errors=True)
        self.wf.initialize()
        self.rec_id = list(self.wf.recordings_dir.glob("*.json"))[0].stem

    def tearDown(self):
        if self.wf.base_dir.exists():
            shutil.rmtree(self.wf.base_dir, ignore_errors=True)
        
    def test_save_language(self):
        data = self.wf.load_recording(self.rec_id)
        # Find token that requires language
        t = next(t for t in data["tokens"] if t.get("_requires_language"))
        t["gold_language"] = "hi"
        t["language_confidence"] = "high"
        self.wf.save_recording(self.rec_id, data)
        
        data2 = self.wf.load_recording(self.rec_id)
        t2 = next(tok for tok in data2["tokens"] if tok["token_id"] == t["token_id"])
        self.assertEqual(t2.get("gold_language"), "hi")

if __name__ == '__main__':
    unittest.main()
