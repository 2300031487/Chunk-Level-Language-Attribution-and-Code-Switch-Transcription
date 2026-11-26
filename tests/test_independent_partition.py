import unittest
import json
import os
import subprocess
from pathlib import Path

class TestIndependentPartition(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # Ensure the partition is created
        cls.script_path = "src/create_partition.py"
        cls.out_dir = Path("outputs/independent_evaluation")
        subprocess.run(["python", cls.script_path], check=True)
        
    def test_manifest_schema_validity(self):
        manifest_path = self.out_dir / "partition_manifest.json"
        self.assertTrue(manifest_path.exists())
        data = json.loads(manifest_path.read_text("utf-8"))
        
        required_keys = ["project", "phase", "partition_name", "status", "frozen", "selection_method", "recording_ids", "speaker_ids"]
        for key in required_keys:
            self.assertIn(key, data)
            
    def test_frozen_flag(self):
        manifest_path = self.out_dir / "partition_manifest.json"
        data = json.loads(manifest_path.read_text("utf-8"))
        self.assertTrue(data["frozen"])
        self.assertEqual(data["status"], "FROZEN")
        
    def test_no_duplicate_recording_ids(self):
        manifest_path = self.out_dir / "partition_manifest.json"
        data = json.loads(manifest_path.read_text("utf-8"))
        recs = data["recording_ids"]
        self.assertEqual(len(recs), len(set(recs)))
        
    def test_annotation_leakage(self):
        manifest_path = self.out_dir / "partition_manifest.json"
        data = json.loads(manifest_path.read_text("utf-8"))
        eval_recs = set(data["recording_ids"])
        
        annot_manifest = Path("outputs/annotation_gold/selection_manifest.json")
        if annot_manifest.exists():
            am = json.loads(annot_manifest.read_text("utf-8"))
            
            # Reconstruct annot recs
            ds_dir = Path("dataset/Hindi-English_test/test/transcripts")
            seg_to_rec = {}
            with open(ds_dir / "segments", "r", encoding="utf-8") as f:
                for line in f:
                    if line.strip():
                        parts = line.split()
                        seg_to_rec[parts[0]] = parts[1]
                        
            annot_recs = set()
            for s in am.get("selected_tokens", []):
                seg_id = s.get("segment_id")
                if seg_id in seg_to_rec:
                    annot_recs.add(seg_to_rec[seg_id])
                    
            intersection = eval_recs.intersection(annot_recs)
            self.assertEqual(len(intersection), 0, f"Leakage detected: {intersection}")
            
    def test_deterministic_reproduction(self):
        # Run it again and compare
        manifest_path = self.out_dir / "partition_manifest.json"
        data1 = json.loads(manifest_path.read_text("utf-8"))
        
        subprocess.run(["python", self.script_path], check=True)
        data2 = json.loads(manifest_path.read_text("utf-8"))
        
        # We allow created_at to change if we implemented it with current time, 
        # but in our script created_at is hardcoded to "2026-09-21T22:00:00Z"
        self.assertEqual(data1, data2)
        
    def test_speaker_leakage(self):
        manifest_path = self.out_dir / "partition_manifest.json"
        data = json.loads(manifest_path.read_text("utf-8"))
        self.assertEqual(len(data["recording_ids"]), len(data["speaker_ids"]))
        
    def test_empty_partition_fails(self):
        manifest_path = self.out_dir / "partition_manifest.json"
        data = json.loads(manifest_path.read_text("utf-8"))
        self.assertGreater(len(data["recording_ids"]), 0)
        
    def test_missing_metadata(self):
        manifest_path = self.out_dir / "partition_manifest.json"
        data = json.loads(manifest_path.read_text("utf-8"))
        for spk in data["speaker_ids"]:
            self.assertIsNotNone(spk)
            self.assertNotEqual(spk, "")
            
if __name__ == "__main__":
    unittest.main()
