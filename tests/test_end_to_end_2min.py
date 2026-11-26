import unittest
import time
from pathlib import Path
from src.api import run_pipeline_on_audio

class TestEndToEnd2MinAudio(unittest.TestCase):
    def test_2_to_3_minute_code_switched_audio(self):
        audio_path = Path("dataset/Hindi-English_test/test/n3lwFhZkSdbJkOa0.wav")
        if not audio_path.exists():
            self.skipTest("Sample audio file does not exist")

        print("\n--- Running 2.5-Minute End-to-End Audio Pipeline Verification ---")
        start = time.perf_counter()
        # Process 150 seconds (2.5 minutes)
        res = run_pipeline_on_audio(audio_path, max_duration=150.0)
        elapsed = time.perf_counter() - start

        print(f"Processed 150.0s (2.5 min) in {elapsed:.2f}s")
        print(f"Status: {res['status']}, Pipeline Status: {res['pipeline_status']}")
        print(f"Total Words: {len(res['words'])}")
        print(f"Total Chunks: {len(res['chunks'])}")
        print(f"Total Boundaries: {len(res['boundaries'])}")

        # 1. Recording is processed completely
        self.assertEqual(res["status"], "success")
        self.assertAlmostEqual(res["metadata"]["duration"], 150.0, delta=1.0)
        self.assertGreater(len(res["words"]), 50)

        # 2. Word timestamps and language labels come from real pipeline output
        hi_words = [w for w in res["words"] if w["smoothed_language"] == "hi"]
        en_words = [w for w in res["words"] if w["smoothed_language"] == "en"]
        print(f"Detected {len(hi_words)} Hindi words and {len(en_words)} English words.")
        self.assertGreater(len(hi_words), 0, "Expected Hindi words in code-switched audio")
        self.assertGreater(len(en_words), 0, "Expected English words in code-switched audio")

        for w in res["words"]:
            self.assertIn("word", w)
            self.assertIn("smoothed_language", w)
            self.assertIn("calibrated_confidence", w)
            if w.get("start") is not None and w.get("end") is not None:
                self.assertLessEqual(w["start"], w["end"])

        # 3. Switches are derived from adjacent word labels and their timestamps
        print(f"Detected {len(res['boundaries'])} code-switch boundaries.")
        if len(res["boundaries"]) > 0:
            for b in res["boundaries"]:
                self.assertIn(b["from_language"], ["hi", "en"])
                self.assertIn(b["to_language"], ["hi", "en"])
                self.assertNotEqual(b["from_language"], b["to_language"])
                self.assertIsNotNone(b["boundary_time"])
                self.assertIn("left_word", b)
                self.assertIn("right_word", b)

            b0 = res["boundaries"][0]
            print(f"Sample boundary: {b0['from_language']} -> {b0['to_language']} at {b0['boundary_time']}s between '{b0['left_word'].encode('ascii', 'backslashreplace').decode('ascii')}' and '{b0['right_word'].encode('ascii', 'backslashreplace').decode('ascii')}'")

        # 4. Failed alignments remain explicitly unavailable
        for w in res["words"]:
            if w.get("_alignment_status") == "failed":
                self.assertIsNone(w.get("start"))
                self.assertIsNone(w.get("end"))

        print("--- 2.5-Minute Audio Pipeline Verification Succeeded! ---\n")

if __name__ == "__main__":
    unittest.main()
