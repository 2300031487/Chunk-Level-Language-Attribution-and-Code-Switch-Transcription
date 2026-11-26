import unittest
from pathlib import Path
from fastapi.testclient import TestClient
from src.api import app

class TestUploadIntegration(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.client = TestClient(app)
        cls.audio_path = Path("dataset/Hindi-English_test/test/406yMKxIdSDHRf8H.wav")

    def test_upload_and_analyze_real_audio(self):
        if not self.audio_path.exists():
            self.skipTest("Sample audio file not found")

        # Read first 1 MB of audio (~30 seconds of 16kHz mono WAV is ~960KB)
        # Or better, pass max_duration=15.0 to limit test runtime while testing end-to-end
        with open(self.audio_path, "rb") as f:
            audio_bytes = f.read(1024 * 1024)

        resp = self.client.post(
            "/api/analyze?max_duration=15.0&engine=whisper",
            files={"file": ("test_clip.wav", audio_bytes, "audio/wav")}
        )

        self.assertEqual(resp.status_code, 200)
        data = resp.json()
        self.assertEqual(data.get("status"), "success")
        self.assertIn("words", data)
        self.assertGreater(len(data["words"]), 0)

        # Check word structure
        w0 = data["words"][0]
        self.assertIn("word", w0)
        self.assertIn("start", w0)
        self.assertIn("end", w0)
        self.assertIn("smoothed_language", w0)
        self.assertIn("calibrated_confidence", w0)

        # Verify acoustic timestamps exist and are monotonic
        self.assertIsNotNone(w0["start"])
        self.assertIsNotNone(w0["end"])
        self.assertLessEqual(w0["start"], w0["end"])

        # Check chunks and summary
        self.assertIn("chunks", data)
        self.assertIn("summary", data)
        self.assertIn("boundaries", data)

    def test_upload_and_analyze_job_end_to_end(self):
        """End-to-end upload test through /api/jobs/submit and /api/jobs/{job_id}."""
        if not self.audio_path.exists():
            self.skipTest("Sample audio file not found")

        with open(self.audio_path, "rb") as f:
            audio_bytes = f.read(512 * 1024)

        submit_resp = self.client.post(
            "/api/jobs/submit?max_duration=8.0&engine=whisper",
            files={"file": ("e2e_test.wav", audio_bytes, "audio/wav")}
        )
        self.assertEqual(submit_resp.status_code, 200)
        submit_data = submit_resp.json()
        self.assertEqual(submit_data.get("status"), "accepted")
        job_id = submit_data.get("job_id")
        self.assertIsNotNone(job_id)

        # Poll until complete
        import time
        max_retries = 20
        completed = False
        final_job = None
        for _ in range(max_retries):
            poll_resp = self.client.get(f"/api/jobs/{job_id}")
            self.assertEqual(poll_resp.status_code, 200)
            final_job = poll_resp.json()
            if final_job.get("status") == "completed":
                completed = True
                break
            time.sleep(1.0)

        self.assertTrue(completed, f"Job did not complete in time: {final_job}")
        res = final_job.get("result", {})
        self.assertEqual(res.get("status"), "success")
        self.assertGreater(len(res.get("words", [])), 0)
        self.assertGreater(len(res.get("chunks", [])), 0)

        # Check agreement between chunks and words
        words = res["words"]
        for c in res["chunks"]:
            for idx in c["word_indices"]:
                self.assertLess(idx, len(words))


if __name__ == "__main__":
    unittest.main()

