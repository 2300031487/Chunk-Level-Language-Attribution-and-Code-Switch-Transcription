import unittest
import io
from pathlib import Path
from fastapi.testclient import TestClient
from src.api import app, SUPPORTED_EXTENSIONS

class TestApiServer(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.client = TestClient(app)

    def test_health_endpoint(self):
        resp = self.client.get("/api/health")
        self.assertEqual(resp.status_code, 200)
        data = resp.json()
        self.assertEqual(data.get("status"), "ok")
        self.assertIn(".wav", data.get("supported_formats", []))
        self.assertIn(".mp3", data.get("supported_formats", []))

    def test_list_samples_endpoint(self):
        resp = self.client.get("/api/samples")
        self.assertEqual(resp.status_code, 200)
        data = resp.json()
        self.assertIn("samples", data)
        self.assertGreater(data.get("count", 0), 0)
        first = data["samples"][0]
        self.assertTrue(first["filename"].endswith(".wav"))
        self.assertGreater(first["duration_seconds"], 0)

    def test_upload_invalid_format(self):
        fake_txt = io.BytesIO(b"This is not audio.")
        resp = self.client.post(
            "/api/analyze",
            files={"file": ("test.txt", fake_txt, "text/plain")}
        )
        self.assertEqual(resp.status_code, 400)
        self.assertIn("Unsupported file format", resp.json().get("detail", ""))

    def test_upload_empty_file(self):
        empty_wav = io.BytesIO(b"")
        resp = self.client.post(
            "/api/analyze",
            files={"file": ("empty.wav", empty_wav, "audio/wav")}
        )
        self.assertEqual(resp.status_code, 400)
        self.assertIn("empty", resp.json().get("detail", "").lower())

    def test_analyze_sample_not_found(self):
        resp = self.client.post("/api/analyze-sample?filename=nonexistent_audio_xyz.wav")
        self.assertEqual(resp.status_code, 404)
        self.assertIn("not found", resp.json().get("detail", "").lower())

if __name__ == "__main__":
    unittest.main()
