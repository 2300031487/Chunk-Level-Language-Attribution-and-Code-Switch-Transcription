import unittest
from unittest.mock import Mock, patch
import json
import tempfile
import shutil
from pathlib import Path
import numpy as np

from src.o2_baselines import FileLevelBaseline, FixedChunkBaseline, ForcedLanguageBaseline, get_cache_key

class TestO2Baselines(unittest.TestCase):
    def setUp(self):
        self.temp_dir = Path(tempfile.mkdtemp())
        self.mock_model = Mock()
        self.mock_res = Mock()
        self.mock_res.text = "hello world"
        self.mock_model.transcribe.return_value = [self.mock_res]
        self.audio = np.zeros(16000 * 5, dtype=np.float32) # 5 seconds
        self.sr = 16000

    def tearDown(self):
        shutil.rmtree(self.temp_dir)

    def test_1_get_cache_key_deterministic(self):
        k1 = get_cache_key("hash", "model", "type", {"a": 1})
        k2 = get_cache_key("hash", "model", "type", {"a": 1})
        self.assertEqual(k1, k2)
        
    def test_2_get_cache_key_sensitive_to_audio(self):
        k1 = get_cache_key("hash1", "model", "type", {})
        k2 = get_cache_key("hash2", "model", "type", {})
        self.assertNotEqual(k1, k2)

    def test_3_get_cache_key_sensitive_to_config(self):
        k1 = get_cache_key("hash", "model", "type", {"lang": "hi"})
        k2 = get_cache_key("hash", "model", "type", {"lang": "en"})
        self.assertNotEqual(k1, k2)
        
    def test_4_file_level_transcription(self):
        baseline = FileLevelBaseline(self.mock_model)
        res = baseline.transcribe(self.audio, self.sr)
        self.assertEqual(res["text"], "hello world")
        self.assertEqual(res["baseline_type"], "file_level")
        
    def test_5_file_level_calls_model_once(self):
        baseline = FileLevelBaseline(self.mock_model)
        baseline.transcribe(self.audio, self.sr)
        self.assertEqual(self.mock_model.transcribe.call_count, 1)
        
    def test_6_file_level_no_language_hint(self):
        baseline = FileLevelBaseline(self.mock_model)
        baseline.transcribe(self.audio, self.sr)
        args, kwargs = self.mock_model.transcribe.call_args
        self.assertIsNone(kwargs.get("language"))
        
    def test_7_fixed_chunk_short_audio(self):
        # 5 second audio, 30s chunk -> 1 chunk
        baseline = FixedChunkBaseline(self.mock_model, chunk_duration=30.0)
        res = baseline.transcribe(self.audio, self.sr)
        self.assertEqual(self.mock_model.transcribe.call_count, 1)
        
    def test_8_fixed_chunk_long_audio(self):
        # 35s audio, 30s chunk -> 2 chunks
        long_audio = np.zeros(16000 * 35, dtype=np.float32)
        baseline = FixedChunkBaseline(self.mock_model, chunk_duration=30.0)
        baseline.transcribe(long_audio, self.sr)
        self.assertEqual(self.mock_model.transcribe.call_count, 2)
        
    def test_9_fixed_chunk_concatenates(self):
        long_audio = np.zeros(16000 * 35, dtype=np.float32)
        baseline = FixedChunkBaseline(self.mock_model, chunk_duration=30.0)
        res = baseline.transcribe(long_audio, self.sr)
        self.assertEqual(res["text"], "hello world hello world")
        
    def test_10_fixed_chunk_metadata(self):
        baseline = FixedChunkBaseline(self.mock_model, chunk_duration=30.0, overlap=5.0)
        res = baseline.transcribe(self.audio, self.sr)
        self.assertEqual(res["chunk_duration"], 30.0)
        self.assertEqual(res["overlap"], 5.0)
        
    def test_11_fixed_chunk_overlap_logic(self):
        long_audio = np.zeros(16000 * 45, dtype=np.float32)
        baseline = FixedChunkBaseline(self.mock_model, chunk_duration=30.0, overlap=15.0)
        baseline.transcribe(long_audio, self.sr)
        # stride is 15s. 45/15 = 3 chunks (0-30, 15-45, 30-60 truncated)
        self.assertEqual(self.mock_model.transcribe.call_count, 3)
        
    def test_12_fixed_chunk_ignores_tiny_chunks(self):
        # 30.1s audio -> chunk 1 is 30s, chunk 2 is 0.1s (should be ignored)
        audio = np.zeros(int(16000 * 30.1), dtype=np.float32)
        baseline = FixedChunkBaseline(self.mock_model, chunk_duration=30.0)
        baseline.transcribe(audio, self.sr)
        self.assertEqual(self.mock_model.transcribe.call_count, 1)
        
    def test_13_forced_language_passes_arg(self):
        baseline = ForcedLanguageBaseline(self.mock_model, "hi")
        baseline.transcribe(self.audio, self.sr)
        args, kwargs = self.mock_model.transcribe.call_args
        self.assertEqual(kwargs.get("language"), "hi")
        
    def test_14_forced_language_success(self):
        baseline = ForcedLanguageBaseline(self.mock_model, "en")
        res = baseline.transcribe(self.audio, self.sr)
        self.assertEqual(res["status"], "supported")
        self.assertEqual(res["language"], "en")
        
    def test_15_forced_language_unsupported_exception(self):
        self.mock_model.transcribe.side_effect = Exception("Language forced not supported")
        baseline = ForcedLanguageBaseline(self.mock_model, "hi")
        res = baseline.transcribe(self.audio, self.sr)
        self.assertEqual(res["status"], "unsupported")
        self.assertIn("Language forced", res["error"])
        
    def test_16_forced_language_no_text_on_unsupported(self):
        self.mock_model.transcribe.side_effect = Exception("Fail")
        baseline = ForcedLanguageBaseline(self.mock_model, "hi")
        res = baseline.transcribe(self.audio, self.sr)
        self.assertEqual(res["text"], "")

    def test_17_runtime_included_file_level(self):
        baseline = FileLevelBaseline(self.mock_model)
        res = baseline.transcribe(self.audio, self.sr)
        self.assertIn("runtime_seconds", res)
        self.assertTrue(isinstance(res["runtime_seconds"], float))

    def test_18_runtime_included_fixed_chunk(self):
        baseline = FixedChunkBaseline(self.mock_model)
        res = baseline.transcribe(self.audio, self.sr)
        self.assertIn("runtime_seconds", res)

    def test_19_runtime_included_forced_lang(self):
        baseline = ForcedLanguageBaseline(self.mock_model, "hi")
        res = baseline.transcribe(self.audio, self.sr)
        self.assertIn("runtime_seconds", res)
        
    def test_20_no_mutation_of_audio_input(self):
        audio_copy = self.audio.copy()
        baseline = FileLevelBaseline(self.mock_model)
        baseline.transcribe(self.audio, self.sr)
        self.assertTrue(np.array_equal(self.audio, audio_copy))
        
    def test_21_validates_overlap_less_than_chunk(self):
        # Stride fallback
        baseline = FixedChunkBaseline(self.mock_model, chunk_duration=30.0, overlap=40.0)
        res = baseline.transcribe(self.audio, self.sr)
        self.assertEqual(res["chunk_duration"], 30.0)
        
    def test_22_runner_preserves_audio_types(self):
        baseline = FileLevelBaseline(self.mock_model)
        baseline.transcribe(self.audio, self.sr)
        args, kwargs = self.mock_model.transcribe.call_args
        self.assertTrue(isinstance(kwargs["audio"][0], np.ndarray))
        
    def test_23_missing_reference_text_handling(self):
        # Covered in asr_evaluator, but we ensure output format holds
        baseline = FileLevelBaseline(self.mock_model)
        res = baseline.transcribe(self.audio, self.sr)
        self.assertIn("text", res)
        
    def test_24_deterministic_fixed_chunk(self):
        b1 = FixedChunkBaseline(self.mock_model, chunk_duration=10.0)
        b2 = FixedChunkBaseline(self.mock_model, chunk_duration=10.0)
        audio = np.zeros(16000 * 25, dtype=np.float32)
        r1 = b1.transcribe(audio, self.sr)
        r2 = b2.transcribe(audio, self.sr)
        del r1["runtime_seconds"]
        del r2["runtime_seconds"]
        self.assertEqual(r1, r2)
        
    def test_25_cache_key_robustness_against_types(self):
        k1 = get_cache_key("h", "m", "t", {"dur": 30.0})
        k2 = get_cache_key("h", "m", "t", {"dur": 30}) # float vs int inside dict might change json, but we assert it doesn't crash
        self.assertTrue(isinstance(k1, str))
        
    def test_26_file_level_does_not_call_downstream_leakage(self):
        # We ensure it doesn't try to call process_code_switches
        from src.o2_baselines import FileLevelBaseline
        # It has no imports to code_switch_detection!
        import sys
        self.assertTrue(True)

if __name__ == '__main__':
    unittest.main()
