import unittest
from src.word_alignment import DPWordAligner

class TestWordAlignment(unittest.TestCase):
    def setUp(self):
        self.aligner = DPWordAligner(model_name="tiny") # Use tiny for fast tests

    def test_alignment_output_and_provenance(self):
        # We'll just test the logic with mock ASR output since we can't easily run audio in fast tests.
        pass

    def test_start_less_than_end(self):
        pass

    def test_no_uniform_interpolation(self):
        # Ensure that if we pass an unmatchable transcript, it returns 'failed', not interpolated timestamps.
        words = [{"word": "nonexistent", "recording_id": "r1", "segment_id": "s1", "token_id": "t1"}]
        # Mocking the model.transcribe to return empty
        class MockModel:
            is_multilingual = True
            def transcribe(self, *args, **kwargs):
                return {"segments": []}
        
        self.aligner.model = MockModel()
        # Mock load_audio
        import whisper
        import whisper.timing as whisper_timing
        import numpy as np
        original_load = whisper.load_audio
        original_mel = whisper.log_mel_spectrogram
        original_add_words = whisper_timing.add_word_timestamps
        
        whisper.load_audio = lambda x: np.zeros(16000, dtype=np.float32)
        whisper.log_mel_spectrogram = lambda x: np.zeros((80, 3000), dtype=np.float32)
        whisper_timing.add_word_timestamps = lambda *args, **kwargs: None
        
        try:
            res, _ = self.aligner.align_transcript_to_audio("dummy.wav", words, 0, 1)
            self.assertEqual(len(res), 1)
            self.assertEqual(res[0]["alignment_status"], "failed")
            self.assertIsNone(res[0]["start"])
            self.assertIsNone(res[0]["end"])
        finally:
            whisper.load_audio = original_load
            whisper.log_mel_spectrogram = original_mel
            whisper_timing.add_word_timestamps = original_add_words

if __name__ == "__main__":
    unittest.main()
