from __future__ import annotations

import inspect
import json
import unittest

import numpy as np

from src.audio_loader import AudioMetadata
from src.output_writer import format_transcript_text
from src.transcriber import (
    TranscriptionConfig,
    _deduplicate_segments,
    normalize_whisper_result,
)


def _metadata() -> AudioMetadata:
    return AudioMetadata(
        audio_file="dataset/example.wav",
        original_duration=2.0,
        processed_duration=2.0,
        original_sample_rate=44100,
        sample_rate=16000,
        original_channels=2,
        channels=1,
        start_time=0.0,
        max_duration=None,
    )


class TranscriberTests(unittest.TestCase):
    def test_normalize_whisper_result_preserves_structure_and_raw_output(self) -> None:
        raw_result = {
            "text": " Hello everyone ",
            "language": "en",
            "segments": [
                {
                    "id": 0,
                    "start": np.float32(0.0),
                    "end": np.float32(2.0),
                    "text": " Hello everyone ",
                    "words": [
                        {"word": " Hello", "start": 0.0, "end": 0.8, "probability": np.float32(0.95)},
                        {"word": " everyone", "start": 0.8, "end": 2.0},
                    ],
                }
            ],
        }

        result = normalize_whisper_result(raw_result, _metadata(), TranscriptionConfig(model_name="base"))

        self.assertEqual(result["metadata"]["model"], "base")
        self.assertEqual(result["metadata"]["detected_language"], "en")
        self.assertEqual(result["text"], "Hello everyone")
        self.assertEqual(result["segments"][0]["start"], 0.0)
        self.assertEqual(result["segments"][0]["end"], 2.0)
        self.assertEqual(result["segments"][0]["words"][0]["word"], "Hello")
        self.assertAlmostEqual(result["segments"][0]["words"][0]["probability"], 0.95, places=6)
        self.assertAlmostEqual(result["raw"]["segments"][0]["words"][0]["probability"], 0.95, places=6)

    def test_timestamps_are_valid_and_json_serializable(self) -> None:
        raw_result = {
            "text": "Test",
            "segments": [{"id": 0, "start": 0.0, "end": 1.25, "text": "Test"}],
        }

        result = normalize_whisper_result(raw_result, _metadata(), TranscriptionConfig())

        self.assertLessEqual(result["segments"][0]["start"], result["segments"][0]["end"])
        json.dumps(result)

    def test_human_readable_text_format(self) -> None:
        result = {
            "segments": [
                {"start": 0.0, "end": 2.5, "text": "Hello everyone"},
                {"start": 2.5, "end": 5.2, "text": "A second line"},
            ]
        }

        text = format_transcript_text(result)

        self.assertIn("[00:00.000 --> 00:02.500]", text)
        self.assertIn("[00:02.500 --> 00:05.200]", text)
        self.assertIn("Hello everyone", text)


# ─── Regression tests: ASR repetition-loop collapse fix ───────────────────────


class TestRepetitionLoopFix(unittest.TestCase):
    """Regression tests for the DEGRADED_COLLAPSE caused by Whisper's
    condition_on_previous_text=True default (cross-segment repetition
    feedback loop).
    """

    # ── 1. Config defaults ────────────────────────────────────────────────────

    def test_condition_on_previous_text_defaults_to_false(self) -> None:
        """condition_on_previous_text MUST be False.

        Whisper's default is True. When True, every segment's decoded tokens
        are fed back as the prompt for the next segment. One bad collapse
        poisons every subsequent segment, producing hundreds of repeated tokens.
        """
        cfg = TranscriptionConfig()
        self.assertFalse(
            cfg.condition_on_previous_text,
            "condition_on_previous_text must default to False to prevent feedback loops.",
        )

    def test_compression_ratio_threshold_is_set(self) -> None:
        """compression_ratio_threshold must be present to enable intra-segment fallback."""
        cfg = TranscriptionConfig()
        self.assertIsNotNone(cfg.compression_ratio_threshold)
        self.assertGreater(cfg.compression_ratio_threshold, 0.0)

    def test_config_serialises_condition_flag(self) -> None:
        """to_dict() must expose condition_on_previous_text so callers can inspect it."""
        cfg = TranscriptionConfig()
        d = cfg.to_dict()
        self.assertIn("condition_on_previous_text", d)
        self.assertFalse(d["condition_on_previous_text"])

    # ── 2. _deduplicate_segments helper ──────────────────────────────────────

    def _make_segment(self, words: list[str]) -> dict:
        return {
            "id": 0,
            "start": 0.0,
            "end": float(len(words)),
            "text": " ".join(words),
            "words": [
                {"word": w, "start": float(i), "end": float(i + 1)}
                for i, w in enumerate(words)
            ],
        }

    def test_deduplication_removes_consecutive_repeats(self) -> None:
        """Consecutive identical tokens like ['भी','भी','भी'] must be collapsed."""
        seg = self._make_segment(["भी", "भी", "भी", "और", "भी"])
        cleaned = _deduplicate_segments([seg])
        words = [w["word"] for w in cleaned[0]["words"]]
        # Only the first 'भी' and the second (non-consecutive) 'भी' survive
        self.assertEqual(words, ["भी", "और", "भी"])

    def test_deduplication_leaves_non_consecutive_repeats(self) -> None:
        """Non-consecutive repeats (natural speech like 'बहुत बहुत') are preserved."""
        seg = self._make_segment(["बहुत", "बहुत", "अच्छा"])
        cleaned = _deduplicate_segments([seg])
        words = [w["word"] for w in cleaned[0]["words"]]
        # 'बहुत' appears twice consecutively → collapse to one
        self.assertEqual(words, ["बहुत", "अच्छा"])

    def test_deduplication_handles_mixed_hindi_english(self) -> None:
        """Mixed-script repetition collapses ('पाश','पाश','पाश','is','is') → 2 words."""
        seg = self._make_segment(["पाश", "पाश", "पाश", "is", "is", "good"])
        cleaned = _deduplicate_segments([seg])
        words = [w["word"] for w in cleaned[0]["words"]]
        self.assertEqual(words, ["पाश", "is", "good"])

    def test_deduplication_is_case_insensitive(self) -> None:
        """'The' and 'the' are considered the same token."""
        seg = self._make_segment(["The", "the", "THE", "end"])
        cleaned = _deduplicate_segments([seg])
        words = [w["word"] for w in cleaned[0]["words"]]
        self.assertEqual(words, ["The", "end"])

    def test_deduplication_handles_empty_segment(self) -> None:
        """Empty word list must not crash."""
        seg = {"id": 0, "start": 0.0, "end": 1.0, "text": "", "words": []}
        cleaned = _deduplicate_segments([seg])
        self.assertEqual(cleaned[0]["words"], [])

    def test_deduplication_handles_no_collapse(self) -> None:
        """A clean segment must be returned unchanged."""
        words = ["c", "में", "typedef", "and", "union"]
        seg = self._make_segment(words)
        cleaned = _deduplicate_segments([seg])
        result_words = [w["word"] for w in cleaned[0]["words"]]
        self.assertEqual(result_words, words)

    def test_deduplication_preserves_timestamps(self) -> None:
        """The surviving words must keep their original timestamps."""
        seg = self._make_segment(["hello", "hello", "world"])
        cleaned = _deduplicate_segments([seg])
        surviving = cleaned[0]["words"]
        # "hello" (index 0, start=0.0) and "world" (index 2, start=2.0) survive
        self.assertAlmostEqual(surviving[0]["start"], 0.0)
        self.assertAlmostEqual(surviving[1]["start"], 2.0)

    def test_deduplication_rebuilds_text(self) -> None:
        """The segment text field is rebuilt from surviving words."""
        seg = self._make_segment(["भी", "भी", "और"])
        cleaned = _deduplicate_segments([seg])
        self.assertIn("भी", cleaned[0]["text"])
        self.assertIn("और", cleaned[0]["text"])
        # Should not contain three copies of भी
        self.assertNotIn("भी भी भी", cleaned[0]["text"])

    # ── 3. Options dict correctness ───────────────────────────────────────────

    def test_transcribe_options_include_condition_flag(self) -> None:
        """The options dict built inside WhisperTranscriber.transcribe() must
        include condition_on_previous_text=False.

        We test this by monkeypatching model.transcribe to capture kwargs.
        """
        from unittest.mock import MagicMock, patch
        from src.transcriber import WhisperTranscriber

        cfg = TranscriptionConfig(model_name="base")
        transcriber = WhisperTranscriber(cfg)

        # Build a fake model whose transcribe() records its kwargs
        fake_model = MagicMock()
        fake_model.transcribe.return_value = {
            "text": "test",
            "language": "en",
            "segments": [],
        }
        # Fake transcribe signature that accepts the relevant kwargs
        import inspect
        fake_sig = inspect.signature(lambda audio, task, temperature, fp16,
                                      condition_on_previous_text,
                                      compression_ratio_threshold,
                                      word_timestamps: None)
        fake_model.transcribe.__signature__ = fake_sig
        transcriber._model = fake_model

        dummy_audio = np.zeros(16000, dtype=np.float32)
        transcriber.transcribe(dummy_audio, _metadata())

        _, kwargs = fake_model.transcribe.call_args
        self.assertIn("condition_on_previous_text", kwargs)
        self.assertFalse(kwargs["condition_on_previous_text"],
                         "condition_on_previous_text must be False in the call to model.transcribe()")
        self.assertIn("compression_ratio_threshold", kwargs)

    def test_temperature_fallback_sequence_defaults_to_tuple(self) -> None:
        """temperature must default to a tuple of fallback temperatures."""
        cfg = TranscriptionConfig()
        self.assertIsInstance(cfg.temperature, tuple)
        self.assertEqual(cfg.temperature, (0.0, 0.2, 0.4, 0.6, 0.8, 1.0))

    def test_beam_size_defaults_to_5(self) -> None:
        """beam_size must default to 5."""
        cfg = TranscriptionConfig()
        self.assertEqual(cfg.beam_size, 5)

    def test_to_dict_serializes_temperature_as_list(self) -> None:
        """to_dict() must serialize tuple temperature to JSON-serializable list."""
        cfg = TranscriptionConfig()
        d = cfg.to_dict()
        self.assertIsInstance(d["temperature"], list)
        self.assertEqual(d["temperature"], [0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
        self.assertEqual(d["beam_size"], 5)

    def test_transcribe_passes_beam_size_with_tuple_temperature(self) -> None:
        """When temperature is a tuple, beam_size=5 is passed for the initial t=0 decode."""
        from unittest.mock import MagicMock
        from src.transcriber import WhisperTranscriber

        cfg = TranscriptionConfig(model_name="base", temperature=(0.0, 0.2), beam_size=5)
        transcriber = WhisperTranscriber(cfg)

        fake_model = MagicMock()
        fake_model.transcribe.return_value = {"text": "", "language": "en", "segments": []}
        fake_model.transcribe.__signature__ = inspect.signature(
            lambda audio, task, temperature, fp16, condition_on_previous_text,
                   compression_ratio_threshold, beam_size=None, word_timestamps=False: None
        )
        transcriber._model = fake_model

        dummy_audio = np.zeros(16000, dtype=np.float32)
        transcriber.transcribe(dummy_audio, _metadata())

        _, kwargs = fake_model.transcribe.call_args
        self.assertEqual(kwargs.get("beam_size"), 5)
        self.assertEqual(kwargs.get("temperature"), (0.0, 0.2))

    def test_transcribe_omits_beam_size_for_nonzero_scalar_temperature(self) -> None:
        """When temperature is scalar > 0, beam_size is omitted to follow Whisper API rules."""
        from unittest.mock import MagicMock
        from src.transcriber import WhisperTranscriber

        cfg = TranscriptionConfig(model_name="base", temperature=0.7, beam_size=5)
        transcriber = WhisperTranscriber(cfg)

        fake_model = MagicMock()
        fake_model.transcribe.return_value = {"text": "", "language": "en", "segments": []}
        fake_model.transcribe.__signature__ = inspect.signature(
            lambda audio, task, temperature, fp16, condition_on_previous_text,
                   compression_ratio_threshold, beam_size=None, word_timestamps=False: None
        )
        transcriber._model = fake_model

        dummy_audio = np.zeros(16000, dtype=np.float32)
        transcriber.transcribe(dummy_audio, _metadata())

        _, kwargs = fake_model.transcribe.call_args
        self.assertNotIn("beam_size", kwargs)
        self.assertEqual(kwargs.get("temperature"), 0.7)


if __name__ == "__main__":
    unittest.main()


