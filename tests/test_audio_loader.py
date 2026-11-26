from __future__ import annotations

import math
import sys
import types
import unittest
import wave
from pathlib import Path
from unittest.mock import patch

import numpy as np

from src.audio_loader import WHISPER_SAMPLE_RATE, load_audio, probe_audio_metadata


def _write_wav(path: Path, *, sample_rate: int = 8000, channels: int = 2, seconds: float = 1.0) -> None:
    frames = int(sample_rate * seconds)
    silence = np.zeros((frames, channels), dtype=np.int16)
    with wave.open(str(path), "wb") as wav_file:
        wav_file.setnchannels(channels)
        wav_file.setsampwidth(2)
        wav_file.setframerate(sample_rate)
        wav_file.writeframes(silence.tobytes())


class AudioLoaderTests(unittest.TestCase):
    def test_probe_audio_metadata_for_wav(self) -> None:
        with self.subTest("wav metadata"):
            with TemporaryDirectoryPath() as tmp_path:
                audio_path = tmp_path / "sample.wav"
                _write_wav(audio_path, sample_rate=8000, channels=2, seconds=1.5)

                duration, sample_rate, channels = probe_audio_metadata(audio_path)

                self.assertTrue(math.isclose(duration, 1.5))
                self.assertEqual(sample_rate, 8000)
                self.assertEqual(channels, 2)

    def test_load_audio_resamples_to_whisper_rate_and_converts_to_mono(self) -> None:
        with TemporaryDirectoryPath() as tmp_path:
            audio_path = tmp_path / "sample.wav"
            _write_wav(audio_path)
            fake_audio = np.zeros(WHISPER_SAMPLE_RATE, dtype=np.float32)
            fake_whisper_audio = types.SimpleNamespace(load_audio=lambda path, sr: fake_audio)

            with patch.dict(sys.modules, {"whisper": types.SimpleNamespace(), "whisper.audio": fake_whisper_audio}):
                loaded = load_audio(audio_path)

            self.assertEqual(loaded.samples.dtype, np.float32)
            self.assertEqual(loaded.metadata.sample_rate, WHISPER_SAMPLE_RATE)
            self.assertEqual(loaded.metadata.channels, 1)
            self.assertEqual(loaded.metadata.original_sample_rate, 8000)
            self.assertEqual(loaded.metadata.original_channels, 2)
            self.assertEqual(loaded.metadata.processed_duration, 1.0)

    def test_load_audio_honors_start_time_and_max_duration(self) -> None:
        with TemporaryDirectoryPath() as tmp_path:
            audio_path = tmp_path / "sample.wav"
            _write_wav(audio_path, seconds=3.0)
            fake_audio = np.arange(WHISPER_SAMPLE_RATE * 3, dtype=np.float32)
            fake_whisper_audio = types.SimpleNamespace(load_audio=lambda path, sr: fake_audio)

            with patch.dict(sys.modules, {"whisper": types.SimpleNamespace(), "whisper.audio": fake_whisper_audio}):
                loaded = load_audio(audio_path, start_time=1.0, max_duration=0.5)

            self.assertEqual(len(loaded.samples), WHISPER_SAMPLE_RATE // 2)
            self.assertEqual(loaded.samples[0], WHISPER_SAMPLE_RATE)
            self.assertEqual(loaded.metadata.start_time, 1.0)
            self.assertEqual(loaded.metadata.max_duration, 0.5)
            self.assertEqual(loaded.metadata.processed_duration, 0.5)

    def test_load_audio_rejects_invalid_duration(self) -> None:
        with TemporaryDirectoryPath() as tmp_path:
            audio_path = tmp_path / "sample.wav"
            _write_wav(audio_path)

            with self.assertRaises(ValueError):
                load_audio(audio_path, max_duration=0)


class TemporaryDirectoryPath:
    def __enter__(self) -> Path:
        import tempfile

        self._temporary_directory = tempfile.TemporaryDirectory()
        return Path(self._temporary_directory.name)

    def __exit__(self, exc_type, exc, traceback) -> None:
        self._temporary_directory.cleanup()
