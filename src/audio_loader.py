"""Audio loading and preprocessing for the Whisper baseline."""

from __future__ import annotations

import contextlib
import json
import subprocess
import wave
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Optional

import numpy as np


WHISPER_SAMPLE_RATE = 16_000


@dataclass(frozen=True)
class AudioMetadata:
    """Metadata captured before and after Whisper preprocessing."""

    audio_file: str
    original_duration: Optional[float]
    processed_duration: float
    original_sample_rate: Optional[int]
    sample_rate: int
    original_channels: Optional[int]
    channels: int
    start_time: float
    max_duration: Optional[float]

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass(frozen=True)
class LoadedAudio:
    """Preprocessed audio plus metadata needed for reproducible transcription."""

    samples: np.ndarray
    metadata: AudioMetadata


def _probe_wav(path: Path) -> tuple[Optional[float], Optional[int], Optional[int]]:
    with contextlib.suppress(wave.Error, EOFError, FileNotFoundError):
        with wave.open(str(path), "rb") as wav_file:
            sample_rate = wav_file.getframerate()
            frames = wav_file.getnframes()
            channels = wav_file.getnchannels()
            duration = frames / sample_rate if sample_rate else None
            return duration, sample_rate, channels
    return None, None, None


def _probe_with_ffprobe(path: Path) -> tuple[Optional[float], Optional[int], Optional[int]]:
    command = [
        "ffprobe",
        "-v",
        "error",
        "-select_streams",
        "a:0",
        "-show_entries",
        "stream=sample_rate,channels:format=duration",
        "-of",
        "json",
        str(path),
    ]
    with contextlib.suppress(
        FileNotFoundError,
        subprocess.CalledProcessError,
        json.JSONDecodeError,
        KeyError,
        ValueError,
        TypeError,
    ):
        completed = subprocess.run(command, check=True, capture_output=True, text=True)
        payload = json.loads(completed.stdout)
        stream = payload.get("streams", [{}])[0]
        duration_raw = payload.get("format", {}).get("duration")
        duration = float(duration_raw) if duration_raw is not None else None
        sample_rate = int(stream["sample_rate"]) if stream.get("sample_rate") else None
        channels = int(stream["channels"]) if stream.get("channels") else None
        return duration, sample_rate, channels
    return None, None, None


def probe_audio_metadata(path: str | Path) -> tuple[Optional[float], Optional[int], Optional[int]]:
    """Return duration, sample rate, and channel count without modifying audio."""

    audio_path = Path(path)
    duration, sample_rate, channels = _probe_wav(audio_path)
    if duration is not None or sample_rate is not None or channels is not None:
        return duration, sample_rate, channels
    return _probe_with_ffprobe(audio_path)


def load_audio(
    path: str | Path,
    *,
    start_time: float = 0.0,
    max_duration: Optional[float] = None,
    sample_rate: int = WHISPER_SAMPLE_RATE,
) -> LoadedAudio:
    """Load audio as mono float32 samples at the sample rate expected by Whisper.

    OpenAI Whisper uses ffmpeg internally for decoding, mono conversion, and
    resampling. This wrapper adds optional slicing and reproducibility metadata.
    """

    if start_time < 0:
        raise ValueError("start_time must be non-negative")
    if max_duration is not None and max_duration <= 0:
        raise ValueError("max_duration must be positive when provided")

    audio_path = Path(path)
    if not audio_path.exists():
        raise FileNotFoundError(f"Audio file not found: {audio_path}")

    try:
        from whisper.audio import load_audio as whisper_load_audio
    except ImportError as exc:
        raise ImportError(
            "openai-whisper is required to load audio. Install dependencies with "
            "`pip install -r requirements.txt`."
        ) from exc

    original_duration, original_sample_rate, original_channels = probe_audio_metadata(audio_path)
    samples = whisper_load_audio(str(audio_path), sr=sample_rate)

    start_sample = int(round(start_time * sample_rate))
    if start_sample > len(samples):
        samples = samples[:0]
    else:
        samples = samples[start_sample:]

    if max_duration is not None:
        max_samples = int(round(max_duration * sample_rate))
        samples = samples[:max_samples]

    samples = np.asarray(samples, dtype=np.float32)
    processed_duration = len(samples) / sample_rate if sample_rate else 0.0

    metadata = AudioMetadata(
        audio_file=str(audio_path),
        original_duration=original_duration,
        processed_duration=processed_duration,
        original_sample_rate=original_sample_rate,
        sample_rate=sample_rate,
        original_channels=original_channels,
        channels=1,
        start_time=start_time,
        max_duration=max_duration,
    )
    return LoadedAudio(samples=samples, metadata=metadata)

