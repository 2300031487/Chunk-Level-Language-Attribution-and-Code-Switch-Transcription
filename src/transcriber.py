"""OpenAI Whisper transcription wrapper for the baseline pipeline."""

from __future__ import annotations

import inspect
from dataclasses import dataclass
from typing import Any, Optional, Tuple, Union

import numpy as np

from .audio_loader import AudioMetadata, WHISPER_SAMPLE_RATE

DEFAULT_TEMPERATURE_FALLBACK: Tuple[float, ...] = (0.0, 0.2, 0.4, 0.6, 0.8, 1.0)


@dataclass(frozen=True)
class TranscriptionConfig:
    model_name: str = "base"
    word_timestamps: bool = True
    language: Optional[str] = None
    task: str = "transcribe"
    # Fallback temperature sequence. When a segment exceeds compression_ratio_threshold
    # or fails logprob checks, Whisper successively samples at higher temperatures to
    # break degenerative repetition loops.
    temperature: Union[float, Tuple[float, ...]] = (0.0, 0.2, 0.4, 0.6, 0.8, 1.0)
    # Optional beam size for beam search decoding. Whisper uses beam search at t=0
    # and automatically falls back to sampling at t>0.
    beam_size: Optional[int] = 5
    # Prevent cross-segment repetition feedback loops.
    # When True (Whisper default), each segment's decoded tokens are fed as the
    # prompt for the next segment. If any segment collapses to repeated tokens,
    # those tokens poison every subsequent segment, producing the DEGRADED_COLLAPSE
    # observed on uploaded audio. Setting False resets the prompt each segment.
    condition_on_previous_text: bool = False
    # Keep Whisper's built-in compression-ratio guard so the temperature-fallback
    # chain still fires when a single segment is internally repetitive.
    compression_ratio_threshold: float = 2.4

    def to_dict(self) -> dict:
        return {
            "model_name": self.model_name,
            "word_timestamps": self.word_timestamps,
            "language": self.language,
            "task": self.task,
            "temperature": (
                list(self.temperature)
                if isinstance(self.temperature, (tuple, list))
                else self.temperature
            ),
            "beam_size": self.beam_size,
            "condition_on_previous_text": self.condition_on_previous_text,
            "compression_ratio_threshold": self.compression_ratio_threshold,
        }


class WhisperTranscriber:
    """Thin wrapper around OpenAI Whisper with no language-attribution logic."""

    def __init__(self, config: TranscriptionConfig):
        self.config = config
        self._model = None

    def load_model(self) -> Any:
        if self._model is None:
            try:
                import whisper
            except ImportError as exc:
                raise ImportError(
                    "openai-whisper is required for transcription. Install dependencies "
                    "with `pip install -r requirements.txt`."
                ) from exc
            self._model = whisper.load_model(self.config.model_name)
        return self._model

    def transcribe(self, audio: np.ndarray, metadata: AudioMetadata) -> dict:
        model = self.load_model()
        options: dict[str, Any] = {
            "task": self.config.task,
            "temperature": self.config.temperature,
            "fp16": False,
            # Disable cross-segment prompt conditioning to prevent repetition loops.
            # Whisper feeds back each segment's tokens as context for the next; when
            # a collapse occurs this poisons the entire transcript. Disabling it
            # makes each 30-second chunk independent without affecting accuracy for
            # Hindi-English code-switched speech.
            "condition_on_previous_text": self.config.condition_on_previous_text,
            # Keep the compression-ratio guard so single-segment fallback works.
            "compression_ratio_threshold": self.config.compression_ratio_threshold,
        }
        if self.config.language:
            options["language"] = self.config.language

        # Beam search configuration adhering to Whisper's API constraints:
        # - When temperature is a tuple (e.g. (0.0, 0.2, ...)), Whisper natively uses
        #   beam_size for the initial t=0 decode and pops it for t>0 sampling fallbacks.
        # - When temperature is a scalar == 0.0, beam_size is applied directly.
        # - When temperature is a scalar > 0.0, beam search cannot be combined with sampling,
        #   so beam_size is omitted to prevent DecodingOptions errors.
        if self.config.beam_size is not None:
            if isinstance(self.config.temperature, (tuple, list)):
                options["beam_size"] = self.config.beam_size
            elif isinstance(self.config.temperature, (int, float)) and self.config.temperature == 0.0:
                options["beam_size"] = self.config.beam_size

        signature = inspect.signature(model.transcribe)
        if "word_timestamps" in signature.parameters:
            options["word_timestamps"] = self.config.word_timestamps

        raw_result = model.transcribe(audio, **options)
        result = normalize_whisper_result(raw_result, metadata, self.config)
        # Safety net: strip consecutive duplicate words that slip through
        # even with condition_on_previous_text disabled (e.g. intra-segment loops).
        result["segments"] = _deduplicate_segments(result["segments"])
        return result


def normalize_whisper_result(
    raw_result: dict[str, Any],
    metadata: AudioMetadata,
    config: TranscriptionConfig,
) -> dict:
    """Convert Whisper output into a stable JSON-serializable baseline schema."""

    segments = [_normalize_segment(segment) for segment in raw_result.get("segments", [])]
    return {
        "metadata": {
            "audio_file": metadata.audio_file,
            "model": config.model_name,
            "sample_rate": metadata.sample_rate,
            "duration": metadata.processed_duration,
            "original_duration": metadata.original_duration,
            "original_sample_rate": metadata.original_sample_rate,
            "original_channels": metadata.original_channels,
            "channels": metadata.channels,
            "start_time": metadata.start_time,
            "max_duration": metadata.max_duration,
            "detected_language": raw_result.get("language"),
            "task": config.task,
            "word_timestamps_requested": config.word_timestamps,
        },
        "text": raw_result.get("text", "").strip(),
        "segments": segments,
        "raw": _json_safe(raw_result),
    }


def _normalize_segment(segment: dict[str, Any]) -> dict:
    normalized = {
        "id": segment.get("id"),
        "start": _as_float(segment.get("start")),
        "end": _as_float(segment.get("end")),
        "text": segment.get("text", "").strip(),
    }

    words = segment.get("words")
    if words:
        normalized["words"] = [
            {
                "word": word.get("word", "").strip(),
                "start": _as_float(word.get("start")),
                "end": _as_float(word.get("end")),
                **(
                    {"probability": _as_float(word.get("probability"))}
                    if word.get("probability") is not None
                    else {}
                ),
            }
            for word in words
        ]
    else:
        normalized["words"] = []

    return normalized


def _as_float(value: Any) -> Optional[float]:
    if value is None:
        return None
    return float(value)


def _json_safe(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_json_safe(item) for item in value]
    if isinstance(value, tuple):
        return [_json_safe(item) for item in value]
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    return value


def _deduplicate_segments(segments: list[dict]) -> list[dict]:
    """Remove word-level consecutive duplicates from normalised Whisper segments.

    This is a safety net for intra-segment repetition that can still occur when
    the compression_ratio_threshold is not hit (e.g. the model loops a single
    token 5–6 times inside one 30-s window).  Words are compared case-insensitively
    and with leading/trailing punctuation stripped.

    Only *consecutive* duplicates are removed; non-consecutive repetitions that
    are plausible in natural speech (e.g. "बहुत बहुत") are left untouched.
    """
    import re
    _strip_punct = re.compile(r"^[\W_]+|[\W_]+$", re.UNICODE)

    def _norm(word: str) -> str:
        return _strip_punct.sub("", word).lower()

    cleaned = []
    for seg in segments:
        words = seg.get("words", [])
        if not words:
            cleaned.append(seg)
            continue

        deduped: list[dict] = [words[0]]
        for w in words[1:]:
            if _norm(w.get("word", "")) != _norm(deduped[-1].get("word", "")):
                deduped.append(w)

        cleaned_seg = dict(seg)
        cleaned_seg["words"] = deduped
        # Rebuild segment text from surviving words
        cleaned_seg["text"] = " ".join(
            w.get("word", "") for w in deduped
        ).strip()
        cleaned.append(cleaned_seg)

    return cleaned

