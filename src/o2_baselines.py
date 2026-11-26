"""O2 Baseline Implementations.

Includes File-level, Fixed-chunk, and Forced-language evaluation baselines.
"""

from typing import Dict, Any, List
import numpy as np
import time
import hashlib
import json
from pathlib import Path

def get_cache_key(audio_hash: str, model: str, baseline_type: str, config: Dict[str, Any]) -> str:
    """Generate a robust MD5 cache key to prevent stale predictions."""
    payload = {
        "audio_hash": audio_hash,
        "model": model,
        "baseline_type": baseline_type,
        "config": config
    }
    payload_str = json.dumps(payload, sort_keys=True)
    return hashlib.md5(payload_str.encode("utf-8")).hexdigest()

class FileLevelBaseline:
    """Baseline 1: File-level transcription (no chunking)."""
    def __init__(self, model: Any):
        self.model = model
        
    def transcribe(self, audio: np.ndarray, sample_rate: int) -> Dict[str, Any]:
        start = time.perf_counter()
        # Qwen transcribe
        results = self.model.transcribe(
            audio=(audio, sample_rate),
            language=None,
            return_time_stamps=False
        )
        text = getattr(results[0], "text", str(results[0])).strip()
        runtime = time.perf_counter() - start
        
        return {
            "text": text,
            "runtime_seconds": runtime,
            "baseline_type": "file_level"
        }

class FixedChunkBaseline:
    """Baseline 2: Fixed-chunk transcription."""
    def __init__(self, model: Any, chunk_duration: float = 30.0, overlap: float = 0.0):
        self.model = model
        self.chunk_duration = chunk_duration
        self.overlap = overlap
        
    def transcribe(self, audio: np.ndarray, sample_rate: int) -> Dict[str, Any]:
        start = time.perf_counter()
        
        chunk_samples = int(self.chunk_duration * sample_rate)
        overlap_samples = int(self.overlap * sample_rate)
        stride_samples = chunk_samples - overlap_samples
        if stride_samples <= 0:
            stride_samples = chunk_samples # Fallback if overlap is invalid
            
        texts = []
        for i in range(0, len(audio), stride_samples):
            chunk = audio[i:i + chunk_samples]
            if len(chunk) < sample_rate * 0.5: # Skip tiny chunks < 0.5s
                continue
                
            results = self.model.transcribe(
                audio=(chunk, sample_rate),
                language=None,
                return_time_stamps=False
            )
            chunk_text = getattr(results[0], "text", str(results[0])).strip()
            texts.append(chunk_text)
            
        runtime = time.perf_counter() - start
        return {
            "text": " ".join(texts), # Basic concatenation for baseline reconstruct
            "runtime_seconds": runtime,
            "baseline_type": "fixed_chunk",
            "chunk_duration": self.chunk_duration,
            "overlap": self.overlap
        }

class ForcedLanguageBaseline:
    """Baseline 3: Forced-language transcription."""
    def __init__(self, model: Any, language: str):
        self.model = model
        self.language = language
        
    def transcribe(self, audio: np.ndarray, sample_rate: int) -> Dict[str, Any]:
        start = time.perf_counter()
        
        # Test if Qwen Hinglish supports forced language decoding natively
        # According to Qwen3ASRModel source/docs, it might ignore or crash if we pass language="hi".
        # We will attempt it. If it fails or if we know it's unsupported, we catch it.
        status = "success"
        text = ""
        try:
            results = self.model.transcribe(
                audio=(audio, sample_rate),
                language=self.language,
                return_time_stamps=False
            )
            text = getattr(results[0], "text", str(results[0])).strip()
        except Exception as e:
            status = "unsupported"
            error = str(e)
            
        # Hardcode check: many Qwen fine-tunes simply ignore the language arg
        # We'll mark it unsupported if it crashes, or if we explicitly know it's unsupported.
        # But we must test actual behavior.
        
        runtime = time.perf_counter() - start
        
        if status == "success":
            return {
                "text": text,
                "runtime_seconds": runtime,
                "baseline_type": "forced_language",
                "language": self.language,
                "status": "supported"
            }
        else:
            return {
                "text": "",
                "runtime_seconds": runtime,
                "baseline_type": "forced_language",
                "language": self.language,
                "status": "unsupported",
                "error": error
            }
