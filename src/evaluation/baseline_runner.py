"""Objective 2 (O2) Structured Baseline Experiment System.

Implements and records:
- Baseline A: File-level Whisper transcription
- Baseline B: Fixed-chunk Whisper transcription (configurable chunk_duration and overlap)
- Baseline C: Forced-language Whisper transcription ('hi', 'en', 'auto')
- Baseline D: Word-level Stage 2 transcription (Whisper DTW word timestamps)

Centralized logging into experiments/results/ and experiments/logs/.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import soundfile as sf
import torch

from src.audio_loader import WHISPER_SAMPLE_RATE, load_audio
from src.evaluation.transcription_metrics import compute_cer, compute_wer
from src.transcriber import TranscriptionConfig, WhisperTranscriber
from src.word_alignment import DPWordAligner


class BaselineRunner:
    def __init__(
        self,
        model_name: str = "base",
        results_dir: str | Path = "experiments/results",
        logs_dir: str | Path = "experiments/logs",
    ):
        self.model_name = model_name
        self.results_dir = Path(results_dir)
        self.logs_dir = Path(logs_dir)
        self.results_dir.mkdir(parents=True, exist_ok=True)
        self.logs_dir.mkdir(parents=True, exist_ok=True)
        self.device = "cuda" if torch.cuda.is_available() else "cpu"

    def run_baseline_a_file_level(
        self,
        audio_path: str | Path,
        utterance_id: Optional[str] = None,
        max_duration: Optional[float] = None,
        reference_text: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Baseline A: File-level Whisper transcription."""
        exp_id = f"exp_base_a_{int(time.time()*1000)}"
        t0 = time.perf_counter()

        loaded = load_audio(audio_path, max_duration=max_duration)
        audio_dur = loaded.metadata.processed_duration

        config = TranscriptionConfig(model_name=self.model_name, word_timestamps=False, language=None)
        transcriber = WhisperTranscriber(config)

        err_msg = None
        text_out = ""
        try:
            res = transcriber.transcribe(loaded.samples, loaded.metadata)
            text_out = res.get("text", "").strip()
        except Exception as e:
            err_msg = str(e)

        runtime = round(time.perf_counter() - t0, 3)
        rtf = round(runtime / audio_dur, 3) if audio_dur > 0 else None

        eval_metrics = {}
        if reference_text and text_out:
            eval_metrics["wer"] = compute_wer(reference_text, text_out)
            eval_metrics["cer"] = compute_cer(reference_text, text_out)

        out_record = {
            "experiment_id": exp_id,
            "timestamp": datetime.now().isoformat(),
            "baseline": "Baseline_A_FileLevel",
            "model_name": self.model_name,
            "device": self.device,
            "audio_file": str(audio_path),
            "utterance_id": utterance_id,
            "audio_duration_seconds": round(audio_dur, 2),
            "runtime_seconds": runtime,
            "real_time_factor": rtf,
            "configuration": {
                "chunk_duration": None,
                "overlap": 0.0,
                "forced_language": None,
                "word_timestamps": False,
            },
            "transcription": text_out,
            "reference_text": reference_text,
            "metrics": eval_metrics,
            "errors": err_msg,
        }

        self._save_result(exp_id, out_record)
        return out_record

    def run_baseline_b_fixed_chunk(
        self,
        audio_path: str | Path,
        chunk_duration: float = 15.0,
        overlap: float = 0.0,
        utterance_id: Optional[str] = None,
        max_duration: Optional[float] = None,
        reference_text: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Baseline B: Fixed-chunk Whisper transcription."""
        exp_id = f"exp_base_b_{int(time.time()*1000)}"
        t0 = time.perf_counter()

        loaded = load_audio(audio_path, max_duration=max_duration)
        samples = loaded.samples
        sr = loaded.metadata.sample_rate
        audio_dur = loaded.metadata.processed_duration

        chunk_samples = int(chunk_duration * sr)
        overlap_samples = int(overlap * sr)
        stride_samples = chunk_samples - overlap_samples
        if stride_samples <= 0:
            stride_samples = chunk_samples

        config = TranscriptionConfig(model_name=self.model_name, word_timestamps=False, language=None)
        transcriber = WhisperTranscriber(config)

        chunk_texts: List[str] = []
        err_msg = None
        boundary_errors: List[str] = []

        try:
            for i in range(0, len(samples), stride_samples):
                c_samples = samples[i : i + chunk_samples]
                if len(c_samples) < sr * 0.5:
                    continue  # skip tiny chunk

                # Create slice metadata
                c_dur = len(c_samples) / sr
                from src.audio_loader import AudioMetadata
                c_meta = AudioMetadata(
                    audio_file=loaded.metadata.audio_file,
                    original_duration=loaded.metadata.original_duration,
                    processed_duration=c_dur,
                    original_sample_rate=sr,
                    sample_rate=sr,
                    original_channels=1,
                    channels=1,
                    start_time=i / sr,
                    max_duration=chunk_duration,
                )
                c_res = transcriber.transcribe(c_samples, c_meta)
                txt = c_res.get("text", "").strip()
                if txt:
                    # Check for repetition at boundary
                    if chunk_texts and chunk_texts[-1].split() and txt.split():
                        last_w = chunk_texts[-1].split()[-1]
                        first_w = txt.split()[0]
                        if last_w.lower() == first_w.lower():
                            boundary_errors.append(f"Boundary duplication: '{last_w}' at offset {i/sr:.2f}s")
                    chunk_texts.append(txt)
        except Exception as e:
            err_msg = str(e)

        merged_text = " ".join(chunk_texts).strip()
        runtime = round(time.perf_counter() - t0, 3)
        rtf = round(runtime / audio_dur, 3) if audio_dur > 0 else None

        eval_metrics = {}
        if reference_text and merged_text:
            eval_metrics["wer"] = compute_wer(reference_text, merged_text)
            eval_metrics["cer"] = compute_cer(reference_text, merged_text)

        out_record = {
            "experiment_id": exp_id,
            "timestamp": datetime.now().isoformat(),
            "baseline": "Baseline_B_FixedChunk",
            "model_name": self.model_name,
            "device": self.device,
            "audio_file": str(audio_path),
            "utterance_id": utterance_id,
            "audio_duration_seconds": round(audio_dur, 2),
            "runtime_seconds": runtime,
            "real_time_factor": rtf,
            "configuration": {
                "chunk_duration": chunk_duration,
                "overlap": overlap,
                "forced_language": None,
                "num_chunks_processed": len(chunk_texts),
            },
            "boundary_related_errors": boundary_errors,
            "transcription": merged_text,
            "reference_text": reference_text,
            "metrics": eval_metrics,
            "errors": err_msg,
        }

        self._save_result(exp_id, out_record)
        return out_record

    def run_baseline_c_forced_language(
        self,
        audio_path: str | Path,
        forced_language: str = "hi",  # 'hi' or 'en'
        utterance_id: Optional[str] = None,
        max_duration: Optional[float] = None,
        reference_text: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Baseline C: Forced-language Whisper transcription."""
        exp_id = f"exp_base_c_{forced_language}_{int(time.time()*1000)}"
        t0 = time.perf_counter()

        loaded = load_audio(audio_path, max_duration=max_duration)
        audio_dur = loaded.metadata.processed_duration

        config = TranscriptionConfig(
            model_name=self.model_name,
            word_timestamps=False,
            language=forced_language,
        )
        transcriber = WhisperTranscriber(config)

        err_msg = None
        text_out = ""
        try:
            res = transcriber.transcribe(loaded.samples, loaded.metadata)
            text_out = res.get("text", "").strip()
        except Exception as e:
            err_msg = str(e)

        runtime = round(time.perf_counter() - t0, 3)
        rtf = round(runtime / audio_dur, 3) if audio_dur > 0 else None

        eval_metrics = {}
        if reference_text and text_out:
            eval_metrics["wer"] = compute_wer(reference_text, text_out)
            eval_metrics["cer"] = compute_cer(reference_text, text_out)

        out_record = {
            "experiment_id": exp_id,
            "timestamp": datetime.now().isoformat(),
            "baseline": f"Baseline_C_Forced_{forced_language}",
            "model_name": self.model_name,
            "device": self.device,
            "audio_file": str(audio_path),
            "utterance_id": utterance_id,
            "audio_duration_seconds": round(audio_dur, 2),
            "runtime_seconds": runtime,
            "real_time_factor": rtf,
            "configuration": {
                "chunk_duration": None,
                "overlap": 0.0,
                "forced_language": forced_language,
            },
            "transcription": text_out,
            "reference_text": reference_text,
            "metrics": eval_metrics,
            "errors": err_msg,
        }

        self._save_result(exp_id, out_record)
        return out_record

    def run_baseline_d_word_level(
        self,
        audio_path: str | Path,
        utterance_id: Optional[str] = None,
        max_duration: Optional[float] = None,
        reference_text: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Baseline D: Word-level Stage 2 transcription."""
        exp_id = f"exp_base_d_word_{int(time.time()*1000)}"
        t0 = time.perf_counter()

        loaded = load_audio(audio_path, max_duration=max_duration)
        audio_dur = loaded.metadata.processed_duration

        config = TranscriptionConfig(
            model_name=self.model_name,
            word_timestamps=True,
            language=None,
        )
        transcriber = WhisperTranscriber(config)

        err_msg = None
        words: List[Dict[str, Any]] = []
        text_out = ""

        try:
            res = transcriber.transcribe(loaded.samples, loaded.metadata)
            text_out = res.get("text", "").strip()

            # Extract words across segments
            for seg in res.get("segments", []):
                s_id = seg.get("id", 0)
                for w in seg.get("words", []):
                    w_text = w.get("word", "").strip()
                    st = round(w.get("start", 0.0), 3)
                    et = round(w.get("end", 0.0), 3)
                    words.append({
                        "word": w_text,
                        "start_time": st,
                        "end_time": et,
                        "duration": round(et - st, 3),
                        "segment_id": s_id,
                    })
        except Exception as e:
            err_msg = str(e)

        runtime = round(time.perf_counter() - t0, 3)
        rtf = round(runtime / audio_dur, 3) if audio_dur > 0 else None

        eval_metrics = {}
        if reference_text and text_out:
            eval_metrics["wer"] = compute_wer(reference_text, text_out)
            eval_metrics["cer"] = compute_cer(reference_text, text_out)

        out_record = {
            "experiment_id": exp_id,
            "timestamp": datetime.now().isoformat(),
            "baseline": "Baseline_D_WordLevel",
            "model_name": self.model_name,
            "device": self.device,
            "audio_file": str(audio_path),
            "utterance_id": utterance_id,
            "audio_duration_seconds": round(audio_dur, 2),
            "runtime_seconds": runtime,
            "real_time_factor": rtf,
            "total_words": len(words),
            "word_timestamps": words,
            "transcription": text_out,
            "reference_text": reference_text,
            "metrics": eval_metrics,
            "errors": err_msg,
        }

        self._save_result(exp_id, out_record)
        return out_record

    def _save_result(self, exp_id: str, record: Dict[str, Any]) -> None:
        out_file = self.results_dir / f"{exp_id}.json"
        out_file.write_text(json.dumps(record, indent=2, ensure_ascii=False), encoding="utf-8")
        log_line = f"[{record['timestamp']}] {exp_id} | {record['baseline']} | dur={record['audio_duration_seconds']}s | runtime={record['runtime_seconds']}s | rtf={record['real_time_factor']}\n"
        with open(self.logs_dir / "experiment_history.log", "a", encoding="utf-8") as f:
            f.write(log_line)
