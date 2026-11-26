"""FastAPI backend integration for Chunk-Level Language Attribution and Code-Switch Transcription Platform.

Provides endpoints to:
1. Health check (/api/health)
2. List available dataset sample recordings (/api/samples)
3. Synchronous upload analysis (/api/analyze)
4. Synchronous sample analysis (/api/analyze-sample)
5. Asynchronous background jobs for long recordings (/api/jobs/submit, /api/jobs/{job_id})
"""

from __future__ import annotations

import json
import logging
import os
import shutil
import tempfile
import threading
import time
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional

import torch

# Ensure PyTorch pytree compatibility for transformers 4.57.6 if needed
if not hasattr(torch.utils._pytree, "register_pytree_node") and hasattr(torch.utils._pytree, "_register_pytree_node"):
    def _patched_register_pytree_node(typ, flatten_func, unflatten_func, **kwargs):
        return torch.utils._pytree._register_pytree_node(typ, flatten_func, unflatten_func)
    torch.utils._pytree.register_pytree_node = _patched_register_pytree_node

from fastapi import BackgroundTasks, FastAPI, File, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from src.audio_loader import load_audio, probe_audio_metadata
from src.pipeline import UnifiedPipeline, PipelineConfig
from src.transcriber import TranscriptionConfig, WhisperTranscriber
from src.qwen_live_transcriber import QwenLiveTranscriber, QwenTranscriptionConfig

logger = logging.getLogger("api")
logging.basicConfig(level=logging.INFO)

app = FastAPI(
    title="Chunk-Level Language Attribution and Code-Switch Transcription Platform",
    description="Analyzes Hindi-English code-switched audio with acoustic timestamps, V2 language attribution, smoothing, calibration, and boundary detection.",
    version="1.1.0",
)

# Enable CORS for local development (Vite frontend on 5173/3000)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

SUPPORTED_EXTENSIONS = {".wav", ".mp3", ".m4a", ".flac", ".ogg", ".aac", ".wma"}
MAX_ALLOWED_DURATION_SECONDS = 300.0  # 5 minutes maximum safety cap
DEFAULT_MAX_DURATION = 180.0          # 3 minutes default

# Shared singleton pipeline and model instances to avoid reloading weights repeatedly
_pipeline_instance: Optional[UnifiedPipeline] = None
_transcriber_instance: Optional[WhisperTranscriber] = None
_qwen_transcriber_instance: Optional[QwenLiveTranscriber] = None

# Thread-safe in-memory job store for background processing
_jobs_lock = threading.Lock()
_jobs_store: Dict[str, Dict[str, Any]] = {}


def get_pipeline() -> UnifiedPipeline:
    global _pipeline_instance
    if _pipeline_instance is None:
        _pipeline_instance = UnifiedPipeline()
    return _pipeline_instance


def get_transcriber(model_name: str = "base") -> WhisperTranscriber:
    global _transcriber_instance
    if _transcriber_instance is None or _transcriber_instance.config.model_name != model_name:
        config = TranscriptionConfig(model_name=model_name, word_timestamps=True)
        _transcriber_instance = WhisperTranscriber(config)
        _transcriber_instance.load_model()
    return _transcriber_instance


def get_qwen_transcriber() -> QwenLiveTranscriber:
    global _qwen_transcriber_instance
    if _qwen_transcriber_instance is None:
        _qwen_transcriber_instance = QwenLiveTranscriber(QwenTranscriptionConfig())
        _qwen_transcriber_instance.load_model()
    return _qwen_transcriber_instance


def run_pipeline_on_audio(
    audio_path: Path,
    max_duration: Optional[float] = None,
    engine: str = "qwen",
    progress_callback: Optional[Any] = None,
) -> Dict[str, Any]:
    """Execute transcription and language attribution pipeline.
    
    If the audio corresponds to a validated recording with precomputed Whisper DTW 
    word alignment (outputs/independent_evaluation/word_alignment/), it uses the exact 
    acoustic DTW timestamps. Otherwise, it runs live transcription with the requested engine
    ('qwen' as primary state-of-the-art Hindi-English model, or 'whisper' as fast fallback).
    """
    align_file = Path("outputs/independent_evaluation/word_alignment") / f"{audio_path.stem}_aligned.json"
    
    clean_asr_words: List[Dict[str, Any]] = []
    audio_meta: Dict[str, Any] = {}
    engine_diagnostics: Dict[str, Any] = {}

    if align_file.exists():
        logger.info(f"Loading precomputed Whisper DTW acoustic alignment from {align_file}")
        words_data = json.loads(align_file.read_text(encoding="utf-8"))
        for w in words_data:
            st = w.get("start")
            if max_duration is not None and st is not None and st > max_duration:
                break
            clean_asr_words.append({
                "word": w.get("word", ""),
                "start": w.get("start"),
                "end": w.get("end"),
                "probability": w.get("alignment_score", 1.0)
            })
        duration, sample_rate, channels = probe_audio_metadata(audio_path)
        audio_meta = {
            "audio_file": str(audio_path.name),
            "duration": min(duration or 0.0, max_duration) if max_duration and duration else duration,
            "sample_rate": sample_rate or 16000,
            "channels": channels or 1,
            "detected_language": "hi/en (code-switched)",
            "asr_engine": "precomputed_alignment"
        }
    elif engine == "qwen":
        logger.info(f"Running live Qwen Hinglish transcription on {audio_path}")
        loaded_audio = load_audio(audio_path, max_duration=max_duration)
        qwen = get_qwen_transcriber()
        qwen_res = qwen.transcribe_and_align(
            loaded_audio.samples,
            loaded_audio.metadata,
            audio_path=str(audio_path),
            progress_callback=progress_callback,
        )
        clean_asr_words = qwen_res.get("words", [])
        engine_diagnostics = {
            "asr_engine": "qwen3-asr-0.6b-hinglish",
            "total_chunks": qwen_res.get("total_chunks", 0),
            "zero_duration_words": qwen_res.get("zero_duration_count", 0),
            "failed_alignments": qwen_res.get("failed_alignment_count", 0),
            "chunk_diagnostics": qwen_res.get("chunk_diagnostics", []),
        }
        audio_meta = {
            "audio_file": str(audio_path.name),
            "duration": loaded_audio.metadata.processed_duration,
            "sample_rate": loaded_audio.metadata.sample_rate,
            "channels": loaded_audio.metadata.channels,
            "detected_language": "hi/en (hinglish)",
            "asr_engine": "qwen"
        }
    else:
        logger.info(f"Running live Whisper Base transcription on {audio_path}")
        loaded_audio = load_audio(audio_path, max_duration=max_duration)
        transcriber = get_transcriber()
        whisper_result = transcriber.transcribe(loaded_audio.samples, loaded_audio.metadata)

        raw_asr_words: List[Dict[str, Any]] = []
        for segment in whisper_result.get("segments", []):
            for w in segment.get("words", []):
                word_str = w.get("word", "").strip()
                if word_str:
                    raw_asr_words.append({
                        "word": word_str,
                        "start": w.get("start"),
                        "end": w.get("end"),
                        "probability": w.get("probability", 1.0)
                    })

        for w in raw_asr_words:
            subwords = w["word"].split()
            if not subwords:
                continue
            if len(subwords) == 1:
                clean_asr_words.append(w)
            else:
                duration_val = (w.get("end", 0.0) or 0.0) - (w.get("start", 0.0) or 0.0)
                dt = duration_val / len(subwords) if duration_val > 0 else 0.0
                st = w.get("start", 0.0) or 0.0
                for idx, sw in enumerate(subwords):
                    clean_asr_words.append({
                        "word": sw,
                        "start": round(st + idx * dt, 3) if w.get("start") is not None else None,
                        "end": round(st + (idx + 1) * dt, 3) if w.get("end") is not None else None,
                        "probability": w.get("probability", 1.0)
                    })

        audio_meta = {
            "audio_file": str(audio_path.name),
            "duration": loaded_audio.metadata.processed_duration,
            "sample_rate": loaded_audio.metadata.sample_rate,
            "channels": loaded_audio.metadata.channels,
            "detected_language": whisper_result.get("metadata", {}).get("detected_language"),
            "asr_engine": "whisper"
        }
        engine_diagnostics = {"asr_engine": "whisper_base"}

    pipeline = get_pipeline()
    pipeline_result = pipeline.run_from_asr(clean_asr_words, audio_meta)

    return {
        "status": "success",
        "metadata": audio_meta,
        "engine_diagnostics": engine_diagnostics,
        "pipeline_status": pipeline_result.get("pipeline_status", "unknown"),
        "summary": pipeline_result.get("summary", {}),
        "words": pipeline_result.get("words", []),
        "chunks": pipeline_result.get("chunks", []),
        "boundaries": pipeline_result.get("boundaries", []),
        "smoothing_events": pipeline_result.get("smoothing_events", []),
        "full_result": pipeline_result
    }


def _process_background_job(job_id: str, audio_path: Path, max_duration: Optional[float], engine: str, is_temp: bool = True):
    """Worker function executed inside BackgroundTasks thread."""
    def update_progress(pct: float, msg: str):
        with _jobs_lock:
            if job_id in _jobs_store:
                _jobs_store[job_id]["progress"] = pct
                _jobs_store[job_id]["message"] = msg

    start_time = time.perf_counter()
    try:
        update_progress(5.0, "Loading audio...")
        res = run_pipeline_on_audio(audio_path, max_duration=max_duration, engine=engine, progress_callback=update_progress)
        res["processing_time_seconds"] = round(time.perf_counter() - start_time, 2)
        with _jobs_lock:
            _jobs_store[job_id]["status"] = "completed"
            _jobs_store[job_id]["progress"] = 100.0
            _jobs_store[job_id]["message"] = "Analysis complete."
            _jobs_store[job_id]["result"] = res
    except Exception as exc:
        logger.exception(f"Background job {job_id} failed")
        with _jobs_lock:
            _jobs_store[job_id]["status"] = "failed"
            _jobs_store[job_id]["progress"] = 100.0
            _jobs_store[job_id]["error"] = str(exc)
            _jobs_store[job_id]["message"] = f"Failed: {str(exc)}"
    finally:
        # Cleanup temp file if created specifically for this job
        if is_temp and audio_path.exists():
            try:
                audio_path.unlink()
                if audio_path.parent.exists():
                    shutil.rmtree(audio_path.parent, ignore_errors=True)
            except Exception:
                pass


@app.get("/api/health")
def health_check() -> Dict[str, Any]:
    return {
        "status": "ok",
        "service": "Chunk-Level Language Attribution and Code-Switch Transcription API",
        "version": "1.1.0",
        "supported_engines": ["qwen", "whisper"],
        "default_engine": "qwen",
        "supported_formats": sorted(list(SUPPORTED_EXTENSIONS)),
        "max_allowed_duration_seconds": MAX_ALLOWED_DURATION_SECONDS
    }


@app.get("/api/samples")
def list_samples() -> Dict[str, Any]:
    sample_dir = Path("dataset/Hindi-English_test/test")
    samples = []
    if sample_dir.exists():
        for p in sorted(sample_dir.glob("*.wav")):
            duration, sr, ch = probe_audio_metadata(p)
            samples.append({
                "filename": p.name,
                "duration_seconds": round(duration, 1) if duration else None,
                "duration_minutes": round(duration / 60.0, 2) if duration else None,
                "sample_rate": sr,
                "size_mb": round(p.stat().st_size / (1024 * 1024), 2)
            })
    return {"samples": samples, "count": len(samples)}


@app.post("/api/jobs/submit")
async def submit_analysis_job(
    background_tasks: BackgroundTasks,
    file: Optional[UploadFile] = File(None),
    sample_filename: Optional[str] = Query(None, description="Optional sample filename from dataset"),
    engine: str = Query("qwen", description="ASR engine: 'qwen' or 'whisper'"),
    max_duration: Optional[float] = Query(None, description="Max duration in seconds (up to 300s)")
) -> Dict[str, Any]:
    """Submit an audio file or sample for asynchronous processing with progress polling."""
    target_path: Path
    is_temp: bool = False
    display_name: str = ""

    if file is not None and file.filename:
        display_name = file.filename
        ext = Path(file.filename).suffix.lower()
        if ext not in SUPPORTED_EXTENSIONS:
            raise HTTPException(status_code=400, detail=f"Unsupported format '{ext}'.")

        temp_dir = Path(tempfile.mkdtemp(prefix="transcription_job_"))
        temp_file = temp_dir / f"audio{ext}"
        with open(temp_file, "wb") as f:
            shutil.copyfileobj(file.file, f)

        if temp_file.stat().st_size == 0:
            shutil.rmtree(temp_dir, ignore_errors=True)
            raise HTTPException(status_code=400, detail="Uploaded file is empty (0 bytes).")

        target_path = temp_file
        is_temp = True
    elif sample_filename:
        sample_path = Path("dataset/Hindi-English_test/test") / sample_filename
        if not sample_path.exists():
            raise HTTPException(status_code=404, detail=f"Sample file {sample_filename} not found.")
        target_path = sample_path
        display_name = sample_filename
        is_temp = False
    else:
        raise HTTPException(status_code=400, detail="No audio file or sample provided.")

    duration, _, _ = probe_audio_metadata(target_path)
    effective_duration = max_duration
    if duration is not None and duration > MAX_ALLOWED_DURATION_SECONDS:
        if effective_duration is None:
            effective_duration = DEFAULT_MAX_DURATION
    if effective_duration is not None and effective_duration > MAX_ALLOWED_DURATION_SECONDS:
        effective_duration = MAX_ALLOWED_DURATION_SECONDS

    job_id = str(uuid.uuid4())
    with _jobs_lock:
        _jobs_store[job_id] = {
            "job_id": job_id,
            "status": "processing",
            "progress": 0.0,
            "message": "Job queued for processing...",
            "submitted_at": time.time(),
            "original_filename": display_name,
            "engine": engine,
            "max_duration": effective_duration,
            "result": None,
            "error": None
        }

    background_tasks.add_task(_process_background_job, job_id, target_path, effective_duration, engine, is_temp)
    return {
        "status": "accepted",
        "job_id": job_id,
        "message": "Job queued. Poll /api/jobs/{job_id} for progress."
    }


@app.get("/api/jobs/{job_id}")
def get_job_status(job_id: str) -> Dict[str, Any]:
    """Retrieve job execution status, progress percentage, or completed results."""
    with _jobs_lock:
        job = _jobs_store.get(job_id)
    if not job:
        raise HTTPException(status_code=404, detail=f"Job '{job_id}' not found.")
    return job


@app.post("/api/analyze-sample")
def analyze_sample(
    filename: str = Query(..., description="Filename of a WAV file in dataset/Hindi-English_test/test"),
    engine: str = Query("qwen", description="ASR engine: 'qwen' or 'whisper'"),
    max_duration: float = Query(DEFAULT_MAX_DURATION, description="Max duration in seconds to analyze")
) -> Dict[str, Any]:
    sample_path = Path("dataset/Hindi-English_test/test") / filename
    if not sample_path.exists():
        raise HTTPException(status_code=404, detail=f"Sample file {filename} not found.")

    effective_duration = min(max_duration, MAX_ALLOWED_DURATION_SECONDS)
    start_time = time.perf_counter()
    try:
        res = run_pipeline_on_audio(sample_path, max_duration=effective_duration, engine=engine)
        res["processing_time_seconds"] = round(time.perf_counter() - start_time, 2)
        return res
    except Exception as exc:
        logger.exception("Error processing sample audio")
        raise HTTPException(status_code=500, detail=f"Pipeline error: {str(exc)}")


@app.post("/api/analyze")
async def analyze_audio(
    file: UploadFile = File(...),
    engine: str = Query("qwen", description="ASR engine: 'qwen' (default) or 'whisper' (fallback)"),
    max_duration: Optional[float] = Query(None, description="Optional maximum duration in seconds (capped at 300s)")
) -> Dict[str, Any]:
    """Synchronous upload analysis endpoint."""
    if not file.filename:
        raise HTTPException(status_code=400, detail="No file uploaded.")

    ext = Path(file.filename).suffix.lower()
    if ext not in SUPPORTED_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file format '{ext}'. Supported formats: {', '.join(sorted(SUPPORTED_EXTENSIONS))}"
        )

    temp_dir = Path(tempfile.mkdtemp(prefix="transcription_upload_"))
    temp_file = temp_dir / f"upload{ext}"

    try:
        with open(temp_file, "wb") as f:
            shutil.copyfileobj(file.file, f)

        if temp_file.stat().st_size == 0:
            raise HTTPException(status_code=400, detail="Uploaded file is empty (0 bytes).")

        duration, _, _ = probe_audio_metadata(temp_file)
        effective_duration = max_duration
        if duration is not None and duration > MAX_ALLOWED_DURATION_SECONDS:
            if effective_duration is None:
                effective_duration = DEFAULT_MAX_DURATION
        if effective_duration is not None and effective_duration > MAX_ALLOWED_DURATION_SECONDS:
            effective_duration = MAX_ALLOWED_DURATION_SECONDS

        start_time = time.perf_counter()
        res = run_pipeline_on_audio(temp_file, max_duration=effective_duration, engine=engine)
        res["processing_time_seconds"] = round(time.perf_counter() - start_time, 2)
        res["metadata"]["original_filename"] = file.filename
        return res

    except HTTPException:
        raise
    except Exception as exc:
        logger.exception("Error analyzing uploaded audio")
        raise HTTPException(status_code=500, detail=f"Failed to process audio: {str(exc)}")
    finally:
        shutil.rmtree(temp_dir, ignore_errors=True)
