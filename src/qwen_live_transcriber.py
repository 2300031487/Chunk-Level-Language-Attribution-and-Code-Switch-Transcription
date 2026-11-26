"""Live Qwen Hinglish transcription adapter with adaptive silence-aware chunking and alignment safeguards.

Integrates moorlee/qwen3-asr-0.6b-hinglish-openslr104-v2 into the live platform while
preserving the existing UnifiedPipeline.run_from_asr interface, DPWordAligner acoustic timestamps,
and downstream language attribution / code-switch pipeline.
"""

from __future__ import annotations

import difflib
import logging
import os
import re
import time
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
import torch

# Ensure PyTorch pytree compatibility for transformers 4.57.6 if needed
if not hasattr(torch.utils._pytree, "register_pytree_node") and hasattr(torch.utils._pytree, "_register_pytree_node"):
    def _patched_register_pytree_node(typ, flatten_func, unflatten_func, **kwargs):
        return torch.utils._pytree._register_pytree_node(typ, flatten_func, unflatten_func)
    torch.utils._pytree.register_pytree_node = _patched_register_pytree_node

from src.audio_loader import AudioMetadata
from src.qwen_validation import DEFAULT_MODEL
from src.word_alignment import DPWordAligner

logger = logging.getLogger("qwen_live_transcriber")

TARGET_CHUNK_SEC = 10.0
MIN_CHUNK_SEC = 6.0
MAX_CHUNK_SEC = 12.0
DEFAULT_OVERLAP_SEC = 0.0
ZERO_DURATION_EPSILON = 0.03  # Safety margin for UI visualization while flagging review


@dataclass
class QwenTranscriptionConfig:
    model_id: str = DEFAULT_MODEL
    max_new_tokens: int = 256
    device: str = "cpu"
    target_chunk_sec: float = TARGET_CHUNK_SEC
    min_chunk_sec: float = MIN_CHUNK_SEC
    max_chunk_sec: float = MAX_CHUNK_SEC
    aligner_model_name: str = "base"
    overlap_sec: float = DEFAULT_OVERLAP_SEC


# Silence-aware chunking parameters
DEFAULT_SILENCE_THRESH = 1e-4  # Power threshold below which audio is considered quiet/silence
DEFAULT_MIN_PAUSE_SEC = 0.15   # Minimum contiguous silence duration (150ms) to qualify as a speech pause
DEFAULT_PAUSE_WEIGHT = 1.5     # Weight given to pause duration in split scoring against target chunk duration


def find_silence_aware_chunks(
    samples: np.ndarray,
    sr: int = 16000,
    target_chunk_sec: float = TARGET_CHUNK_SEC,
    min_chunk_sec: float = MIN_CHUNK_SEC,
    max_chunk_sec: float = MAX_CHUNK_SEC,
    overlap_sec: float = 0.0,
    silence_thresh: float = DEFAULT_SILENCE_THRESH,
    min_pause_sec: float = DEFAULT_MIN_PAUSE_SEC,
    pause_weight: float = DEFAULT_PAUSE_WEIGHT,
) -> List[Tuple[float, float]]:
    """Partition audio samples into ~10s chunks split on natural speech pauses.
    
    Rather than selecting an arbitrary global energy minimum across the search window,
    this identifies candidate low-energy pauses (contiguous runs below silence_thresh or
    near local background floor) and chooses the split that best balances proximity to
    target_chunk_sec with the stability of a genuine pause duration.

    If no candidate pauses meet the criteria (e.g. continuous loud speech), it safely
    falls back to the global energy minimum within the window.
    
    If overlap_sec > 0, adjacent chunks overlap by overlap_sec (start_time of chunk i shifted
    earlier by overlap_sec, while retaining chunk i-1's boundary).
    """
    total_sec = len(samples) / sr
    if total_sec <= max_chunk_sec:
        return [(0.0, round(float(total_sec), 3))]

    win_len = int(0.04 * sr)
    hop_len = int(0.02 * sr)
    hop_sec = hop_len / sr
    min_pause_frames = max(1, int(min_pause_sec / hop_sec))

    splits = [0.0]
    cur_time = 0.0
    while cur_time + max_chunk_sec < total_sec:
        search_start = cur_time + min_chunk_sec
        search_end = min(cur_time + max_chunk_sec, total_sec)

        start_samp = int(search_start * sr)
        end_samp = int(search_end * sr)
        sub = samples[start_samp:end_samp]

        num_frames = (len(sub) - win_len) // hop_len
        if num_frames > 0:
            energies = np.array([np.mean(sub[i * hop_len : i * hop_len + win_len] ** 2) for i in range(num_frames)])
            times = search_start + (np.arange(num_frames) * hop_len + win_len // 2) / sr
            min_e = float(np.min(energies))

            # Candidate silence threshold: accommodate varying room noise while protecting speech
            effective_thresh = max(min_e * 50.0, silence_thresh)
            below = energies <= effective_thresh

            # Identify contiguous low-energy runs (pauses)
            diff = np.diff(below.astype(int))
            starts = np.where(diff == 1)[0] + 1
            if below[0]:
                starts = np.r_[0, starts]
            ends = np.where(diff == -1)[0] + 1
            if below[-1]:
                ends = np.r_[ends, len(below)]

            candidate_pauses = [(s, e) for s, e in zip(starts, ends) if (e - s) >= min_pause_frames]

            if not candidate_pauses:
                # Fallback to absolute minimum energy frame in search window
                min_idx = int(np.argmin(energies))
                split_time = times[min_idx]
            else:
                target_time = cur_time + target_chunk_sec
                best_split = None
                best_cost = float("inf")
                for s, e in candidate_pauses:
                    dur = (e - s) * hop_sec
                    cand_idx = s + int(np.argmin(energies[s:e]))
                    cand_t = times[cand_idx]
                    dist = abs(cand_t - target_time)
                    cost = dist - pause_weight * dur
                    if cost < best_cost:
                        best_cost = cost
                        best_split = cand_t
                split_time = best_split
        else:
            split_time = cur_time + target_chunk_sec

        splits.append(round(float(split_time), 3))
        cur_time = split_time

    splits.append(round(float(total_sec), 3))

    if overlap_sec <= 0.0 or len(splits) <= 2:
        return [(splits[i], splits[i + 1]) for i in range(len(splits) - 1)]

    chunks = []
    for i in range(len(splits) - 1):
        st = 0.0 if i == 0 else max(0.0, round(float(splits[i] - overlap_sec), 3))
        en = splits[i + 1]
        chunks.append((st, en))
    return chunks


def normalize_seam_token(text: str) -> str:
    """Normalize token for seam duplicate comparison while preserving phonetic identity."""
    text = unicodedata.normalize("NFC", text).casefold()
    text = re.sub(r"[^\w\s\u0900-\u097F]", "", text, flags=re.UNICODE)
    return text.strip()


def are_seam_tokens_equivalent(t1: str, t2: str) -> bool:
    """Check if two tokens are exact or phonetic/transliteration equivalents."""
    n1 = normalize_seam_token(t1)
    n2 = normalize_seam_token(t2)
    if not n1 or not n2:
        return False
    if n1 == n2:
        return True

    # Common cross-script transliteration equivalence groups
    variants = [
        {"animation", "एनीमेशन", "अनीमेशन", "animations"},
        {"button", "बटन"},
        {"click", "क्लिक"},
        {"play", "प्ले"},
        {"slide", "स्लाइड", "सलाईड"},
        {"impress", "इम्प्रेस"},
        {"libreoffice", "लिबरऑफिस"},
        {"layout", "लेआउट", "layouts"},
        {"custom", "कस्टम"},
    ]
    for group in variants:
        if n1 in group and n2 in group:
            return True

    return difflib.SequenceMatcher(None, n1, n2).ratio() >= 0.80


def deduplicate_seam_words(
    words_prev: List[Dict[str, Any]],
    words_next: List[Dict[str, Any]],
    overlap_start: float,
    overlap_end: float,
    margin: float = 0.35,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Identify and remove acoustic duplicates at chunk seams caused by window overlap.
    
    Distinguishes acoustic duplicates (same sound transcribed by both overlapping chunks)
    from legitimate repetitions (sequential words spoken at different timestamps, e.g. 'धीरे धीरे').
    """
    if not words_prev or not words_next:
        return words_prev, words_next

    prev_res = list(words_prev)
    next_res = list(words_next)

    matched_prev_indices = set()
    matched_next_indices = set()

    tail_candidates = [
        (len(prev_res) - 1 - i, prev_res[len(prev_res) - 1 - i])
        for i in range(min(8, len(prev_res)))
    ]
    head_candidates = [
        (j, next_res[j])
        for j in range(min(8, len(next_res)))
    ]

    for p_idx, w_p in tail_candidates:
        st_p = w_p.get("start")
        en_p = w_p.get("end")
        if st_p is None or en_p is None:
            continue
        if en_p < overlap_start - margin:
            continue

        for n_idx, w_n in head_candidates:
            if n_idx in matched_next_indices or p_idx in matched_prev_indices:
                continue
            st_n = w_n.get("start")
            en_n = w_n.get("end")
            if st_n is None or en_n is None:
                continue
            if st_n > overlap_end + margin:
                continue

            if not are_seam_tokens_equivalent(w_p.get("word", ""), w_n.get("word", "")):
                continue

            # Temporal coincidence: do they occupy the same acoustic event?
            temporal_overlap = (en_p > st_n and en_n > st_p)
            close_starts = abs(st_p - st_n) <= 0.40
            
            # Legitimate sequential repetition check (speaker spoke the word twice sequentially)
            is_sequential_repetition = (st_n >= en_p - 0.05) and (st_n - st_p >= 0.35)

            if (temporal_overlap or close_starts) and not is_sequential_repetition:
                matched_prev_indices.add(p_idx)
                matched_next_indices.add(n_idx)

                is_p_zero = (w_p.get("alignment_status") == "uncertain_zero_duration") or abs(en_p - st_p) < 1e-4
                is_n_zero = (w_n.get("alignment_status") == "uncertain_zero_duration") or abs(en_n - st_n) < 1e-4

                if is_p_zero and not is_n_zero:
                    p_to_remove = p_idx
                    n_to_remove = None
                elif is_n_zero and not is_p_zero:
                    p_to_remove = None
                    n_to_remove = n_idx
                else:
                    # Both valid or both zero: keep w_n (has better right-context in chunk), drop w_p
                    p_to_remove = p_idx
                    n_to_remove = None

                if p_to_remove is not None:
                    prev_res[p_to_remove] = None
                if n_to_remove is not None:
                    next_res[n_to_remove] = None
                break

    clean_prev = [w for w in prev_res if w is not None]
    clean_next = [w for w in next_res if w is not None]
    return clean_prev, clean_next


class QwenLiveTranscriber:
    """Manages Qwen Hinglish inference with DPWordAligner timestamp extraction and validation guards."""

    def __init__(self, config: Optional[QwenTranscriptionConfig] = None):
        self.config = config or QwenTranscriptionConfig()
        self._qwen_model = None
        self._aligner = None

    def load_model(self):
        if self._qwen_model is None:
            logger.info(f"Loading Qwen Hinglish model '{self.config.model_id}' on {self.config.device}...")
            from run_qwen_validation import load_qwen_model
            self._qwen_model = load_qwen_model(self.config.model_id, self.config.max_new_tokens)
        if self._aligner is None:
            logger.info(f"Loading DPWordAligner ('{self.config.aligner_model_name}')...")
            self._aligner = DPWordAligner(model_name=self.config.aligner_model_name)
            self._aligner.load_model()

    def transcribe_and_align(
        self,
        samples: np.ndarray,
        metadata: AudioMetadata,
        audio_path: Optional[str] = None,
        progress_callback: Optional[Callable[[float, str], None]] = None,
    ) -> Dict[str, Any]:
        """Transcribe and align an audio waveform into clean ASR words with timestamps."""
        self.load_model()
        sr = metadata.sample_rate

        chunks = find_silence_aware_chunks(
            samples,
            sr=sr,
            target_chunk_sec=self.config.target_chunk_sec,
            min_chunk_sec=self.config.min_chunk_sec,
            max_chunk_sec=self.config.max_chunk_sec,
            overlap_sec=self.config.overlap_sec,
        )
        logger.info(f"Audio partitioned into {len(chunks)} silence-aware chunks: {chunks}")

        chunk_diagnostics: List[Dict[str, Any]] = []
        all_aligned_words: List[Dict[str, Any]] = []

        # We also need a temporary audio path for DPWordAligner if audio_path not supplied
        temp_wav_path = None
        if audio_path is None or not Path(audio_path).exists():
            import soundfile as sf
            import tempfile
            tf = tempfile.NamedTemporaryFile(suffix=".wav", delete=False)
            temp_wav_path = tf.name
            tf.close()
            sf.write(temp_wav_path, samples, sr)
            effective_audio_path = temp_wav_path
        else:
            effective_audio_path = str(audio_path)

        try:
            total_chunks = len(chunks)
            for chunk_idx, (st, en) in enumerate(chunks):
                if progress_callback:
                    pct = round((chunk_idx / total_chunks) * 0.75 * 100, 1)
                    progress_callback(pct, f"Transcribing chunk {chunk_idx + 1}/{total_chunks} ({st:.1f}s-{en:.1f}s)...")

                c_samples = samples[int(st * sr) : int(en * sr)]
                t_start = time.perf_counter()
                res = self._qwen_model.transcribe(
                    audio=(c_samples, sr),
                    language=None,
                    return_time_stamps=False,
                )
                chunk_text = getattr(res[0], "text", str(res[0])).strip()
                t_asr = time.perf_counter() - t_start

                # Align chunk tokens using DPWordAligner
                if progress_callback:
                    pct = round(((chunk_idx + 0.5) / total_chunks) * 0.75 * 100, 1)
                    progress_callback(pct, f"Aligning acoustic timestamps for chunk {chunk_idx + 1}...")

                tokens_in = [{"word": w} for w in chunk_text.split() if w.strip()]
                aligned_words, t_align = self._aligner.align_transcript_to_audio(
                    effective_audio_path,
                    tokens_in,
                    start_time=st,
                    end_time=en,
                    language_hint="hi",
                )

                chunk_diagnostics.append({
                    "chunk_index": chunk_idx,
                    "start_time": st,
                    "end_time": en,
                    "duration": round(en - st, 3),
                    "asr_time_seconds": round(t_asr, 2),
                    "alignment_time_seconds": round(t_align, 2),
                    "raw_text": chunk_text,
                    "word_count": len(tokens_in),
                })

                # Sanitize and validate every aligned word
                chunk_words: List[Dict[str, Any]] = []
                for word_entry in aligned_words:
                    word_str = word_entry.get("word", "").strip()
                    if not word_str:
                        continue

                    w_st = word_entry.get("start")
                    w_en = word_entry.get("end")
                    score = word_entry.get("alignment_score", 1.0)
                    status = word_entry.get("alignment_status", "aligned")

                    is_zero_dur = False
                    is_failed = (status == "failed") or (w_st is None or w_en is None)

                    if not is_failed and abs(w_en - w_st) < 1e-4:
                        is_zero_dur = True
                        status = "uncertain_zero_duration"

                    if is_failed:
                        status = "failed"

                    chunk_words.append({
                        "word": word_str,
                        "start": w_st,
                        "end": w_en,
                        "probability": score,
                        "alignment_status": status,
                        "review_required": is_zero_dur or is_failed,
                        "chunk_index": chunk_idx,
                    })

                # Deduplicate against previous chunk words if overlapping
                if chunk_idx > 0 and self.config.overlap_sec > 0:
                    prev_end = chunks[chunk_idx - 1][1]
                    curr_start = chunks[chunk_idx][0]
                    if curr_start < prev_end:
                        all_aligned_words, chunk_words = deduplicate_seam_words(
                            all_aligned_words,
                            chunk_words,
                            overlap_start=curr_start,
                            overlap_end=prev_end,
                        )

                all_aligned_words.extend(chunk_words)

        finally:
            if temp_wav_path and os.path.exists(temp_wav_path):
                try:
                    os.remove(temp_wav_path)
                except Exception:
                    pass

        # Step 1: Pre-validation to ensure initial intra-word consistency
        for w in all_aligned_words:
            st = w.get("start")
            en = w.get("end")
            if st is not None and en is not None:
                if st > en:
                    w["start"] = en
                    w["alignment_status"] = "uncertain_zero_duration"
                    w["review_required"] = True
                    w["uncertain_boundary_conflict"] = True

        # Step 2: Seam boundary resolution across chunk seams (guaranteeing start <= end)
        for i in range(len(all_aligned_words) - 1):
            w_curr = all_aligned_words[i]
            w_next = all_aligned_words[i + 1]

            st_c = w_curr.get("start")
            en_c = w_curr.get("end")
            st_n = w_next.get("start")
            en_n = w_next.get("end")

            if en_c is None or st_n is None or st_c is None or en_n is None:
                continue

            if en_c > st_n:
                # Overlap detected across chunk seam
                if st_n < st_c or en_n <= st_c:
                    # Boundary conflict: w_next starts before w_curr starts, or ends before w_curr starts.
                    # Chronological ordering across chunk seams is violated.
                    # Preserve best available valid timestamps without fabricating durations or inverting words.
                    w_curr["review_required"] = True
                    w_next["review_required"] = True
                    w_curr["uncertain_boundary_conflict"] = True
                    w_next["uncertain_boundary_conflict"] = True
                    if w_next.get("alignment_status") not in ("uncertain_zero_duration", "failed"):
                        w_next["alignment_status"] = "uncertain_boundary_conflict"

                    # Safeguard valid intervals
                    w_curr["end"] = max(w_curr["start"], w_curr["end"])
                    w_next["start"] = min(w_next["start"], w_next["end"])
                    continue

                # Standard resolvable overlap: st_c <= st_n < en_c
                # The overlap window is [st_n, min(en_c, en_n)]
                overlap_end = min(en_c, en_n)
                if overlap_end >= st_n:
                    mid = round((st_n + overlap_end) / 2.0, 3)

                    # Bound new_en_c between [st_c, en_c] to strictly prevent start > end on w_curr
                    new_en_c = max(st_c, min(en_c, mid))

                    # Bound new_st_n between [st_n, en_n] to strictly prevent start > end on w_next
                    new_st_n = min(en_n, max(st_n, mid))

                    # If bounded points still overlap, resolve without fabricating positive durations
                    if new_en_c > new_st_n:
                        if abs(en_n - st_n) < 1e-4:
                            new_en_c = max(st_c, min(en_c, st_n))
                            new_st_n = st_n
                        elif abs(en_c - st_c) < 1e-4:
                            new_en_c = en_c
                            new_st_n = min(en_n, max(st_n, en_c))
                        else:
                            clamp_pt = round((new_en_c + new_st_n) / 2.0, 3)
                            new_en_c = max(st_c, min(en_c, clamp_pt))
                            new_st_n = min(en_n, max(new_en_c, clamp_pt))

                    w_curr["end"] = new_en_c
                    w_next["start"] = new_st_n

                # Strictly maintain truthful zero-duration and review flags
                if abs(w_curr["end"] - w_curr["start"]) < 1e-4:
                    if w_curr.get("alignment_status") != "uncertain_boundary_conflict":
                        w_curr["alignment_status"] = "uncertain_zero_duration"
                    w_curr["review_required"] = True

                if abs(w_next["end"] - w_next["start"]) < 1e-4:
                    if w_next.get("alignment_status") != "uncertain_boundary_conflict":
                        w_next["alignment_status"] = "uncertain_zero_duration"
                    w_next["review_required"] = True

        # Safety post-condition: strictly assert start <= end for every word in output
        for w in all_aligned_words:
            if w.get("start") is not None and w.get("end") is not None:
                if w["start"] > w["end"]:
                    w["start"] = w["end"]
                    w["alignment_status"] = "uncertain_zero_duration"
                    w["review_required"] = True
                    w["uncertain_boundary_conflict"] = True

        # Recount zero-duration and failed-alignment after deduplication and seam-snapping
        zero_duration_count = sum(1 for w in all_aligned_words if w.get("alignment_status") == "uncertain_zero_duration")
        failed_alignment_count = sum(1 for w in all_aligned_words if w.get("alignment_status") == "failed")

        if progress_callback:
            progress_callback(90.0, "Running unified language attribution and smoothing...")

        return {
            "model": "qwen3-asr-0.6b-hinglish",
            "model_id": self.config.model_id,
            "text": " ".join(w["word"] for w in all_aligned_words).strip(),
            "words": all_aligned_words,
            "chunk_diagnostics": chunk_diagnostics,
            "zero_duration_count": zero_duration_count,
            "failed_alignment_count": failed_alignment_count,
            "total_chunks": len(chunks),
        }
