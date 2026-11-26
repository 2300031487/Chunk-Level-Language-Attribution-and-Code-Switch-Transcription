"""Phase E: Unified Pipeline Integration & Provenance.

This module connects ASR output -> V2 Attribution -> Smoothing -> 
Calibration -> Boundary Detection into a single reproducible pipeline.
"""

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional
from collections import Counter
import datetime

# Import frozen algorithms
from src.language_attribution_v2 import attribute_tokens
from src.language_sequence_smoothing import smooth_language_sequence, SmoothingConfig
from src.code_switch_detection import process_code_switches
from src.confidence_calibration import ConfidenceCalibrator, CalibrationConfig

@dataclass
class PipelineConfig:
    """Configuration for the unified pipeline."""
    smoothing: SmoothingConfig = field(default_factory=SmoothingConfig)
    calibration: CalibrationConfig = field(default_factory=CalibrationConfig)
    calibrator: Optional[ConfidenceCalibrator] = None
    language_collapse_threshold: float = 0.95  # If a single language > 95% of tokens, flag collapse
    unsafe_uncertainty_threshold: float = 0.40 # If uncertainty > 40%, flag review
    min_collapse_sequence_length: int = 5      # Don't trigger collapse on very short utterances
    # Transcript-quality guard configuration (low word density / acoustic gaps):
    min_duration_for_density_check: float = 30.0  # Only evaluate on audio >= 30.0s to avoid false positives on short answers
    low_density_threshold_wps: float = 0.50       # Flag if word density < 0.50 w/s (typical speech is 1.5-3.5 w/s)
    extreme_low_density_wps: float = 0.35         # Severe depletion threshold (e.g. 46 words in 170s = 0.27 w/s)
    max_timestamp_gap_seconds: float = 20.0       # Suspicious if continuous inter-word gap >= 20.0s indicating missing speech

class UnifiedPipeline:
    def __init__(self, config: PipelineConfig = None):
        self.config = config or PipelineConfig()
        self.calibrator = self.config.calibrator or ConfidenceCalibrator(self.config.calibration)
        
    def run_from_asr(self, asr_words: List[Dict[str, Any]], audio_meta: Dict[str, Any] = None) -> Dict[str, Any]:
        """Run the pipeline from precomputed ASR word records.
        
        Args:
            asr_words: List of dicts, each with at least 'word', 'start', 'end'.
            audio_meta: Optional metadata about the audio source.
            
        Returns:
            A unified pipeline result dictionary.
        """
        timestamp_now = datetime.datetime.utcnow().isoformat()
        
        provenance = {
            "pipeline_version": "1.0.0",
            "execution_timestamp": timestamp_now,
            "input_source": audio_meta or {},
            "stages": {
                "asr": {"status": "loaded_from_cache"},
                "attribution": {"status": "executed", "version": "v2"},
                "smoothing": {"status": "executed"},
                "calibration": {"status": "executed"},
                "boundary_detection": {"status": "executed"}
            },
            "smoothing_config": self.config.smoothing.__dict__,
            "calibration_config": self.config.calibration.__dict__
        }
        
        # 1. Attribution (V2)
        try:
            text = " ".join(w["word"] for w in asr_words) if asr_words else ""
            v2_preds = attribute_tokens(text)
        except Exception as e:
            return self._fail_safely("attribution", str(e), provenance)
            
        # Merge ASR timestamps with V2 predictions
        merged_words = []
        for i, (asr_w, v2_w) in enumerate(zip(asr_words, v2_preds)):
            merged = dict(asr_w)
            orig_word = asr_w.get("word", "")
            asr_conf = asr_w.get("probability", asr_w.get("confidence", None))
            merged.update(v2_w)
            merged["word_index"] = i
            merged["original_word"] = orig_word
            merged["asr_confidence"] = asr_conf

            # Display word assignment:
            # If display_word is set on v2_w, use it for display/word
            if v2_w.get("display_word"):
                merged["word"] = v2_w["display_word"]
            elif v2_w.get("devanagari") and not v2_w.get("ambiguous", False) and v2_w.get("language") == "hi":
                merged["word"] = v2_w["devanagari"]
            else:
                merged["word"] = orig_word

            st = asr_w.get("start")
            en = asr_w.get("end")
            merged["duration"] = (en - st) if (en is not None and st is not None) else 0.0
            merged_words.append(merged)
            
        # 2. Smoothing (Phase C)
        try:
            smooth_res = smooth_language_sequence(merged_words, self.config.smoothing)
            smoothed_words = smooth_res["smoothed_words"]
            smoothing_events = smooth_res["events"]
        except Exception as e:
            return self._fail_safely("smoothing", str(e), provenance, merged_words)
            
        # Create event lookup by token index
        event_by_idx = {}
        for ev in smoothing_events:
            # We assign an ID to the event
            ev["smoothing_event_id"] = f"smooth_{ev['start_index']}_{ev['end_index']}"
            for idx in range(ev["start_index"], ev["end_index"] + 1):
                event_by_idx[idx] = ev["smoothing_event_id"]
                
        # 3. Calibration (Phase D)
        try:
            calibrated_words = []
            for w in smoothed_words:
                cw = self.calibrator.process_token(w)
                if w["word_index"] in event_by_idx:
                    cw["smoothing_applied"] = True
                    cw["smoothing_event_id"] = event_by_idx[w["word_index"]]
                else:
                    cw["smoothing_applied"] = False
                    cw["smoothing_event_id"] = None
                    
                # NT-4: Unsafe confidence / Ambiguity detection
                # Trigger human-review policy if intrinsically ambiguous, highly uncertain, or review flagged
                if cw.get("ambiguous", False) or cw.get("uncertainty", 0.0) > self.config.unsafe_uncertainty_threshold or w.get("review_required", False):
                    cw["review_required"] = True
                    
                calibrated_words.append(cw)
        except Exception as e:
            return self._fail_safely("calibration", str(e), provenance, smoothed_words)
            
        # 4. Boundary & Chunk Detection (Phase B)
        # We pass calibrated_words. The 'language' key is the smoothed language, 
        # which is what process_code_switches uses to build chunks.
        try:
            boundary_res = process_code_switches(calibrated_words)
            chunks = boundary_res["chunks"]
            boundaries = boundary_res["boundaries"]
            
            # Augment boundaries with word indices for provenance (compatibility adapter)
            for i, b in enumerate(boundaries):
                b["boundary_id"] = f"bnd_{i:03d}"
                b["left_word_index"] = chunks[i]["word_indices"][-1]
                b["right_word_index"] = chunks[i+1]["word_indices"][0]
        except Exception as e:
            return self._fail_safely("boundary_detection", str(e), provenance, calibrated_words)
            
        # 5. Build Unified Chunks with Aggregated Confidence & Review Status
        for i, chunk in enumerate(chunks):
            chunk["chunk_id"] = f"chunk_{i:03d}"
            idx_list = chunk["word_indices"]
            
            # Aggregate stats
            confidences = [calibrated_words[idx]["calibrated_confidence"] for idx in idx_list]
            uncertainties = [calibrated_words[idx]["uncertainty"] for idx in idx_list]
            review_flags = [calibrated_words[idx]["review_required"] for idx in idx_list]
            
            chunk["chunk_mean_calibrated_confidence"] = sum(confidences) / len(confidences) if confidences else 0.0
            chunk["chunk_min_calibrated_confidence"] = min(confidences) if confidences else 0.0
            chunk["chunk_mean_uncertainty"] = sum(uncertainties) / len(uncertainties) if uncertainties else 0.0
            # Chunk requires review if ANY word in it requires review, or if chunk itself flagged
            chunk["review_required"] = chunk.get("review_required", False) or any(review_flags)
            if chunk.get("uncertain_boundary_conflict") or any(calibrated_words[idx].get("uncertain_boundary_conflict", False) for idx in idx_list):
                chunk["uncertain_boundary_conflict"] = True
            # Ensure chunk text and word count strictly reflect underlying final calibrated words
            chunk["text"] = " ".join(calibrated_words[idx]["word"] for idx in idx_list if calibrated_words[idx].get("word"))
            chunk["word_count"] = len(idx_list)
            word_langs = [calibrated_words[idx].get("smoothed_language", calibrated_words[idx].get("language")) for idx in idx_list]
            chunk["word_languages"] = word_langs
            chunk["language_distribution"] = dict(Counter(word_langs))
            chunk["has_other_tokens"] = any(l not in ("hi", "en") for l in word_langs)
            
        # Assign chunk info and boundary info back to words for unified schema
        chunk_by_idx = {}
        for chunk in chunks:
            for idx in chunk["word_indices"]:
                chunk_by_idx[idx] = chunk["chunk_id"]
                
        boundary_left_indices = {b["left_word_index"] for b in boundaries if b.get("left_word_index") is not None}
        boundary_right_indices = {b["right_word_index"] for b in boundaries if b.get("right_word_index") is not None}
        
        for w in calibrated_words:
            idx = w["word_index"]
            w["chunk_id"] = chunk_by_idx.get(idx)
            w["boundary_before"] = idx in boundary_right_indices
            w["boundary_after"] = idx in boundary_left_indices
            
        # NT-1: Global Language Collapse Detection
        pipeline_status = "success"
        if len(calibrated_words) >= self.config.min_collapse_sequence_length:
            lang_counts = {}
            for w in calibrated_words:
                lang = w["smoothed_language"]
                if lang in {"hi", "en"}:
                    lang_counts[lang] = lang_counts.get(lang, 0) + 1
            
            if lang_counts:
                max_lang = max(lang_counts.values())
                if (max_lang / len(calibrated_words)) > self.config.language_collapse_threshold:
                    # System detected language collapse
                    pipeline_status = "degraded_collapse"
                    provenance["stages"]["collapse_detection"] = {
                        "status": "failed",
                        "error": "Global language collapse detected (>95% single language)"
                    }
                    # Recovery/Safe fallback behavior: force human review on all chunks
                    for c in chunks:
                        c["review_required"] = True
                    for w in calibrated_words:
                        w["review_required"] = True

        # Transcript-Quality Guard: Low Word Density / Acoustic Coverage Gaps
        # Check audio duration from audio_meta or word timestamp bounds.
        audio_dur = None
        if audio_meta and isinstance(audio_meta, dict):
            audio_dur = audio_meta.get("duration")
        if audio_dur is None and calibrated_words:
            valid_ends = [w["end"] for w in calibrated_words if w.get("end") is not None]
            if valid_ends:
                audio_dur = max(valid_ends)

        if audio_dur is not None and audio_dur >= self.config.min_duration_for_density_check:
            word_density = len(calibrated_words) / audio_dur if audio_dur > 0 else 0.0

            # Calculate maximum inter-word acoustic timestamp gap
            timestamped_words = [
                w for w in calibrated_words
                if w.get("start") is not None and w.get("end") is not None
            ]
            max_gap = 0.0
            if len(timestamped_words) >= 2:
                sorted_tw = sorted(timestamped_words, key=lambda x: x["start"])
                for i in range(len(sorted_tw) - 1):
                    gap = sorted_tw[i + 1]["start"] - sorted_tw[i]["end"]
                    if gap > max_gap:
                        max_gap = gap
            elif len(timestamped_words) == 1:
                single_dur = timestamped_words[0]["end"] - timestamped_words[0]["start"]
                max_gap = max(0.0, audio_dur - single_dur)
            elif len(calibrated_words) == 0:
                max_gap = audio_dur

            # Conservative condition to avoid false positives for recordings with natural pauses:
            # Degraded status triggers ONLY if word density is suspiciously low (< threshold, e.g. 0.50 w/s)
            # AND either:
            # 1. A major continuous acoustic gap exists (>= max_timestamp_gap_seconds, e.g. 20.0s), OR
            # 2. Word density is severely depleted (< extreme_low_density_wps, e.g. 0.35 w/s).
            is_suspicious_gap = max_gap >= self.config.max_timestamp_gap_seconds
            is_extremely_depleted = word_density < self.config.extreme_low_density_wps

            if word_density < self.config.low_density_threshold_wps and (is_suspicious_gap or is_extremely_depleted):
                if pipeline_status == "success":
                    pipeline_status = "degraded_low_density"
                provenance["stages"]["quality_guard"] = {
                    "status": "warning",
                    "reason": "Suspiciously low word density or major timestamp gap detected",
                    "word_density_wps": round(word_density, 3),
                    "max_timestamp_gap_seconds": round(max_gap, 2),
                    "audio_duration_seconds": round(audio_dur, 2),
                    "threshold_wps": self.config.low_density_threshold_wps,
                    "max_gap_threshold_seconds": self.config.max_timestamp_gap_seconds,
                }
                for c in chunks:
                    c["review_required"] = True
                for w in calibrated_words:
                    w["review_required"] = True
            
        # Validation checks
        try:
            self._validate_pipeline_result(calibrated_words, chunks, boundaries)
        except AssertionError as e:
            return self._fail_safely("validation", str(e), provenance, calibrated_words)
            
        return {
            "pipeline_version": "1.0.0",
            "pipeline_status": pipeline_status,
            "source": audio_meta or {},
            "provenance": provenance,
            "words": calibrated_words,
            "chunks": chunks,
            "boundaries": boundaries,
            "smoothing_events": smoothing_events,
            "summary": {
                "num_words": len(calibrated_words),
                "num_chunks": len(chunks),
                "num_boundaries": len(boundaries),
                "num_hi_words": sum(1 for w in calibrated_words if w.get("smoothed_language") == "hi"),
                "num_en_words": sum(1 for w in calibrated_words if w.get("smoothed_language") == "en"),
                "num_other_words": sum(1 for w in calibrated_words if w.get("smoothed_language") not in ("hi", "en")),
                "num_smoothed_words": sum(1 for w in calibrated_words if w["smoothing_applied"]),
                "num_review_words": sum(1 for w in calibrated_words if w["review_required"]),
                "num_review_chunks": sum(1 for c in chunks if c["review_required"])
            }
        }
        
    def _fail_safely(self, failed_stage: str, error_msg: str, provenance: Dict[str, Any], partial_words: List = None) -> Dict[str, Any]:
        if "stages" not in provenance:
            provenance["stages"] = {}
        if failed_stage not in provenance["stages"]:
            provenance["stages"][failed_stage] = {}
            
        provenance["stages"][failed_stage]["status"] = "failed"
        provenance["stages"][failed_stage]["error"] = error_msg
        
        return {
            "pipeline_version": "1.0.0",
            "pipeline_status": "partial_failure",
            "failed_stage": failed_stage,
            "error_message": error_msg,
            "provenance": provenance,
            "words": partial_words or [],
            "chunks": [],
            "boundaries": [],
            "smoothing_events": [],
            "summary": {}
        }
        
    def _validate_pipeline_result(self, words: List[Dict], chunks: List[Dict], boundaries: List[Dict]):
        # 1. Word indices are unique and continuous
        indices = [w["word_index"] for w in words]
        if indices:
            assert len(indices) == len(set(indices)), "Word indices are not unique"
            assert indices == list(range(indices[0], indices[-1] + 1)), "Word indices are not continuous"
            
        for w in words:
            start = w.get("start")
            end = w.get("end")
            if start is not None and end is not None:
                assert start <= end, f"Invalid timestamp start > end for word {w['word_index']}"
            assert "raw_language" in w, "raw_language missing"
            assert "smoothed_language" in w, "smoothed_language missing"
            assert "calibrated_confidence" in w, "calibrated_confidence missing"
            
        # 3. Chunks reference valid indices and satisfy start <= end
        idx_set = set(indices)
        for c in chunks:
            for idx in c["word_indices"]:
                assert idx in idx_set, f"Chunk {c['chunk_id']} references invalid word index {idx}"
            c_start = c.get("start")
            c_end = c.get("end")
            if c_start is not None and c_end is not None:
                assert c_start <= c_end, f"Invalid chunk timestamp start > end for chunk {c.get('chunk_id')}: {c_start} > {c_end}"
