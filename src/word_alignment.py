import difflib
import logging
import time
from typing import List, Dict, Any, Optional

import numpy as np
import whisper

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class DPWordAligner:
    """
    A compatible alternative to WhisperX/Wav2Vec2 CTC forced alignment.
    Because torchaudio is broken in this environment and WhisperX requires
    large monolingual models which fail on code-switched text, this aligner uses:
    1. A multilingual Whisper model (which inherently handles code-switching)
       to generate an ASR transcript with word-level timestamps via DTW cross-attention.
    2. Dynamic Programming (SequenceMatcher) to align the exact reference transcript 
       against the ASR transcript.
    3. Exact matches inherit the accurate DTW timestamp.
    4. Mismatches are explicitly flagged as 'failed' to prevent silent interpolation.
    """
    def __init__(self, model_name: str = "base"):
        self.model_name = model_name
        self.model = None

    def load_model(self):
        if self.model is None:
            logger.info(f"Loading Whisper {self.model_name} for alignment...")
            self.model = whisper.load_model(self.model_name)

    def align_transcript_to_audio(
        self,
        audio_path: str,
        transcript_words: List[Dict[str, Any]],
        start_time: float = 0.0,
        end_time: Optional[float] = None,
        language_hint: str = None
    ) -> List[Dict[str, Any]]:
        self.load_model()
        
        # Load audio chunk
        audio = whisper.load_audio(audio_path)
        sr = whisper.audio.SAMPLE_RATE
        
        start_sample = int(start_time * sr)
        end_sample = int(end_time * sr) if end_time else len(audio)
        chunk = audio[start_sample:end_sample]

        
        import whisper.timing as whisper_timing
        
        text = " ".join(w["word"] for w in transcript_words)
        tokenizer = whisper.tokenizer.get_tokenizer(self.model.is_multilingual, language=language_hint or "hi")
        tokens = tokenizer.encode(text)
        
        segments = [{
            "tokens": tokens,
            "text": text,
            "seek": 0,
            "start": start_time,
            "end": end_time if end_time else (start_time + len(chunk)/sr)
        }]
        mel = whisper.log_mel_spectrogram(chunk)
        mel_len = min(mel.shape[-1], whisper.audio.N_FRAMES)
        if mel.shape[-1] > whisper.audio.N_FRAMES:
            mel = mel[..., :whisper.audio.N_FRAMES]
        elif mel.shape[-1] < whisper.audio.N_FRAMES:
            mel = whisper.pad_or_trim(mel, whisper.audio.N_FRAMES)
            
        start_inference = time.time()
        whisper_timing.add_word_timestamps(
            segments=segments,
            model=self.model,
            tokenizer=tokenizer,
            mel=mel,
            num_frames=mel_len,
            last_speech_timestamp=min(len(chunk)/sr, 30.0)
        )
        inference_time = time.time() - start_inference
        
        aligned_results = []
        whisper_words = segments[0].get("words", [])
        
        # Whisper tokenizer might split our words slightly differently, 
        # but add_word_timestamps merges them into words based on spaces.
        # We match them sequentially. If lengths don't match, we fallback to DP.
        if len(whisper_words) == len(transcript_words):
            for orig, aw in zip(transcript_words, whisper_words):
                aligned_results.append({
                    "word": orig["word"],
                    "recording_id": orig.get("recording_id"),
                    "segment_id": orig.get("segment_id"),
                    "token_id": orig.get("token_id"),
                    "start": start_time + aw["start"],
                    "end": start_time + aw["end"],
                    "alignment_method": "whisper_dtw_forced_alignment",
                    "alignment_model": f"whisper_{self.model_name}",
                    "alignment_model_version": "openai-whisper",
                    "alignment_language": "multilingual_code_switched",
                    "alignment_score": aw.get("probability", 1.0),
                    "alignment_status": "aligned"
                })
        else:
            # Fallback DP alignment if word lengths mismatch due to tokenizer
            logger.warning(f"Tokenizer word count mismatch ({len(whisper_words)} vs {len(transcript_words)}), falling back to DP alignment.")
            ref_texts = [w["word"].lower().strip(" .,!?\"'") for w in transcript_words]
            asr_texts = [w["word"].lower().strip(" .,!?\"'") for w in whisper_words]
            
            sm = difflib.SequenceMatcher(None, ref_texts, asr_texts)
            for op, ref_i, ref_j, asr_i, asr_j in sm.get_opcodes():
                if op == 'equal':
                    for r_idx, a_idx in zip(range(ref_i, ref_j), range(asr_i, asr_j)):
                        orig = transcript_words[r_idx]
                        aw = whisper_words[a_idx]
                        aligned_results.append({
                            "word": orig["word"],
                            "recording_id": orig.get("recording_id"),
                            "segment_id": orig.get("segment_id"),
                            "token_id": orig.get("token_id"),
                            "start": start_time + aw["start"],
                            "end": start_time + aw["end"],
                            "alignment_method": "whisper_dtw_forced_alignment",
                            "alignment_model": f"whisper_{self.model_name}",
                            "alignment_model_version": "openai-whisper",
                            "alignment_language": "multilingual_code_switched",
                            "alignment_score": aw.get("probability", 1.0),
                            "alignment_status": "aligned"
                        })
                else:
                    for r_idx in range(ref_i, ref_j):
                        orig = transcript_words[r_idx]
                        aligned_results.append({
                            "word": orig["word"],
                            "recording_id": orig.get("recording_id"),
                            "segment_id": orig.get("segment_id"),
                            "token_id": orig.get("token_id"),
                            "start": None,
                            "end": None,
                            "alignment_method": "whisper_dtw_forced_alignment",
                            "alignment_model": f"whisper_{self.model_name}",
                            "alignment_model_version": "openai-whisper",
                            "alignment_language": "multilingual_code_switched",
                            "alignment_score": 0.0,
                            "alignment_status": "failed"
                        })
                    
        return aligned_results, inference_time
