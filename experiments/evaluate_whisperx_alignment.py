"""Isolated experiment script to evaluate WhisperX alignment on Hindi-English code-switched audio.

This script does NOT modify the production pipeline or existing alignment logic.
It compares WhisperX against precomputed Whisper DTW alignment on the exact same
Qwen transcript excerpt.
"""

import io
import json
import os
import sys
import time
from pathlib import Path

# Fix stdout encoding for Windows
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")
sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding="utf-8")

# PyTorch compatibility shim for transformers ModelOutput pytree registration
import torch
if not hasattr(torch.utils._pytree, "register_pytree_node") and hasattr(torch.utils._pytree, "_register_pytree_node"):
    def _patched_register_pytree_node(typ, flatten_func, unflatten_func, **kwargs):
        return torch.utils._pytree._register_pytree_node(typ, flatten_func, unflatten_func)
    torch.utils._pytree.register_pytree_node = _patched_register_pytree_node

import whisperx

def run_whisperx_experiment(
    audio_path: str,
    transcript_words_path: str,
    output_dir: str,
    max_duration_sec: float = 22.0
):
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    
    # 1. Load exact Qwen transcript
    with open(transcript_words_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    qwen_words = data["words"] if "words" in data else data
    
    transcript_text = " ".join(w["word"] for w in qwen_words)
    print(f"Loaded {len(qwen_words)} transcript words across {max_duration_sec:.2f}s.")
    
    # 2. Load audio and slice to excerpt
    audio = whisperx.load_audio(audio_path)
    sr = 16000
    audio_excerpt = audio[:int(max_duration_sec * sr)]
    
    segments = [{"text": transcript_text, "start": 0.0, "end": max_duration_sec}]
    
    # 3. Load WhisperX Hindi alignment model
    print("Loading WhisperX Hindi alignment model (theainerd/Wav2Vec2-large-xlsr-hindi)...")
    t0_load = time.perf_counter()
    model_a_hi, meta_hi = whisperx.load_align_model(language_code="hi", device="cpu")
    t_load = time.perf_counter() - t0_load
    print(f"Model loaded in {t_load:.2f}s.")
    
    # 4. Perform alignment
    print("Running WhisperX forced alignment...")
    t0_align = time.perf_counter()
    res_hi = whisperx.align(
        segments,
        model_a_hi,
        meta_hi,
        audio_excerpt,
        device="cpu",
        return_char_alignments=False
    )
    t_align = time.perf_counter() - t0_align
    wx_words = res_hi.get("word_segments", [])
    print(f"Alignment completed in {t_align:.2f}s. Total aligned words: {len(wx_words)}.")
    
    # 5. Save WhisperX output
    wx_out_file = out_path / "whisperx_aligned_words.json"
    with open(wx_out_file, "w", encoding="utf-8") as f:
        json.dump({
            "model": "whisperx",
            "align_model": "theainerd/Wav2Vec2-large-xlsr-hindi",
            "audio_file": os.path.basename(audio_path),
            "duration_sec": max_duration_sec,
            "runtime_seconds": round(t_align, 3),
            "word_count": len(wx_words),
            "words": wx_words
        }, f, indent=2, ensure_ascii=False)
    print(f"WhisperX output saved to: {wx_out_file}")
    
    # 6. Save comparison
    comp_file = out_path / "alignment_comparison.json"
    comparison = []
    for i in range(len(qwen_words)):
        qw = qwen_words[i]
        wx = wx_words[i] if i < len(wx_words) else {}
        comparison.append({
            "word_index": i,
            "word": qw["word"],
            "dtw": {"start": qw.get("start"), "end": qw.get("end")},
            "whisperx": {"start": wx.get("start"), "end": wx.get("end"), "score": wx.get("score")}
        })
    with open(comp_file, "w", encoding="utf-8") as f:
        json.dump(comparison, f, indent=2, ensure_ascii=False)
    print(f"Side-by-side comparison saved to: {comp_file}")

if __name__ == "__main__":
    audio = r"C:\Users\DELL\Downloads\x8iijxwecf26knpc_svBQ4HYM.wav"
    transcript = r"C:\Users\DELL\.gemini\antigravity\brain\fc0887df-f01a-4d08-a22a-327b2a4a10c3\scratch\svBQ4HYM_22s_alignment.json"
    out_dir = r"outputs\experiments\whisperx_evaluation"
    run_whisperx_experiment(audio, transcript, out_dir, max_duration_sec=22.0)
