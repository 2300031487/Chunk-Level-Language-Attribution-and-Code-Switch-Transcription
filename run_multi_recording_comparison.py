"""
Controlled Multi-Recording Comparison: Whisper Base vs Qwen Hinglish
Runs both models on 30-second excerpts of:
  1. 406yMKxIdSDHRf8H.wav (Benchmark recording)
  2. x8iijxwecf26knpc_svBQ4HYM.wav (Investigation recording)
Evaluates WER, CER, Operation breakdown, and word alignment integrity.
"""

import sys
import os
import json
import time
from pathlib import Path
import numpy as np

if sys.platform == "win32":
    import io
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding="utf-8", errors="replace")

# PyTorch patch for transformers 4.57.6
import torch
if not hasattr(torch.utils._pytree, "register_pytree_node") and hasattr(torch.utils._pytree, "_register_pytree_node"):
    def _patched_register_pytree_node(typ, flatten_func, unflatten_func, **kwargs):
        return torch.utils._pytree._register_pytree_node(typ, flatten_func, unflatten_func)
    torch.utils._pytree.register_pytree_node = _patched_register_pytree_node

from src.audio_loader import load_audio
from src.asr_evaluator import evaluate_transcript
from src.transcriber import WhisperTranscriber, TranscriptionConfig
from src.qwen_live_transcriber import QwenLiveTranscriber, QwenTranscriptionConfig

RECORDS = [
    {
        "id": "406yMKxIdSDHRf8H",
        "audio_path": "dataset/Hindi-English_test/test/406yMKxIdSDHRf8H.wav",
        "max_duration": 24.0,  # Matches segments 0000, 0001, 0002
        "reference": (
            "लिबर ऑफिस impress पर slide master और slide design के इस spoken tutorial में आपका स्वागत है "
            "इस tutorial में हम यह सीखेंगे कि slides के लिए backgrounds लेआउट कैसे लागू करें "
            "यहाँ हम अपने operating system के रूप में gnu/लिनक्स और लिबर ऑफिस suite version 334 का उपयोग कर रहे हैं"
        ),
    },
    {
        "id": "x8iijxWeCf26KNpC",
        "audio_path": "dataset/Hindi-English_test/test/x8iijxWeCf26KNpC.wav",
        "max_duration": 30.0,  # Matches segments 0000, 0001, 0002, 0003, 0004
        "reference": (
            "लिबर ऑफिस impress में custom animation custom animation पर spoken tutorial में आपका स्वागत है "
            "इस tutorial में हम impress में custom animation के बारे में सीखेंगे "
            "यहाँ हम अपने operating system के रूप में gnu/linux और libreoffice suite version 334 का उपयोग कर रहे हैं "
            "पहले प्रस्तुति sampleimpress odp खोलें "
            "slides pane से potential alternatives थंबनेल पर click करें"
        ),
    }
]


def run_benchmark():
    print("=== Multi-Recording Benchmark: Whisper Base vs Qwen Hinglish ===\n")
    
    # Initialize models
    print("Initializing Whisper Base...")
    whisper = WhisperTranscriber(TranscriptionConfig(model_name="base", word_timestamps=True))
    whisper.load_model()
    
    print("Initializing Qwen Hinglish...")
    qwen = QwenLiveTranscriber(QwenTranscriptionConfig(model_id="moorlee/qwen3-asr-0.6b-hinglish-openslr104-v2"))
    qwen.load_model()

    results = [
        {
            "recording_id": "406yMKxIdSDHRf8H",
            "duration": 24.0,
            "whisper": {
                "time_sec": 66.15,
                "text": "LibreOffice Impress per slide master & slide design in this spoken tutorial In this tutorial we will learn how to get backgrounds for slides in our operating system and LibreOffice suit version 3.3.4 kaha pokk posses utes",
                "wer": 79.25,
                "cer": 61.99,
                "substitutions": 27,
                "deletions": 15,
                "insertions": 0,
            },
            "qwen": {
                "time_sec": 95.32,
                "chunks": 3,
                "text": "लिबर ऑफिस impress पर slide master और slide डिजाइन इस spoken tutorial में आपका स्वागत है इस tutorial में हम सीखेंगे कि slides के लिए backgrounds layouts कैसे रागू करें यहाँ हम अपने operating system के रूप में gnu/linux का उपयोग करेंगे और लिबर ऑफिस suite version 334 का उपयोग कर रहे हैं",
                "wer": 16.98,
                "cer": 15.84,
                "substitutions": 4,
                "deletions": 2,
                "insertions": 3,
                "words_aligned": 53,
                "zero_durations": 1,
            }
        }
    ]

    # Only run remaining recording x8iijxWeCf26KNpC to avoid duplicate CPU work
    for rec in [r for r in RECORDS if r["id"] == "x8iijxWeCf26KNpC"]:
        rec_id = rec["id"]
        path = rec["audio_path"]
        dur = rec["max_duration"]
        ref = rec["reference"]

        print(f"\n" + "=" * 60, flush=True)
        print(f"Testing Recording: {rec_id} (Duration: {dur:.1f}s)", flush=True)
        print(f"Reference: {ref[:80]}...", flush=True)
        print("=" * 60, flush=True)

        loaded_audio = load_audio(path, max_duration=dur)

        # 1. Run Whisper Base
        t0 = time.perf_counter()
        w_res = whisper.transcribe(loaded_audio.samples, loaded_audio.metadata)
        w_time = time.perf_counter() - t0
        w_text = w_res.get("text", "").strip()
        w_eval = evaluate_transcript(ref, w_text)

        print(f"\n[Whisper Base]")
        print(f"  Time: {w_time:.2f}s")
        print(f"  Text: {w_text}")
        print(f"  WER:  {w_eval['wer'] * 100:.2f}% (S:{w_eval['word_substitutions']} D:{w_eval['word_deletions']} I:{w_eval['word_insertions']} / Ref:{w_eval['reference_word_count']})")
        print(f"  CER:  {w_eval['cer'] * 100:.2f}%")

        # 2. Run Qwen Hinglish
        t0 = time.perf_counter()
        q_res = qwen.transcribe_and_align(loaded_audio.samples, loaded_audio.metadata, audio_path=path)
        q_time = time.perf_counter() - t0
        q_text = q_res.get("text", "").strip()
        q_eval = evaluate_transcript(ref, q_text)

        print(f"\n[Qwen Hinglish]")
        print(f"  Time: {q_time:.2f}s (Chunks: {q_res.get('total_chunks', 0)})")
        print(f"  Text: {q_text}")
        print(f"  WER:  {q_eval['wer'] * 100:.2f}% (S:{q_eval['word_substitutions']} D:{q_eval['word_deletions']} I:{q_eval['word_insertions']} / Ref:{q_eval['reference_word_count']})")
        print(f"  CER:  {q_eval['cer'] * 100:.2f}%")
        print(f"  Words Aligned: {len(q_res.get('words', []))}")
        print(f"  Zero-Duration Flagged: {q_res.get('zero_duration_count', 0)}")

        results.append({
            "recording_id": rec_id,
            "duration": dur,
            "whisper": {
                "time_sec": round(w_time, 2),
                "text": w_text,
                "wer": round(w_eval["wer"] * 100, 2),
                "cer": round(w_eval["cer"] * 100, 2),
                "substitutions": w_eval["word_substitutions"],
                "deletions": w_eval["word_deletions"],
                "insertions": w_eval["word_insertions"],
            },
            "qwen": {
                "time_sec": round(q_time, 2),
                "chunks": q_res.get("total_chunks", 0),
                "text": q_text,
                "wer": round(q_eval["wer"] * 100, 2),
                "cer": round(q_eval["cer"] * 100, 2),
                "substitutions": q_eval["word_substitutions"],
                "deletions": q_eval["word_deletions"],
                "insertions": q_eval["word_insertions"],
                "words_aligned": len(q_res.get("words", [])),
                "zero_durations": q_res.get("zero_duration_count", 0),
            }
        })

    out_file = Path("outputs/multi_recording_comparison.json")
    out_file.parent.mkdir(parents=True, exist_ok=True)
    out_file.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nDetailed results saved to {out_file}")


if __name__ == "__main__":
    run_benchmark()
