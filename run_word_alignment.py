import json
import os
from pathlib import Path
import time
import numpy as np
import logging

from src.word_alignment import DPWordAligner

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def main():
    recording_id = "406yMKxIdSDHRf8H"
    audio_path = f"dataset/Hindi-English_test/test/{recording_id}.wav"
    duration = 30.0

    logger.info(f"Starting pilot on {recording_id} (duration {duration}s)")

    # Load original transcript segments
    # Actually, we can parse `dataset/Hindi-English_test/test/transcripts/text`
    # and map to `segments` file to find those under 30s.
    seg_file = "dataset/Hindi-English_test/test/transcripts/segments"
    text_file = "dataset/Hindi-English_test/test/transcripts/text"
    
    seg_to_times = {}
    with open(seg_file, "r", encoding="utf-8") as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) >= 4 and parts[1] == recording_id:
                start = float(parts[2])
                end = float(parts[3])
                if start < duration:
                    seg_to_times[parts[0]] = (start, min(end, duration))
                    
    transcript_words = []
    with open(text_file, "r", encoding="utf-8") as f:
        for line in f:
            parts = line.strip().split(maxsplit=1)
            if len(parts) == 2 and parts[0] in seg_to_times:
                seg_id = parts[0]
                words = parts[1].split()
                for i, w in enumerate(words):
                    transcript_words.append({
                        "recording_id": recording_id,
                        "segment_id": seg_id,
                        "token_id": f"{seg_id}::tok_{i:04d}",
                        "word": w
                    })

    logger.info(f"Loaded {len(transcript_words)} target transcript words.")

    aligner = DPWordAligner(model_name="base")
    aligned_words, inference_time = aligner.align_transcript_to_audio(
        audio_path=audio_path,
        transcript_words=transcript_words,
        start_time=0.0,
        end_time=duration,
        language_hint="hi"
    )

    # Calculate stats
    aligned_count = sum(1 for w in aligned_words if w["alignment_status"] == "aligned")
    failed_count = sum(1 for w in aligned_words if w["alignment_status"] == "failed")
    
    logger.info(f"Alignment complete: {aligned_count} aligned, {failed_count} failed in {inference_time:.2f}s")

    # Compare against existing stage 3 timestamps
    existing_path = Path("outputs/stage3/406yMKxIdSDHRf8H_base.json")
    diffs = []
    if existing_path.exists():
        existing_data = json.loads(existing_path.read_text("utf-8"))
        # Flatten existing words
        existing_words = []
        for seg in existing_data.get("segments", []):
            if seg.get("start", 0) < duration:
                for w in seg.get("words", []):
                    # Remove punctuation to match exactly
                    clean_w = w["word"].lower().strip(".,!?\"'")
                    existing_words.append((clean_w, w.get("start")))
                    
        # Match by text sequence
        idx_ext = 0
        for aw in aligned_words:
            if aw["alignment_status"] == "aligned" and aw["start"] is not None:
                aw_clean = aw["word"].lower().strip(".,!?\"'")
                # Find matching word in nearby existing
                for i in range(idx_ext, min(idx_ext+5, len(existing_words))):
                    if existing_words[i][0] == aw_clean:
                        e_start = existing_words[i][1]
                        if e_start is not None:
                            diffs.append(abs(aw["start"] - e_start))
                        idx_ext = i + 1
                        break
                        
    out_dir = Path("outputs/word_alignment_pilot")
    out_dir.mkdir(parents=True, exist_ok=True)
    
    with open(out_dir / "aligned_words.json", "w", encoding="utf-8") as f:
        json.dump(aligned_words, f, indent=2, ensure_ascii=False)
        
    summary = {
        "num_words": len(aligned_words),
        "aligned_words": aligned_count,
        "partial_words": 0, # DP aligner doesn't do partial currently
        "failed_words": failed_count,
        "alignment_method": "whisper_dtw_text_dp",
        "alignment_models": ["whisper_base"],
        "runtime_seconds": inference_time,
    }
    with open(out_dir / "alignment_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    with open(out_dir / "alignment_report.md", "w", encoding="utf-8") as f:
        f.write("# Word Alignment Pilot Report\n\n")
        f.write(f"- Runtime: {inference_time:.2f}s\n")
        f.write(f"- CPU/RAM: Practical on CPU (Whisper base). Torchaudio CTC avoided due to environment incompatibilities.\n")
        f.write(f"- Model download size: None (reused cached Whisper base model).\n")
        f.write(f"- Number of words: {len(aligned_words)}\n")
        f.write(f"- Aligned words: {aligned_count}\n")
        f.write(f"- Failed words: {failed_count}\n")
        
        if diffs:
            f.write("\n## Agreement with existing automatic timestamps\n")
            f.write(f"- Mean absolute difference: {np.mean(diffs):.4f}s\n")
            f.write(f"- Median absolute difference: {np.median(diffs):.4f}s\n")
            f.write(f"- Max difference: {np.max(diffs):.4f}s\n")
            f.write(f"- Percentage within 50ms: {sum(1 for d in diffs if d <= 0.05)/len(diffs)*100:.1f}%\n")
            f.write(f"- Percentage within 100ms: {sum(1 for d in diffs if d <= 0.10)/len(diffs)*100:.1f}%\n")
            f.write(f"- Percentage within 200ms: {sum(1 for d in diffs if d <= 0.20)/len(diffs)*100:.1f}%\n")
            
        f.write("\n## Example Aligned Words\n")
        for w in aligned_words[:5]:
            f.write(f"- {w['word']}: {w.get('start')} -> {w.get('end')} [{w['alignment_status']}]\n")
            
        f.write("\n## Failure Cases\n")
        fails = [w for w in aligned_words if w["alignment_status"] == "failed"]
        for w in fails[:5]:
            f.write(f"- {w['word']}\n")

if __name__ == "__main__":
    main()
