import os
import json
import time
import argparse
import sys
import psutil
from collections import defaultdict
import numpy as np

# Add src to path if needed
sys.path.append(os.path.join(os.path.dirname(__file__), "src"))
from word_alignment import DPWordAligner
import librosa

def parse_text_file(text_path: str, recording_id: str):
    # Groups words by segment_id
    segments_words = defaultdict(list)
    with open(text_path, "r", encoding="utf-8") as f:
        for line in f:
            parts = line.strip().split()
            if not parts:
                continue
            seg_id = parts[0]
            if f"_{recording_id}_" in seg_id:
                for i, w in enumerate(parts[1:]):
                    segments_words[seg_id].append({
                        "word": w,
                        "recording_id": recording_id,
                        "segment_id": seg_id,
                        "token_id": f"{seg_id}::tok_{i:04d}"
                    })
    return segments_words

def parse_segments_file(segments_path: str, recording_id: str):
    seg_times = {}
    with open(segments_path, "r", encoding="utf-8") as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) >= 4:
                seg_id, rec_id, start_t, end_t = parts[:4]
                if rec_id == recording_id:
                    seg_times[seg_id] = (float(start_t), float(end_t))
    return seg_times

def load_existing_timestamps(stage3_path: str, recording_id: str):
    path = os.path.join(stage3_path, f"{recording_id}_base.json")
    if not os.path.exists(path):
        return None
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    return data

def compare_timestamps(new_aligned, existing_data):
    if not existing_data: return None
    existing_words = []
    for s in existing_data.get("segments", []):
        for w in s.get("words", []):
            if "start" in w and "end" in w:
                existing_words.append(w)
                
    diffs = []
    for nw in new_aligned:
        if nw["start"] is None: continue
        # Find matching word sequentially
        for ew in existing_words:
            if ew["word"].lower().strip(" .,!?\"'") == nw["word"].lower().strip(" .,!?\"'"):
                diff = abs(nw["start"] - ew["start"])
                diffs.append(diff)
                existing_words.remove(ew)
                break
                
    if not diffs: return None
    
    return {
        "mean_diff": float(np.mean(diffs)),
        "median_diff": float(np.median(diffs)),
        "max_diff": float(np.max(diffs)),
        "within_50ms": float(np.mean([1 if d <= 0.05 else 0 for d in diffs]) * 100),
        "within_100ms": float(np.mean([1 if d <= 0.10 else 0 for d in diffs]) * 100),
        "within_200ms": float(np.mean([1 if d <= 0.20 else 0 for d in diffs]) * 100),
        "n_compared": len(diffs)
    }

def main():
    manifest_path = "outputs/independent_evaluation/partition_manifest.json"
    text_path = "dataset/Hindi-English_test/test/transcripts/text"
    segments_path = "dataset/Hindi-English_test/test/transcripts/segments"
    audio_dir = "dataset/Hindi-English_test/test"
    stage3_dir = "outputs/stage3"
    out_dir = "outputs/independent_evaluation/word_alignment"
    
    os.makedirs(out_dir, exist_ok=True)
    
    with open(manifest_path, "r", encoding="utf-8") as f:
        manifest = json.load(f)
        
    recording_ids = manifest["recording_ids"]
    
    aligner = DPWordAligner(model_name="base")
    
    batch_stats = {
        "recordings_requested": len(recording_ids),
        "recordings_processed": 0,
        "recordings_successful": 0,
        "recordings_failed": 0,
        "total_words": 0,
        "aligned_words": 0,
        "failed_words": 0,
        "total_runtime_s": 0.0,
        "recording_runtimes_s": {},
        "comparison": []
    }
    
    total_start = time.time()
    all_aligned_outputs = {}
    failure_examples = []
    
    for rid in recording_ids:
        print(f"Processing recording {rid}...")
        
        out_file = os.path.join(out_dir, f"{rid}_aligned.json")
        if os.path.exists(out_file):
            print(f"  Skipping {rid}, already processed.")
            # Read stats to include in summary
            with open(out_file, "r", encoding="utf-8") as f:
                aligned = json.load(f)
            
            batch_stats["recordings_processed"] += 1
            batch_stats["recordings_successful"] += 1
            batch_stats["total_words"] += len(aligned)
            n_aligned = sum(1 for w in aligned if w["alignment_status"] == "aligned")
            batch_stats["aligned_words"] += n_aligned
            batch_stats["failed_words"] += (len(aligned) - n_aligned)
            all_aligned_outputs[rid] = aligned
            
            existing = load_existing_timestamps(stage3_dir, rid)
            comp = compare_timestamps(aligned, existing)
            if comp:
                comp["recording_id"] = rid
                batch_stats["comparison"].append(comp)
            continue
            
        audio_path = os.path.join(audio_dir, f"{rid}.wav")
        if not os.path.exists(audio_path):
            print(f"  Missing audio file: {audio_path}")
            batch_stats["recordings_failed"] += 1
            continue
            
        segments_words = parse_text_file(text_path, rid)
        if not segments_words:
            print(f"  No transcript words found for {rid}.")
            batch_stats["recordings_failed"] += 1
            continue
            
        seg_times = parse_segments_file(segments_path, rid)
            
        batch_stats["recordings_processed"] += 1
        
        recording_aligned = []
        recording_total_words = 0
        recording_inf_time = 0.0
        
        try:
            for seg_id, words in segments_words.items():
                if seg_id not in seg_times:
                    print(f"  Missing segment time for {seg_id}")
                    continue
                start_t, end_t = seg_times[seg_id]
                recording_total_words += len(words)
                
                # DTW alignment cross-attention is limited to 30s chunks.
                # If a segment is slightly longer, whisper.log_mel_spectrogram padding may truncate or we need to handle it.
                # Usually MUCS segments are < 30s.
                
                aligned, inf_time = aligner.align_transcript_to_audio(
                    audio_path=audio_path,
                    transcript_words=words,
                    start_time=start_t,
                    end_time=end_t,
                    language_hint="hi"
                )
                
                recording_aligned.extend(aligned)
                recording_inf_time += inf_time
            
            batch_stats["recordings_successful"] += 1
            batch_stats["recording_runtimes_s"][rid] = recording_inf_time
            batch_stats["total_words"] += recording_total_words
            
            n_aligned = sum(1 for w in recording_aligned if w["alignment_status"] == "aligned")
            batch_stats["aligned_words"] += n_aligned
            batch_stats["failed_words"] += (recording_total_words - n_aligned)
            
            for w in recording_aligned:
                if w["alignment_status"] == "failed" and len(failure_examples) < 10:
                    failure_examples.append(w["word"])
            
            all_aligned_outputs[rid] = recording_aligned
            
            # Save per-recording JSON
            with open(os.path.join(out_dir, f"{rid}_aligned.json"), "w", encoding="utf-8") as f:
                json.dump(recording_aligned, f, indent=2, ensure_ascii=False)
                
            # Compare
            existing = load_existing_timestamps(stage3_dir, rid)
            comp = compare_timestamps(recording_aligned, existing)
            if comp:
                comp["recording_id"] = rid
                batch_stats["comparison"].append(comp)
                
        except Exception as e:
            print(f"  Failed processing {rid}: {e}")
            batch_stats["recordings_failed"] += 1
            
    batch_stats["total_runtime_s"] = time.time() - total_start
    batch_stats["alignment_success_rate"] = batch_stats["aligned_words"] / max(1, batch_stats["total_words"])
    batch_stats["cpu_info"] = f"{psutil.cpu_count()} cores, {psutil.virtual_memory().total / (1024**3):.1f} GB RAM"
    
    # Save batch summary
    with open(os.path.join(out_dir, "batch_summary.json"), "w", encoding="utf-8") as f:
        json.dump(batch_stats, f, indent=2)
        
    # Save manifest
    with open(os.path.join(out_dir, "alignment_manifest.json"), "w", encoding="utf-8") as f:
        json.dump({
            "recordings": list(all_aligned_outputs.keys()),
            "aligned_words": batch_stats["aligned_words"],
            "failed_words": batch_stats["failed_words"]
        }, f, indent=2)
        
    # Generate report
    report = f"""# Batch Word Alignment Report

## Overview
- Recordings requested: {batch_stats["recordings_requested"]}
- Recordings processed: {batch_stats["recordings_processed"]}
- Recordings successful: {batch_stats["recordings_successful"]}
- Recordings failed: {batch_stats["recordings_failed"]}

## Word Statistics
- Total words: {batch_stats["total_words"]}
- Aligned words: {batch_stats["aligned_words"]}
- Failed words: {batch_stats["failed_words"]}
- Alignment success rate: {batch_stats["alignment_success_rate"]:.2%}

## Performance
- Total runtime: {batch_stats["total_runtime_s"]:.2f}s
- CPU/RAM: {batch_stats["cpu_info"]}

### Runtime per recording (s)
"""
    for rid, rt in batch_stats["recording_runtimes_s"].items():
        report += f"- {rid}: {rt:.2f}s\n"
        
    report += "\n## Agreement with existing automatic timestamps\n"
    if batch_stats["comparison"]:
        for c in batch_stats["comparison"]:
            report += f"\n### {c['recording_id']}\n"
            report += f"- Compared words: {c['n_compared']}\n"
            report += f"- Mean absolute difference: {c['mean_diff']:.4f}s\n"
            report += f"- Median absolute difference: {c['median_diff']:.4f}s\n"
            report += f"- Max difference: {c['max_diff']:.4f}s\n"
            report += f"- Within 50ms: {c['within_50ms']:.1f}%\n"
            report += f"- Within 100ms: {c['within_100ms']:.1f}%\n"
            report += f"- Within 200ms: {c['within_200ms']:.1f}%\n"
    else:
        report += "No existing automatic timestamps found for comparison.\n"
        
    report += "\n## Failure Examples\n"
    for w in failure_examples:
        report += f"- {w}\n"
        
    with open(os.path.join(out_dir, "batch_report.md"), "w", encoding="utf-8") as f:
        f.write(report)
        
    print("Batch processing complete. Wrote outputs to", out_dir)

if __name__ == "__main__":
    main()
