import json
from pathlib import Path
from src.language_attribution_v2 import attribute_tokens
from src.language_sequence_smoothing import smooth_language_sequence, SmoothingConfig
from src.code_switch_detection import process_code_switches

def main():
    gold_path = Path("outputs/annotation_gold/preannotation_filled.json")
    out_dir = Path("outputs/stage4_smoothing")
    out_dir.mkdir(parents=True, exist_ok=True)
    
    doc = json.loads(gold_path.read_text(encoding="utf-8"))
    
    # Group tokens by segment
    segments = {}
    for t in doc.get("tokens", []):
        sid = t["segment_id"]
        if sid not in segments:
            segments[sid] = {"prediction": t["prediction"], "tokens": []}
        segments[sid]["tokens"].append(t)
        
    all_smoothed_results = []
    all_events = []
    examples = []
    
    # Statistics
    total_tokens = 0
    total_segments = len(segments)
    raw_hi_en = 0
    raw_en_hi = 0
    smooth_hi_en = 0
    smooth_en_hi = 0
    tokens_changed = 0
    
    config = SmoothingConfig() # using defaults
    
    for sid, seg_data in segments.items():
        v2_preds = attribute_tokens(seg_data["prediction"])
        
        words_for_smoothing = []
        idx_to_gold = {}
        for gold_token in seg_data["tokens"]:
            idx_str = gold_token["token_id"].split("::tok_")[-1]
            idx_to_gold[int(idx_str)] = gold_token
            
        for i, pred in enumerate(v2_preds):
            gold = idx_to_gold.get(i, {})
            start = gold.get("start")
            end = gold.get("end")
            words_for_smoothing.append({
                "word": pred["token"],
                "language": pred["language"],
                "confidence": pred["attribution_confidence"],
                "start": start,
                "end": end,
                "segment_id": sid,
                "position": i
            })
            
        total_tokens += len(words_for_smoothing)
        
        # 1. Raw boundary detection
        raw_res = process_code_switches(words_for_smoothing)
        raw_boundaries = raw_res["boundaries"]
        for b in raw_boundaries:
            if b["from_language"] == "hi" and b["to_language"] == "en":
                raw_hi_en += 1
            elif b["from_language"] == "en" and b["to_language"] == "hi":
                raw_en_hi += 1
                
        # 2. Apply smoothing
        smooth_res = smooth_language_sequence(words_for_smoothing, config)
        smoothed_words = smooth_res["smoothed_words"]
        events = smooth_res["events"]
        
        # 3. Smoothed boundary detection
        smooth_bounds_res = process_code_switches(smoothed_words)
        smoothed_boundaries = smooth_bounds_res["boundaries"]
        for b in smoothed_boundaries:
            if b["from_language"] == "hi" and b["to_language"] == "en":
                smooth_hi_en += 1
            elif b["from_language"] == "en" and b["to_language"] == "hi":
                smooth_en_hi += 1
                
        # Aggregate stats
        for e in events:
            tokens_changed += (e["end_index"] - e["start_index"] + 1)
            e["segment_id"] = sid
            all_events.append(e)
            
        all_smoothed_results.append({
            "segment_id": sid,
            "smoothed_words": smoothed_words
        })
        
        # Keep interesting examples
        if len(events) > 0 and len(examples) < 10:
            examples.append({
                "segment_id": sid,
                "text": seg_data["prediction"],
                "raw_sequence": [w["language"] for w in words_for_smoothing],
                "smoothed_sequence": [w["smoothed_language"] for w in smoothed_words],
                "changed_tokens": [
                    {
                        "word": w["word"],
                        "original": w["raw_language"],
                        "smoothed": w["smoothed_language"],
                        "confidence": w["confidence"]
                    }
                    for w in smoothed_words if w["raw_language"] != w["smoothed_language"]
                ],
                "events": events
            })

    # Save outputs
    (out_dir / "smoothing_results.json").write_text(json.dumps(all_smoothed_results, indent=2, ensure_ascii=False), encoding="utf-8")
    (out_dir / "smoothing_events.json").write_text(json.dumps(all_events, indent=2, ensure_ascii=False), encoding="utf-8")
    (out_dir / "representative_examples.json").write_text(json.dumps(examples, indent=2, ensure_ascii=False), encoding="utf-8")
    
    # Summary
    summary = (
        f"Stage 4: Language Sequence Smoothing Summary\n"
        f"=================================================\n"
        f"Boundary ground truth is not available for the current 200-token evaluation subset; transition counts are descriptive only.\n\n"
        f"Configuration:\n"
        f"  max_isolated_run_length: {config.max_isolated_run_length}\n"
        f"  minimum_neighbor_agreement: {config.minimum_neighbor_agreement}\n"
        f"  minimum_confidence_to_preserve_switch: {config.minimum_confidence_to_preserve_switch}\n"
        f"  allow_single_token_switch: {config.allow_single_token_switch}\n"
        f"  handle_other_tokens: {config.handle_other_tokens}\n\n"
        f"Statistics:\n"
        f"  Total Tokens Processed: {total_tokens}\n"
        f"  Total Segments Processed: {total_segments}\n"
        f"  Tokens Changed: {tokens_changed}\n"
        f"  Smoothing Events: {len(all_events)}\n\n"
        f"Raw Switches:\n"
        f"  hi -> en: {raw_hi_en}\n"
        f"  en -> hi: {raw_en_hi}\n"
        f"  Total Raw Transitions: {len(all_boundaries) if 'all_boundaries' in locals() else (raw_hi_en + raw_en_hi)}\n\n"
        f"Smoothed Switches:\n"
        f"  hi -> en: {smooth_hi_en}\n"
        f"  en -> hi: {smooth_en_hi}\n"
        f"  Total Smoothed Transitions: {smooth_hi_en + smooth_en_hi}\n\n"
        f"Net Reduction in Transitions: {(raw_hi_en + raw_en_hi) - (smooth_hi_en + smooth_en_hi)}\n"
    )
    
    (out_dir / "summary.txt").write_text(summary, encoding="utf-8")
    
    print(f"Tokens changed: {tokens_changed}")
    print(f"Smoothing events: {len(all_events)}")
    print(f"Results saved to {out_dir}")

if __name__ == '__main__':
    main()
