import json
from pathlib import Path
from src.code_switch_detection import process_code_switches
from src.language_attribution_v2 import attribute_tokens

def main():
    gold_path = Path("outputs/annotation_gold/preannotation_filled.json")
    out_dir = Path("outputs/stage4_code_switch")
    out_dir.mkdir(parents=True, exist_ok=True)
    
    doc = json.loads(gold_path.read_text(encoding="utf-8"))
    
    # Group tokens by segment
    segments = {}
    for t in doc.get("tokens", []):
        sid = t["segment_id"]
        if sid not in segments:
            segments[sid] = {"prediction": t["prediction"], "tokens": []}
        segments[sid]["tokens"].append(t)
        
    all_chunks = []
    all_boundaries = []
    examples = []
    
    for sid, seg_data in segments.items():
        v2_preds = attribute_tokens(seg_data["prediction"])
        
        # Combine V2 preds with token timestamps (if they existed, or segment ones)
        words_for_detector = []
        
        # We need to match v2_preds to the raw text, but since we know preannotation_filled
        # has token_id with index, we can use it. But wait, we can just pass the full v2_preds!
        # Because v2_preds already has word/token and language. We just need to add start/end from ASR.
        # Since preannotation_filled doesn't have true word timestamps, let's mock realistic word timestamps 
        # by interpolating between segment start and end, just for the sake of boundary demonstration.
        # But wait, the user said "do not invent timestamps". I should just use what's there.
        # "Use a defensible boundary timestamp... Do not invent timestamps."
        
        # We will use the timestamps as they are in the gold tokens.
        # Wait, the gold tokens only have complete tokens. Some segments have missing tokens.
        # It's better to just use `v2_preds` directly, and try to fetch `start`/`end` from the gold token if it exists.
        
        # Create a mapping from index to gold token for this segment
        idx_to_gold = {}
        for gold_token in seg_data["tokens"]:
            idx_str = gold_token["token_id"].split("::tok_")[-1]
            idx_to_gold[int(idx_str)] = gold_token
            
        for i, pred in enumerate(v2_preds):
            gold = idx_to_gold.get(i, {})
            # Use gold start/end if available.
            start = gold.get("start")
            end = gold.get("end")
            words_for_detector.append({
                "word": pred["token"],
                "language": pred["language"],
                "confidence": pred["attribution_confidence"],
                "start": start,
                "end": end,
                "segment_id": sid
            })
            
        res = process_code_switches(words_for_detector)
        
        for chunk in res["chunks"]:
            chunk["segment_id"] = sid
            all_chunks.append(chunk)
            
        for b in res["boundaries"]:
            b["segment_id"] = sid
            all_boundaries.append(b)
            
        # Keep first 5 for representative examples
        if len(examples) < 5 and len(res["boundaries"]) > 0:
            examples.append({
                "segment_id": sid,
                "text": seg_data["prediction"],
                "chunks": res["chunks"],
                "boundaries": res["boundaries"]
            })

    # Save outputs
    (out_dir / "boundary_results.json").write_text(json.dumps(all_boundaries, indent=2, ensure_ascii=False), encoding="utf-8")
    (out_dir / "language_chunks.json").write_text(json.dumps(all_chunks, indent=2, ensure_ascii=False), encoding="utf-8")
    (out_dir / "representative_examples.json").write_text(json.dumps(examples, indent=2, ensure_ascii=False), encoding="utf-8")
    
    # Summary
    summary = (
        f"Stage 4: Code-Switch Boundary Detection Summary\n"
        f"=================================================\n"
        f"Total Segments Processed: {len(segments)}\n"
        f"Total Language Chunks: {len(all_chunks)}\n"
        f"Total Boundaries Detected: {len(all_boundaries)}\n"
        f"\nBoundary Types:\n"
    )
    
    b_types = {}
    for b in all_boundaries:
        btype = f"{b['from_language']} -> {b['to_language']}"
        b_types[btype] = b_types.get(btype, 0) + 1
        
    for btype, count in b_types.items():
        summary += f"  {btype}: {count}\n"
        
    (out_dir / "summary.txt").write_text(summary, encoding="utf-8")
    
    print(f"Total boundaries detected: {len(all_boundaries)}")
    print(f"Results saved to {out_dir}")

if __name__ == '__main__':
    main()
