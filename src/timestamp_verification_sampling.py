import json
import random
from pathlib import Path
from collections import defaultdict

def create_timestamp_verification_sample():
    alignment_dir = Path("outputs/independent_evaluation/word_alignment")
    out_manifest = Path("outputs/independent_evaluation/timestamp_verification_manifest.json")
    
    if not alignment_dir.exists():
        raise FileNotFoundError("Alignment directory not found.")
        
    all_alignments = []
    for f in alignment_dir.glob("*_aligned.json"):
        alignments = json.loads(f.read_text("utf-8"))
        all_alignments.extend(alignments)
        
    # Group by recording and segment
    by_recording = defaultdict(list)
    by_segment = defaultdict(list)
    for a in all_alignments:
        by_recording[a["recording_id"]].append(a)
        by_segment[a["segment_id"]].append(a)
        
    for seg in by_segment.values():
        seg.sort(key=lambda x: x["token_id"])
        
    # Strata definitions
    strata_pools = defaultdict(list)
    
    for seg_id, seg_alignments in by_segment.items():
        for i, a in enumerate(seg_alignments):
            # low alignment-score cases
            if a.get("alignment_score", 1.0) > 0.5: # Assuming higher is worse, or lower is worse? Usually DTW distance is higher = worse
                strata_pools["low_alignment_score"].append(a)
                
            # difficult/technical tokens
            word = a.get("word", "")
            if any(not c.isalpha() for c in word):
                strata_pools["difficult_token"].append(a)
                
            # words near failed alignments
            is_near_failed = False
            if a["alignment_status"] == "failed":
                pass
            else:
                if i > 0 and seg_alignments[i-1]["alignment_status"] == "failed":
                    is_near_failed = True
                if i < len(seg_alignments) - 1 and seg_alignments[i+1]["alignment_status"] == "failed":
                    is_near_failed = True
            if is_near_failed:
                strata_pools["near_failed"].append(a)
                
            # code-switch-adjacent words: we need language info, but we don't have it here.
            # We can approximate by looking at the word script (devanagari vs latin)
            is_dev = any('\u0900' <= c <= '\u097F' for c in word)
            if i > 0:
                prev_word = seg_alignments[i-1].get("word", "")
                prev_is_dev = any('\u0900' <= c <= '\u097F' for c in prev_word)
                if is_dev != prev_is_dev:
                    strata_pools["code_switch_adjacent"].append(a)
                    
            if a["alignment_status"] == "aligned":
                strata_pools["normal"].append(a)
                
    rng = random.Random(42)
    
    quotas = {
        "code_switch_adjacent": 10,
        "low_alignment_score": 10,
        "difficult_token": 10,
        "near_failed": 10,
        "normal": 10
    }
    
    sampled = []
    sampled_ids = set()
    
    for stratum, quota in quotas.items():
        pool = strata_pools.get(stratum, [])
        # filter out already sampled
        pool = [x for x in pool if x["token_id"] not in sampled_ids]
        rng.shuffle(pool)
        
        selected = pool[:quota]
        for a in selected:
            sampled.append({
                "token_id": a["token_id"],
                "recording_id": a["recording_id"],
                "stratum": stratum
            })
            sampled_ids.add(a["token_id"])
            
    # Fill remaining to 50 if needed
    needed = 50 - len(sampled)
    if needed > 0:
        pool = [x for x in all_alignments if x["token_id"] not in sampled_ids and x["alignment_status"] == "aligned"]
        rng.shuffle(pool)
        for a in pool[:needed]:
            sampled.append({
                "token_id": a["token_id"],
                "recording_id": a["recording_id"],
                "stratum": "random_fill"
            })
            sampled_ids.add(a["token_id"])
            
    manifest = {
        "random_seed": 42,
        "total_cases": len(sampled),
        "sampled_tokens": sampled
    }
    out_manifest.write_text(json.dumps(manifest, indent=2), "utf-8")
    print(f"Sampled {len(sampled)} cases. Wrote to {out_manifest}")

if __name__ == "__main__":
    create_timestamp_verification_sample()
