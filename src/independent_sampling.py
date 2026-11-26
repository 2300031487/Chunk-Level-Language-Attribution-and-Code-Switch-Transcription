import json
import random
from pathlib import Path
from collections import defaultdict
import re

def is_latin(text: str) -> bool:
    return bool(re.search(r'[a-zA-Z]', text))

def is_devanagari(text: str) -> bool:
    # Basic check for Devanagari Unicode block
    return bool(re.search(r'[\u0900-\u097F]', text))

def create_samples():
    partition_file = Path("outputs/independent_evaluation/partition_manifest.json")
    if not partition_file.exists():
        raise FileNotFoundError("Partition manifest not found.")
        
    partition = json.loads(partition_file.read_text("utf-8"))
    valid_recs = set(partition.get("recording_ids", []))
    
    # Map segment_id to recording_id
    seg_to_rec = {}
    with open("dataset/Hindi-English_test/test/transcripts/segments", "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                parts = line.split()
                if len(parts) >= 2:
                    seg_to_rec[parts[0]] = parts[1]
                    
    # Map segment_id to text
    seg_to_text = {}
    with open("dataset/Hindi-English_test/test/transcripts/text", "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                parts = line.split(maxsplit=1)
                if len(parts) >= 2:
                    seg_to_text[parts[0]] = parts[1]

    # Build evaluation tokens from dataset text
    eval_tokens = []
    for seg_id, text in seg_to_text.items():
        rec_id = seg_to_rec.get(seg_id)
        if rec_id in valid_recs:
            words = text.split()
            for i, w in enumerate(words):
                eval_tokens.append({
                    "segment_id": seg_id,
                    "position": i,
                    "word": w,
                    "raw_language": "hi", # default fallback
                    "smoothed_language": "hi", # default fallback
                    "confidence": 1.0 # default fallback
                })

    # Try to load smoothing results to enrich predictions
    try:
        with open("outputs/stage4_smoothing/smoothing_results.json", "r", encoding="utf-8") as f:
            smoothing_data = json.load(f)
            pred_map = {f"{t.get('segment_id')}::{t.get('position', 0)}": t for t in smoothing_data}
            for t in eval_tokens:
                key = f"{t['segment_id']}::{t['position']}"
                if key in pred_map:
                    pt = pred_map[key]
                    t["raw_language"] = pt.get("raw_language", t["raw_language"])
                    t["smoothed_language"] = pt.get("smoothed_language", t["smoothed_language"])
                    t["confidence"] = pt.get("confidence", t["confidence"])
    except FileNotFoundError:
        pass
        
    tokens_by_id = {}
    all_tokens = []
    
    # Stratification pools
    strata_pools = defaultdict(list)
    boundary_pools = defaultdict(list)
    
    # Group by segment to find boundaries
    tokens_by_seg = defaultdict(list)
    for t in eval_tokens:
        tokens_by_seg[t["segment_id"]].append(t)
        
    for seg_id, toks in tokens_by_seg.items():
        toks.sort(key=lambda x: x.get("position", 0))
        rec_id = seg_to_rec[seg_id]
        
        for i, t in enumerate(toks):
            tid = f"{seg_id}::tok_{i:04d}"
            word = t.get("word", "")
            raw_lang = t.get("raw_language", "hi")
            smooth_lang = t.get("smoothed_language", raw_lang)
            conf = t.get("confidence", 1.0)
            
            token_obj = {
                "recording_id": rec_id,
                "segment_id": seg_id,
                "token_id": tid,
                "word": word,
                "raw_language": raw_lang,
                "smoothed_language": smooth_lang,
                "confidence": conf
            }
            tokens_by_id[tid] = token_obj
            all_tokens.append(token_obj)
            
            # Stratify language
            stratum = "normal"
            if raw_lang != smooth_lang:
                stratum = "smoothed_changed"
            elif conf < 0.6:
                stratum = "low_confidence"
            elif is_devanagari(word) and smooth_lang == "en":
                stratum = "devanagari_english"
            elif is_latin(word) and smooth_lang == "hi":
                stratum = "latin_hindi"
            elif smooth_lang == "en":
                stratum = "english_dominant"
            elif smooth_lang == "hi":
                stratum = "hindi_dominant"
                
            strata_pools[stratum].append(token_obj)
            
            # Identify boundaries
            if i < len(toks) - 1:
                next_t = toks[i+1]
                next_lang = next_t.get("smoothed_language", next_t.get("raw_language", "hi"))
                bnd_type = f"{smooth_lang}_to_{next_lang}" if smooth_lang != next_lang else "no_switch"
                bnd_obj = {
                    "recording_id": rec_id,
                    "segment_id": seg_id,
                    "left_token_id": tid,
                    "right_token_id": f"{seg_id}::tok_{i+1:04d}",
                    "boundary_type_prediction": bnd_type
                }
                boundary_pools[bnd_type].append(bnd_obj)
                
    # Deterministic sampling
    rng = random.Random(42)
    
    # 1. Language Sample (Target 1500)
    # Let's define quotas
    lang_quotas = {
        "smoothed_changed": 150,
        "low_confidence": 150,
        "devanagari_english": 150,
        "latin_hindi": 150,
        "english_dominant": 300,
        "hindi_dominant": 600
    }
    
    sampled_language = []
    lang_strata_counts = defaultdict(int)
    
    for stratum, quota in lang_quotas.items():
        pool = strata_pools.get(stratum, [])
        rng.shuffle(pool)
        selected = pool[:quota]
        for t in selected:
            t_copy = dict(t)
            t_copy["stratum"] = stratum
            sampled_language.append(t_copy)
            lang_strata_counts[stratum] += 1
            
    # Fill remainder to 1500 with "normal" or anything left
    remaining_needed = 1500 - len(sampled_language)
    if remaining_needed > 0:
        remaining_pool = [t for t in all_tokens if t not in sampled_language]
        rng.shuffle(remaining_pool)
        for t in remaining_pool[:remaining_needed]:
            t_copy = dict(t)
            t_copy["stratum"] = "random_fill"
            sampled_language.append(t_copy)
            lang_strata_counts["random_fill"] += 1
            
    # 2. Boundary Sample (Target 300)
    bound_quotas = {
        "hi_to_en": 100,
        "en_to_hi": 100,
        "no_switch": 100
    }
    sampled_boundaries = []
    bound_strata_counts = defaultdict(int)
    
    all_boundaries = []
    for pool in boundary_pools.values():
        all_boundaries.extend(pool)
        
    for stratum, quota in bound_quotas.items():
        pool = boundary_pools.get(stratum, [])
        rng.shuffle(pool)
        selected = pool[:quota]
        for b in selected:
            b_copy = dict(b)
            b_copy["stratum"] = stratum
            sampled_boundaries.append(b_copy)
            bound_strata_counts[stratum] += 1
            
    # Fill remainder to 300
    remaining_bnd_needed = 300 - len(sampled_boundaries)
    if remaining_bnd_needed > 0:
        remaining_pool = [b for b in all_boundaries if b not in sampled_boundaries]
        rng.shuffle(remaining_pool)
        for b in remaining_pool[:remaining_bnd_needed]:
            b_copy = dict(b)
            b_copy["stratum"] = "random_fill"
            sampled_boundaries.append(b_copy)
            bound_strata_counts["random_fill"] += 1
            
    # 3. Timestamp Sample (Target 200)
    # Mix of different lengths and confidences
    timestamp_pool = list(all_tokens)
    rng.shuffle(timestamp_pool)
    sampled_timestamps = []
    for t in timestamp_pool[:200]:
        t_copy = dict(t)
        t_copy["stratum"] = "random_timestamp"
        sampled_timestamps.append(t_copy)
        
    # Build manifest
    manifest = {
        "protocol_version": "1.0",
        "partition_version": "1.0",
        "sampling_version": "1.0",
        "random_seed": 42,
        "language_target_count": 1500,
        "boundary_target_count": 300,
        "timestamp_target_count": 200,
        "source_recordings": list(valid_recs),
        "selection_rules": "Deterministic stratified sampling based on stage 4 model predictions.",
        "timestamp_sampling_rules": "Random uniformly distributed across independent partition.",
        "targeted_difficulty_rules": "Model predictions used to identify low confidence, script mismatch, and smoothed changes.",
        "disclaimer_1": "Model predictions are used ONLY for candidate selection.",
        "disclaimer_2": "Predictions are hidden from annotators and NEVER form the final gold standard.",
        "strata_counts": {
            "language": dict(lang_strata_counts),
            "boundary": dict(bound_strata_counts)
        },
        "sampled_language_tokens": [{"token_id": t["token_id"], "stratum": t["stratum"]} for t in sampled_language],
        "sampled_boundaries": [{"left_token_id": b["left_token_id"], "right_token_id": b["right_token_id"], "stratum": b["stratum"]} for b in sampled_boundaries],
        "sampled_timestamps": [{"token_id": t["token_id"], "stratum": t["stratum"]} for t in sampled_timestamps]
    }
    
    out_file = Path("outputs/independent_evaluation/sampled_annotation_manifest.json")
    out_file.parent.mkdir(parents=True, exist_ok=True)
    out_file.write_text(json.dumps(manifest, indent=2), "utf-8")
    
    # Generate audit
    audit = {
        "population_recordings": len(valid_recs),
        "sampled_recordings_language": len(set(t["recording_id"] for t in sampled_language)),
        "sampled_recordings_boundary": len(set(b["recording_id"] for b in sampled_boundaries)),
        "sampled_recordings_timestamp": len(set(t["recording_id"] for t in sampled_timestamps)),
        "strata_representation": "All targeted strata produced candidates where available in the partition."
    }
    Path("outputs/independent_evaluation/sampling_audit.json").write_text(json.dumps(audit, indent=2), "utf-8")
    
    # Generate summary
    summary = f"""# Phase I-3 Sampled Annotation Summary
- Language Sample: {len(sampled_language)}
- Boundary Sample: {len(sampled_boundaries)}
- Timestamp Sample: {len(sampled_timestamps)}
"""
    Path("outputs/independent_evaluation/sampling_summary.md").write_text(summary, "utf-8")

if __name__ == "__main__":
    create_samples()
