import argparse
import json
import time
from pathlib import Path

from src.pipeline import UnifiedPipeline, PipelineConfig

def main():
    parser = argparse.ArgumentParser(description="Run the Unified Language Attribution Pipeline")
    parser.add_argument("--audio", type=str, help="Path to input audio file (Not implemented for this pilot, use cached-asr)")
    parser.add_argument("--cached-asr", type=str, help="Path to cached ASR output JSON (e.g. preannotation_filled.json)")
    args = parser.parse_args()

    # Load input
    if args.cached_asr:
        path = Path(args.cached_asr)
        print(f"Loading cached ASR from: {path}")
        data = json.loads(path.read_text(encoding="utf-8"))
        
        # We assume the input might be a MUCS prediction schema or just a list of words.
        # preannotation_filled.json has a "tokens" list with "prediction" which is a string.
        # If it has string predictions, we can't get actual ASR timestamps unless it's in the schema.
        # Wait, preannotation_filled.json is gold data. 
        # Does the project have a pure ASR word-level JSON? 
        # For this integration test, if we only have string predictions, we can mock timestamps.
        
        # Let's check schema
        if "tokens" in data and "segment_id" in data["tokens"][0]:
            # It's the gold annotation format. Let's just take the first segment's prediction string.
            seg = data["tokens"][0]
            pred_text = seg.get("prediction", "")
            # Mock ASR word records from text
            asr_words = []
            for i, w in enumerate(pred_text.split()):
                asr_words.append({
                    "word": w,
                    "start": round(i * 0.5, 2),
                    "end": round((i + 1) * 0.5, 2)
                })
        elif isinstance(data, list) and len(data) > 0 and "word" in data[0]:
            asr_words = data
        else:
            raise ValueError("Unrecognized cached ASR schema")
            
        audio_meta = {"source": str(path), "cached": True}
    else:
        # Default fallback for representative run if no args provided
        print("No input provided. Running on a representative sample.")
        asr_words = [
            {"word": "आज", "start": 0.0, "end": 0.5},
            {"word": "हम", "start": 0.5, "end": 1.0},
            {"word": "computer", "start": 1.0, "end": 1.5},
            {"word": "programming", "start": 1.5, "end": 2.0},
            {"word": "सीखेंगे", "start": 2.0, "end": 2.5}
        ]
        audio_meta = {"source": "synthetic_representative_sample", "cached": True}
        
    out_dir = Path("outputs/pipeline")
    out_dir.mkdir(parents=True, exist_ok=True)
    
    pipeline = UnifiedPipeline()
    
    print("Running pipeline...")
    start_time = time.time()
    result = pipeline.run_from_asr(asr_words, audio_meta)
    elapsed = time.time() - start_time
    
    # Save artifacts
    (out_dir / "pipeline_result.json").write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    (out_dir / "words.json").write_text(json.dumps(result["words"], indent=2, ensure_ascii=False), encoding="utf-8")
    (out_dir / "chunks.json").write_text(json.dumps(result["chunks"], indent=2, ensure_ascii=False), encoding="utf-8")
    (out_dir / "boundaries.json").write_text(json.dumps(result["boundaries"], indent=2, ensure_ascii=False), encoding="utf-8")
    
    # Provenance example for 5 representative words
    prov_words = result["words"][:5]
    (out_dir / "provenance.json").write_text(json.dumps(prov_words, indent=2, ensure_ascii=False), encoding="utf-8")
    
    summary_txt = [
        "Stage 6: Unified Pipeline Integration",
        "=====================================",
        f"Pipeline Version: {result['pipeline_version']}",
        f"Pipeline Status: {result['pipeline_status']}",
        f"Execution Time: {elapsed:.3f}s",
        "",
        "Input Audio:",
        f"Source: {audio_meta.get('source')}",
        f"Cached: {audio_meta.get('cached')}",
        "",
        "Stages:",
    ]
    
    for stage, info in result["provenance"]["stages"].items():
        summary_txt.append(f"  - {stage}: {info['status']}")
        
    summary_txt.extend([
        "",
        "Output Statistics:",
        f"  Words: {result['summary'].get('num_words', 0)}",
        f"  Chunks: {result['summary'].get('num_chunks', 0)}",
        f"  Boundaries: {result['summary'].get('num_boundaries', 0)}",
        f"  Smoothed Words: {result['summary'].get('num_smoothed_words', 0)}",
        f"  Review Required (Words): {result['summary'].get('num_review_words', 0)}",
        f"  Review Required (Chunks): {result['summary'].get('num_review_chunks', 0)}",
        "",
        "Limitations:",
        "  - This pipeline is an integration harness. It proves architectural end-to-end viability, not absolute model accuracy.",
        "  - The calibration is initialized with default parameters/fallback unless a trained model is injected.",
    ])
    
    (out_dir / "summary.txt").write_text("\n".join(summary_txt), encoding="utf-8")
    
    print(f"Pipeline finished with status: {result['pipeline_status']}")
    print(f"Words: {result['summary'].get('num_words', 0)}")
    print(f"Chunks: {result['summary'].get('num_chunks', 0)}")
    print(f"Boundaries: {result['summary'].get('num_boundaries', 0)}")
    print(f"Smoothed words: {result['summary'].get('num_smoothed_words', 0)}")
    print(f"Outputs saved to: {out_dir.absolute()}")

if __name__ == '__main__':
    main()
