"""Runner for O2 Baselines."""

import argparse
import json
import time
from pathlib import Path
import hashlib
import numpy as np
import soundfile as sf
import psutil

import torch
# Patch PyTorch for transformers 4.57.6 compatibility
if not hasattr(torch.utils._pytree, "register_pytree_node") and hasattr(torch.utils._pytree, "_register_pytree_node"):
    def _patched_register_pytree_node(typ, flatten_func, unflatten_func, **kwargs):
        return torch.utils._pytree._register_pytree_node(typ, flatten_func, unflatten_func)
    torch.utils._pytree.register_pytree_node = _patched_register_pytree_node

from src.qwen_validation import DEFAULT_MODEL
from run_qwen_validation import load_qwen_model
from src.asr_evaluator import evaluate_transcript, load_mucs_reference
from src.o2_baselines import FileLevelBaseline, FixedChunkBaseline, ForcedLanguageBaseline, get_cache_key

def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default="dataset/Hindi-English_test/test")
    parser.add_argument("--output-dir", default="outputs/o2_baselines")
    parser.add_argument("--baseline", default="all", choices=["all", "file_level", "fixed_chunk", "forced_language"])
    parser.add_argument("--chunk-duration", type=float, default=30.0)
    parser.add_argument("--overlap", type=float, default=0.0)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--max-new-tokens", type=int, default=256)
    parser.add_argument("--pilot", action="store_true", help="Run 3 recordings truncated to 45s each")
    return parser.parse_args()

def load_audio_segment(dataset_dir: Path, recording_id: str, max_duration: float = None):
    wav_scp = dataset_dir / "transcripts" / "wav.scp"
    wav_path = None
    for line in wav_scp.read_text("utf-8").splitlines():
        if line.startswith(f"{recording_id} "):
            wav_path = line.split(maxsplit=1)[1]
            break
            
    if not wav_path:
        raise ValueError(f"Recording {recording_id} not found in wav.scp")
        
    abs_wav = dataset_dir / wav_path if not Path(wav_path).is_absolute() else Path(wav_path)
    samples, sample_rate = sf.read(str(abs_wav), dtype="float32")
    if samples.ndim > 1:
        samples = samples.mean(axis=1)
        
    if max_duration:
        max_samples = int(max_duration * sample_rate)
        samples = samples[:max_samples]
        
    return np.asarray(samples, dtype=np.float32), sample_rate

def run_experiment(out_dir: Path, experiment_name: str, baseline_runner, audio, sr, ref_text, cache_key):
    exp_dir = out_dir / experiment_name
    exp_dir.mkdir(parents=True, exist_ok=True)
    cache_file = exp_dir / f"{cache_key}.json"
    
    if cache_file.exists():
        res = json.loads(cache_file.read_text("utf-8"))
        res["source"] = "cache"
    else:
        res = baseline_runner.transcribe(audio, sr)
        res["source"] = "new_run"
        if res.get("status") != "unsupported":
            cache_file.write_text(json.dumps(res, indent=2), "utf-8")
            
    if res.get("status") == "unsupported":
        metrics = {"error": res.get("error"), "status": "unsupported"}
    else:
        metrics = evaluate_transcript(ref_text, res["text"])
        metrics["runtime_seconds"] = res["runtime_seconds"]
        metrics["status"] = "supported"
        
    cache_file.with_name("metrics.json").write_text(json.dumps(metrics, indent=2), "utf-8")
    return metrics, res

def main():
    args = parse_args()
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    
    print(f"Loading model {args.model}...")
    model = load_qwen_model(args.model, args.max_new_tokens)
    dataset_dir = Path(args.dataset)
    
    # We will pick 3 recordings for pilot.
    if args.pilot:
        recordings = ["406yMKxIdSDHRf8H", "4oLp3bc9OSJbDrwM", "4xyIm2P6Xzlin341"]
        max_duration = 45.0
    else:
        recordings = []
        for line in (dataset_dir / "transcripts" / "wav.scp").read_text("utf-8").splitlines():
            if line.strip():
                recordings.append(line.split()[0])
        max_duration = None
        
    manifest = {
        "dataset": args.dataset,
        "pilot_only": args.pilot,
        "not_final_o2": args.pilot,
        "recordings": recordings,
        "max_duration": max_duration,
        "model": args.model
    }
    (out_dir / "o2_manifest.json").write_text(json.dumps(manifest, indent=2), "utf-8")
    
    results = {}
    total_runtime = 0
    
    for rec_id in recordings:
        print(f"Processing recording {rec_id}...")
        audio, sr = load_audio_segment(dataset_dir, rec_id, max_duration)
        
        # Audio hash for cache key
        audio_hash = hashlib.md5(audio.tobytes()).hexdigest()
        
        _, ref_text = load_mucs_reference(dataset_dir / "transcripts", rec_id, start_time=0.0, max_duration=max_duration)
        
        baselines = []
        if args.baseline in ["all", "file_level"]:
            baselines.append(("file_level", FileLevelBaseline(model), {}))
        if args.baseline in ["all", "fixed_chunk"]:
            cfg = {"chunk": args.chunk_duration, "overlap": args.overlap}
            baselines.append(("fixed_chunk", FixedChunkBaseline(model, args.chunk_duration, args.overlap), cfg))
        if args.baseline in ["all", "forced_language"]:
            baselines.append(("forced_language_hi", ForcedLanguageBaseline(model, "hi"), {"lang": "hi"}))
            baselines.append(("forced_language_en", ForcedLanguageBaseline(model, "en"), {"lang": "en"}))
            
        for name, runner, cfg in baselines:
            ckey = get_cache_key(audio_hash, args.model, name, cfg)
            metrics, res = run_experiment(out_dir, name, runner, audio, sr, ref_text, ckey)
            
            if name not in results:
                results[name] = []
            results[name].append(metrics)
            if res.get("status") != "unsupported":
                total_runtime += res.get("runtime_seconds", 0)

    # Summarize
    summary_md = ["# O2 Baseline Comparison\n"]
    if args.pilot:
        summary_md.extend([
            "> [!WARNING]",
            "> **PILOT ONLY**",
            "> This is a pilot evaluation. Do not use this as the final frozen O2 reference.",
            ""
        ])
        
    summary_md.extend(["| Baseline | Status | WER | CER | Sub | Del | Ins | Runtime (s) |", "|---|---|---|---|---|---|---|---|"])
    
    kpi1_candidate = None
    
    for name, metrics_list in results.items():
        if metrics_list[0].get("status") == "unsupported":
            summary_md.append(f"| {name} | UNSUPPORTED | - | - | - | - | - | - |")
            continue
            
        total_wer = sum(m.get("wer", 0) for m in metrics_list) / len(metrics_list)
        total_cer = sum(m.get("cer", 0) for m in metrics_list) / len(metrics_list)
        total_time = sum(m.get("runtime_seconds", 0) for m in metrics_list)
        
        summary_md.append(f"| {name} | SUPPORTED | {total_wer:.4f} | {total_cer:.4f} | - | - | - | {total_time:.2f} |")
        
        if name == "fixed_chunk":
            kpi1_candidate = total_wer
            
    (out_dir / "comparison.md").write_text("\n".join(summary_md), "utf-8")
    
    # Resource Profile
    mem = psutil.virtual_memory()
    res_prof = {
        "cpu_percent": psutil.cpu_percent(),
        "ram_gb": mem.total / (1024**3),
        "total_runtime_seconds": total_runtime,
        "pilot": args.pilot
    }
    (out_dir / "resource_profile.json").write_text(json.dumps(res_prof, indent=2), "utf-8")
    
    # KPI Preparation (Only save KPI1 if NOT a pilot, or explicitly label it)
    kpi1 = {
        "o2_reference_wer": kpi1_candidate if kpi1_candidate else 1.0,
        "target_wer": (kpi1_candidate * 0.8) if kpi1_candidate else 1.0,
        "status": "PILOT ONLY (NOT FROZEN)" if args.pilot else "FROZEN",
        "reference_definition": "fixed_chunk"
    }
    (out_dir / "kpi1_reference.json").write_text(json.dumps(kpi1, indent=2), "utf-8")
    
    kpi2 = {
        "status": "NOT YET IMPLEMENTED",
        "required_evidence": "O2 reference lacks word-level language attribution."
    }
    (out_dir / "kpi2_reference_status.json").write_text(json.dumps(kpi2, indent=2), "utf-8")
    
    print(f"O2 baselines complete. Results in {out_dir}")

if __name__ == "__main__":
    main()
