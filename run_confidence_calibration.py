import json
import random
from pathlib import Path
from src.language_attribution_v2 import attribute_tokens
from src.confidence_calibration import (
    ConfidenceCalibrator,
    CalibrationConfig,
    calculate_ece,
    calculate_brier_score,
    generate_reliability_data
)

def main():
    gold_path = Path("outputs/annotation_gold/preannotation_filled.json")
    out_dir = Path("outputs/stage5_confidence")
    out_dir.mkdir(parents=True, exist_ok=True)
    
    doc = json.loads(gold_path.read_text(encoding="utf-8"))
    
    config = CalibrationConfig()
    random.seed(config.random_seed)
    
    # 1. Gather all tokens with gold labels
    # 2. Run V2 prediction on segments to get raw confidences
    # 3. Form calibration dataset
    dataset = []
    
    # Group by segment
    segments = {}
    for t in doc.get("tokens", []):
        if t.get("status") != "complete":
            continue
            
        sid = t["segment_id"]
        if sid not in segments:
            segments[sid] = {"prediction": t["prediction"], "gold_tokens": []}
        segments[sid]["gold_tokens"].append(t)
        
    gold_uncertain_count = 0
    excluded_count = 0
    
    for sid, seg_data in segments.items():
        v2_preds = attribute_tokens(seg_data["prediction"])
        
        idx_to_gold = {}
        for gt in seg_data["gold_tokens"]:
            idx_str = gt["token_id"].split("::tok_")[-1]
            idx_to_gold[int(idx_str)] = gt
            
        for i, pred in enumerate(v2_preds):
            if i in idx_to_gold:
                gt = idx_to_gold[i]
                gold_lang = gt.get("gold_language", "unknown")
                if gold_lang == "uncertain":
                    gold_uncertain_count += 1
                    excluded_count += 1
                    continue
                    
                correct = int(pred["language"] == gold_lang)
                dataset.append({
                    "token": pred["token"],
                    "gold_language": gold_lang,
                    "predicted_language": pred["language"],
                    "raw_confidence": pred["attribution_confidence"],
                    "correctness": correct,
                    "metadata": gt
                })
                
    # Deterministic train/eval split (50/50)
    random.shuffle(dataset)
    split_idx = len(dataset) // 2
    train_set = dataset[:split_idx]
    eval_set = dataset[split_idx:]
    
    # Fit calibrator
    calibrator = ConfidenceCalibrator(config)
    calibrator.fit(
        [d["raw_confidence"] for d in train_set],
        [d["correctness"] for d in train_set]
    )
    
    # Process evaluation set
    eval_predictions = []
    y_true_eval = []
    y_raw_prob = []
    y_calib_prob = []
    
    for d in eval_set:
        token_record = {
            "token": d["token"],
            "gold_language": d["gold_language"],
            "predicted_language": d["predicted_language"],
            "attribution_confidence": d["raw_confidence"]
        }
        out = calibrator.process_token(token_record)
        out["correctness"] = d["correctness"]
        eval_predictions.append(out)
        
        y_true_eval.append(d["correctness"])
        y_raw_prob.append(out["raw_confidence"])
        y_calib_prob.append(out["calibrated_confidence"])
        
    # Metrics
    raw_ece = calculate_ece(y_true_eval, y_raw_prob, num_bins=config.num_reliability_bins)
    calib_ece = calculate_ece(y_true_eval, y_calib_prob, num_bins=config.num_reliability_bins)
    
    raw_brier = calculate_brier_score(y_true_eval, y_raw_prob)
    calib_brier = calculate_brier_score(y_true_eval, y_calib_prob)
    
    accuracy = sum(y_true_eval) / len(y_true_eval) if y_true_eval else 0.0
    
    review_count = sum(1 for p in eval_predictions if p["review_required"])
    accepted_count = sum(1 for p in eval_predictions if p["accepted"])
    
    mean_raw_conf = sum(y_raw_prob) / len(y_raw_prob) if y_raw_prob else 0.0
    mean_calib_conf = sum(y_calib_prob) / len(y_calib_prob) if y_calib_prob else 0.0
    mean_uncertainty = sum(1.0 - p for p in y_calib_prob) if y_calib_prob else 0.0
    
    reliability = generate_reliability_data(y_true_eval, y_calib_prob, num_bins=config.num_reliability_bins)
    
    # Generate uncertainty examples
    # 1. High raw conf, correct
    # 2. High raw conf, incorrect
    # 3. Low raw conf, correct
    # 4. Low raw conf, incorrect
    # 5. review required
    examples = []
    def find_example(condition_fn, label):
        for p in eval_predictions:
            if condition_fn(p):
                return {"type": label, "example": p}
        return None
        
    ex1 = find_example(lambda p: p["raw_confidence"] > 0.8 and p["correctness"] == 1, "High raw confidence, correct")
    if ex1: examples.append(ex1)
    
    ex2 = find_example(lambda p: p["raw_confidence"] > 0.8 and p["correctness"] == 0, "High raw confidence, incorrect")
    if ex2: examples.append(ex2)
    
    ex3 = find_example(lambda p: p["raw_confidence"] < 0.6 and p["correctness"] == 1, "Low raw confidence, correct")
    if ex3: examples.append(ex3)
    
    ex4 = find_example(lambda p: p["raw_confidence"] < 0.6 and p["correctness"] == 0, "Low raw confidence, incorrect")
    if ex4: examples.append(ex4)
    
    ex5 = find_example(lambda p: p["review_required"], "Review required")
    if ex5: examples.append(ex5)

    # Save outputs
    (out_dir / "calibration_config.json").write_text(json.dumps({
        "review_threshold": config.review_threshold,
        "acceptance_threshold": config.acceptance_threshold,
        "num_reliability_bins": config.num_reliability_bins,
        "random_seed": config.random_seed
    }, indent=2), encoding="utf-8")
    
    (out_dir / "calibration_predictions.json").write_text(json.dumps(eval_predictions, indent=2, ensure_ascii=False), encoding="utf-8")
    (out_dir / "reliability_data.json").write_text(json.dumps(reliability, indent=2), encoding="utf-8")
    (out_dir / "uncertainty_examples.json").write_text(json.dumps(examples, indent=2, ensure_ascii=False), encoding="utf-8")
    
    metrics = {
        "raw_ece": raw_ece,
        "calibrated_ece": calib_ece,
        "raw_brier": raw_brier,
        "calibrated_brier": calib_brier,
        "accuracy": accuracy,
        "mean_raw_confidence": mean_raw_conf,
        "mean_calibrated_confidence": mean_calib_conf,
        "mean_uncertainty": mean_uncertainty,
        "review_required_count": review_count,
        "accepted_count": accepted_count
    }
    (out_dir / "calibration_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    
    summary = (
        f"Stage 5: Confidence Calibration Summary\n"
        f"=================================================\n"
        f"Objective: Calibrate raw heuristic confidence into an empirical probability of correctness.\n"
        f"Method: Platt-style logistic calibration (sklearn.linear_model.LogisticRegression).\n\n"
        f"IMPORTANT LIMITATIONS:\n"
        f"The current human-verified subset is a small pilot calibration resource ({len(dataset)} tokens) and is insufficient to establish production-grade calibration reliability.\n"
        f"Raw V2 confidence is an evidence score and is not interpreted as a probability before calibration.\n\n"
        f"Data & Splitting:\n"
        f"  Total Eligible Tokens: {len(dataset)}\n"
        f"  Gold 'uncertain' Excluded: {gold_uncertain_count}\n"
        f"  Calibration Train Set: {len(train_set)}\n"
        f"  Calibration Eval Set: {len(eval_set)}\n"
        f"  Random Seed: {config.random_seed}\n\n"
        f"Metrics (on Eval Set):\n"
        f"  Accuracy: {accuracy:.4f}\n"
        f"  Raw ECE: {raw_ece:.4f}\n"
        f"  Calibrated ECE: {calib_ece:.4f}\n"
        f"  Raw Brier Score: {raw_brier:.4f}\n"
        f"  Calibrated Brier Score: {calib_brier:.4f}\n"
        f"  Mean Raw Confidence: {mean_raw_conf:.4f}\n"
        f"  Mean Calibrated Confidence: {mean_calib_conf:.4f}\n"
        f"  Mean Uncertainty: {mean_uncertainty:.4f}\n\n"
        f"Decisions (Threshold Review={config.review_threshold}, Accept={config.acceptance_threshold}):\n"
        f"  Accepted: {accepted_count}\n"
        f"  Review Required: {review_count}\n"
    )
    (out_dir / "summary.txt").write_text(summary, encoding="utf-8")
    
    print("Calibration metrics calculated. Run successful.")

if __name__ == '__main__':
    main()
