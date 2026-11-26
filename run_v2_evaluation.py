import json
from pathlib import Path
from src.language_attribution_v2 import attribute_tokens
from src.stage3_evaluation import evaluate_prediction_field, compare_metrics, confusion_matrix, EVALUATION_LABELS

def main():
    gold_path = Path("outputs/annotation_gold/preannotation_filled.json")
    doc = json.loads(gold_path.read_text(encoding="utf-8"))
    
    # Run V2 and inject predictions
    tokens_for_eval = []
    
    # Group by segment_id to run V2 efficiently
    segments = {}
    for t in doc.get("tokens", []):
        sid = t["segment_id"]
        if sid not in segments:
            segments[sid] = {"prediction": t["prediction"], "tokens": []}
        segments[sid]["tokens"].append(t)
        
    for sid, seg_data in segments.items():
        v2_preds = attribute_tokens(seg_data["prediction"])
        for gold_token in seg_data["tokens"]:
            if gold_token.get("status") != "complete":
                continue
                
            idx_str = gold_token["token_id"].split("::tok_")[-1]
            idx = int(idx_str)
            v2_token = v2_preds[idx]
            gold_token["stage3_2_v2_prediction"] = v2_token["language"]
            tokens_for_eval.append(gold_token)

    print(f"Total tokens for eval: {len(tokens_for_eval)}")
    
    v1_metrics = evaluate_prediction_field(tokens_for_eval, "stage3_2_prediction")
    v2_metrics = evaluate_prediction_field(tokens_for_eval, "stage3_2_v2_prediction")
    
    comp = compare_metrics(v1_metrics, v2_metrics)
    
    # print results
    print("\n--- STRICT EVALUATION ---")
    print(f"V1 Accuracy: {v1_metrics['strict']['accuracy']:.4f}, V2 Accuracy: {v2_metrics['strict']['accuracy']:.4f}")
    print(f"V1 Macro F1: {v1_metrics['strict']['macro_f1']:.4f}, V2 Macro F1: {v2_metrics['strict']['macro_f1']:.4f}")
    print(f"V1 Weighted F1: {v1_metrics['strict']['weighted_f1']:.4f}, V2 Weighted F1: {v2_metrics['strict']['weighted_f1']:.4f}")
    
    print("\n--- CLEAR-LABEL EVALUATION ---")
    print(f"V1 Accuracy: {v1_metrics['clear_label']['accuracy']:.4f}, V2 Accuracy: {v2_metrics['clear_label']['accuracy']:.4f}")
    
    print("\n--- CONFUSION MATRIX V2 (STRICT) ---")
    print(json.dumps(v2_metrics['strict']['confusion_matrix'], indent=2))
    
    # Corrections and regressions
    corrections = 0
    regressions = 0
    remaining_errors = 0
    for t in tokens_for_eval:
        gold = t["gold_language"]
        v1 = t["stage3_2_prediction"]
        v2 = t["stage3_2_v2_prediction"]
        
        if v1 != gold and v2 == gold:
            corrections += 1
            print(f"[CORRECTION] Token: {t['token']}, Gold: {gold}, V1: {v1}, V2: {v2}")
        elif v1 == gold and v2 != gold:
            regressions += 1
            print(f"[REGRESSION] Token: {t['token']}, Gold: {gold}, V1: {v1}, V2: {v2}")
        elif v2 != gold:
            remaining_errors += 1
            
    print(f"\nCorrections (V1 wrong -> V2 correct): {corrections}")
    print(f"Regressions (V1 correct -> V2 wrong): {regressions}")
    print(f"Remaining errors (V2 wrong): {remaining_errors}")

if __name__ == '__main__':
    main()
