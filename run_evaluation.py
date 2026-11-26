import json
from pathlib import Path
from src.evaluation_harness import (
    EvaluationManifest, ASREvaluator, LanguageLabelEvaluator, 
    BoundaryEvaluator, TimestampEvaluator, CalibrationEvaluator, 
    ReviewerTimeEvaluator, O2BaselineEvaluator, GapReportGenerator, KPIStatusTable
)

def main():
    out_dir = Path("outputs/evaluation")
    out_dir.mkdir(parents=True, exist_ok=True)
    
    # 1. Manifest
    manifest = EvaluationManifest()
    manifest.add_dataset("mucs_100_segment", "pilot", "asr_validation", 100, 0, True)
    manifest.add_dataset("human_verified_200", "pilot", "language_and_calibration", 0, 200, True)
    (out_dir / "evaluation_manifest.json").write_text(json.dumps(manifest.to_dict(), indent=2), encoding="utf-8")
    
    # 2. Evaluators
    evaluators = [
        O2BaselineEvaluator(),
        ASREvaluator(),
        LanguageLabelEvaluator(),
        BoundaryEvaluator(),
        TimestampEvaluator(),
        CalibrationEvaluator(),
        ReviewerTimeEvaluator()
    ]
    
    results = []
    print("Running Phase F Evaluation Harness...")
    for ev in evaluators:
        res = ev.evaluate(out_dir)
        results.append(res)
        print(f"[{res['evaluation'].upper()}] Status: {res['status']}")
        
    # 3. Gap Report
    GapReportGenerator().generate(out_dir, results)
    
    # 4. KPI Table
    KPIStatusTable().generate(out_dir, results)
    
    # 5. Summary
    summary = [
        "Phase F Evaluation Summary",
        "==========================",
        "ACCEPTANCE EVIDENCE:",
        "None. All available evidence is strictly PILOT ONLY or MISSING.",
        "",
        "MISSING EVIDENCE (NOT YET MEASURABLE):",
        "- O2 File-level or forced-language baseline",
        "- 2-Rater independent Boundary Gold annotations",
        "- 2-Rater independent Timestamp Gold annotations",
        "- Reviewer correction time experiment data",
        "- Fully independent held-out acceptance partition (current datasets were used for V2 tuning/calibration).",
        "",
        "For complete details, see outputs/evaluation/annotation_gap_report.md"
    ]
    (out_dir / "summary.txt").write_text("\n".join(summary), encoding="utf-8")
    
    print(f"\nEvaluation complete. Outputs saved to {out_dir.absolute()}")

if __name__ == "__main__":
    main()
