import json
from pathlib import Path
from src.acceptance_tests import AcceptanceTester

def main():
    out_dir = Path("outputs/evaluation")
    out_dir.mkdir(parents=True, exist_ok=True)
    
    tester = AcceptanceTester()
    results = tester.run_all()
    
    (out_dir / "acceptance_report.json").write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    
    md = [
        "# Acceptance and Negative Test Report",
        ""
    ]
    
    print("Running Acceptance and Negative Tests...")
    for res in results:
        status_symbol = "✅" if res["status"] == "PASS" else ("⚠️" if res["status"] == "NOT READY" else "❌")
        print(f"[{res['test_id']}] {res['status']}")
        
        md.extend([
            f"## {res['test_id']}: {status_symbol} {res['status']}",
            f"**Description**: {res['description']}",
            f"**Expected**: {res['expected_behavior']}",
            f"**Observed**: {res['observed_behavior']}",
            ""
        ])
        
    (out_dir / "acceptance_report.md").write_text("\n".join(md), encoding="utf-8")
    print(f"\nAcceptance testing complete. Report saved to {out_dir.absolute()}")

if __name__ == "__main__":
    main()
