"""Analyze AnKing coverage by #FirstAid system, subject tag, and yield rating, writing summary CSVs."""

import argparse
import sys
from pathlib import Path

import pandas as pd

# Allow running directly via `python scripts/analyze_blocks.py`
ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from stages.analytics import compute_coverage_stats


def main():
    ap = argparse.ArgumentParser(description="Analyze First Aid system, subject, and yield coverage.")
    ap.add_argument("--run", required=True, help="Run name under data/runs/")
    args = ap.parse_args()

    run_dir = Path("data/runs") / args.run
    judged = run_dir / "coverage_judged.csv"
    src = judged if judged.exists() else run_dir / "coverage_reranked.csv"
    print(f"Analyzing {src}")
    df = pd.read_csv(src)

    stats = compute_coverage_stats(df)

    print("\n=== COVERAGE BY YIELD ===")
    print(stats["yield"].to_string())
    stats["yield"].to_csv(run_dir / "yield_coverage.csv")

    if stats["block"].empty:
        print("\nNo #AK_Step1_v12::#FirstAid:: tags found; skipping block/subject breakdowns.")
        return

    print("\n=== COVERAGE BY FIRST AID SYSTEM ===")
    print(stats["block"].to_string())
    stats["block"].to_csv(run_dir / "block_coverage.csv")

    print("\n=== SUBJECT BREAKDOWN WITHIN EACH SYSTEM (Top Subjects) ===")
    subj = stats["subject"]
    print(subj[subj["covered"] > 0].to_string())
    subj.to_csv(run_dir / "block_subject_breakdown.csv")

    print("\n=== FIRST AID SYSTEM x YIELD BREAKDOWN ===")
    print(stats["block_yield"].to_string())
    stats["block_yield"].to_csv(run_dir / "block_yield_breakdown.csv")

    stats["subject_yield"].to_csv(run_dir / "block_subject_yield_breakdown.csv")

    print(
        f"\nSaved yield_coverage.csv, block_coverage.csv, block_subject_breakdown.csv, "
        f"block_yield_breakdown.csv, and block_subject_yield_breakdown.csv to {run_dir}"
    )


if __name__ == "__main__":
    main()
