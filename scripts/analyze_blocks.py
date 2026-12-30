"""Analyze AnKing coverage by #FirstAid block and subject, writing summary CSVs."""

import argparse
import re
from pathlib import Path
import pandas as pd

ap = argparse.ArgumentParser(description="Analyze block & subject coverage.")
ap.add_argument("--run", required=True, help="Run name under data/runs/")
args = ap.parse_args()

RUN_DIR = Path("data/runs") / args.run

judged = RUN_DIR / "coverage_judged.csv"
src = judged if judged.exists() else RUN_DIR / "coverage_reranked.csv"
print(f"Analyzing {src}")
df = pd.read_csv(src)

# Auto-detect the AnKing tags column
tag_col = next((c for c in ["anking_tags", "tags", "anking_tag"] if c in df.columns), None)
if not tag_col:
    raise ValueError(f"Could not find tags column. Available columns: {list(df.columns)}")

# Extract (Block, Subject) pairs from #FirstAid tags
PATTERN = re.compile(r"#AK_Step1_v12::#FirstAid::([^:\s]+)(?:::([^:\s]+))?")

rows = []
for _, r in df.iterrows():
    seen_pairs = set()
    for block, subject in PATTERN.findall(str(r[tag_col])):
        subject = subject or "General"
        if (block, subject) not in seen_pairs:
            seen_pairs.add((block, subject))
            rows.append({
                "anking_note_id": r["anking_note_id"],
                "bucket": r["bucket"],
                "block": block,
                "subject": subject,
            })

if not rows:
    print("No #AK_Step1_v12::#FirstAid:: tags found; skipping block coverage analysis.")
    raise SystemExit(0)

tag_df = pd.DataFrame(rows)

# 1. Block-level coverage
block_unique = tag_df.drop_duplicates(subset=["anking_note_id", "block"])
block_summary = block_unique.pivot_table(
    index="block", columns="bucket", values="anking_note_id", aggfunc="count", fill_value=0
)
for col in ["covered", "partial", "none"]:
    if col not in block_summary.columns:
        block_summary[col] = 0

block_summary["total_hy"] = block_summary[["covered", "partial", "none"]].sum(axis=1)
block_summary["pct_covered"] = (block_summary["covered"] / block_summary["total_hy"] * 100).round(1)
block_summary["pct_cov_plus_part"] = (
    (block_summary["covered"] + block_summary["partial"]) / block_summary["total_hy"] * 100
).round(1)
block_summary = block_summary[
    ["covered", "partial", "none", "total_hy", "pct_covered", "pct_cov_plus_part"]
].sort_values("pct_covered", ascending=False)

print("\n=== HIGH-YIELD COVERAGE BY BLOCK (First Aid) ===")
print(block_summary.to_string())
block_summary.to_csv(RUN_DIR / "block_coverage.csv")

# 2. Subject breakdown within each block
subj_summary = tag_df.pivot_table(
    index=["block", "subject"], columns="bucket", values="anking_note_id", aggfunc="count", fill_value=0
)
for col in ["covered", "partial", "none"]:
    if col not in subj_summary.columns:
        subj_summary[col] = 0

subj_summary["total_hy"] = subj_summary[["covered", "partial", "none"]].sum(axis=1)
subj_summary["pct_covered"] = (subj_summary["covered"] / subj_summary["total_hy"] * 100).round(1)
subj_summary = subj_summary[
    ["covered", "partial", "none", "total_hy", "pct_covered"]
].sort_values(["block", "covered"], ascending=[True, False])

print("\n=== SUBJECT BREAKDOWN WITHIN EACH BLOCK (Top Subjects) ===")
print(subj_summary[subj_summary["covered"] > 0].to_string())
subj_summary.to_csv(RUN_DIR / "block_subject_breakdown.csv")
print(f"\nSaved block_coverage.csv and block_subject_breakdown.csv to {RUN_DIR}")