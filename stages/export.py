"""Stage 4: re-bucket from config.yaml (if unjudged), export 3 separate bucket CSVs, and generate Anki Browse nid queries."""

import sys
from pathlib import Path
import pandas as pd
import yaml

INTERMEDIATE_FILES = [
    #"coverage.csv",
    #"gaps.csv",
    #"tag_summary.csv",
    #"matches_long.csv",
    #"reranked_long.csv",
    #"review_pairs.csv",
    #"review_pairs_reranked.csv",
]

BUCKET_FILES = {
    "covered": "covered.csv",
    "partial": "partial.csv",
    "none": "not_covered.csv",
}


def run(
    run_dir: Path,
    keep_intermediates: bool = False,
    batch_size: int = 400,
    include_partial: bool = False,
    config_path: Path = Path("config.yaml"),
    thresh_covered: float | None = None,
    thresh_partial: float | None = None,
    min_overlap: float | None = None,
):
    run_dir = Path(run_dir)
    judged_src = run_dir / "coverage_judged.csv"
    src = judged_src if judged_src.exists() else run_dir / "coverage_reranked.csv"
    if not src.exists():
        raise FileNotFoundError(f"Missing {src}")

    print(f"Exporting from {src.name}")
    df = pd.read_csv(src)

    # Only re-bucket from rerank thresholds if Stage 3 judge hasn't been run
    if src.name != "coverage_judged.csv":
        if Path(config_path).exists():
            with open(config_path, "r", encoding="utf-8") as f:
                rerank_cfg = yaml.safe_load(f).get("rerank", {})
            if thresh_covered is None:
                thresh_covered = rerank_cfg.get("thresh_covered")
            if thresh_partial is None:
                thresh_partial = rerank_cfg.get("thresh_partial")
            if min_overlap is None:
                min_overlap = rerank_cfg.get("min_overlap", 0.0)

        if thresh_covered is not None and thresh_partial is not None:
            df["bucket"] = "none"
            df.loc[df["rerank_score"] >= thresh_partial, "bucket"] = "partial"
            df.loc[
                (df["rerank_score"] >= thresh_covered) & (df["term_overlap"] >= (min_overlap or 0.0)),
                "bucket",
            ] = "covered"
            df.to_csv(src, index=False)
            print(
                f"Re-bucketed with thresh_covered={thresh_covered}, "
                f"thresh_partial={thresh_partial}, min_overlap={min_overlap}"
            )

    # Sort highest scores to top
    df = df.sort_values(
        by=["rerank_score", "score"],
        ascending=[False, False],
    ).reset_index(drop=True)

    # 1. Write 3 separate CSVs (covered.csv, partial.csv, not_covered.csv)
    for bucket_name, filename in BUCKET_FILES.items():
        sub = df[df["bucket"] == bucket_name].reset_index(drop=True)
        out_path = run_dir / filename
        sub.to_csv(out_path, index=False)
        print(f"Wrote {filename} ({len(sub)} rows)")

    # 2. Export separate Anki Browse search strings for covered and partial
    for bucket, out_name in [("covered", "unsuspend_covered.txt"), ("partial", "unsuspend_partial.txt")]:
        nids = (
            df.loc[df["bucket"] == bucket, "anking_note_id"]
            .dropna()
            .astype(int)
            .unique()
        )
        lines = []
        for i in range(0, len(nids), batch_size):
            chunk = nids[i : i + batch_size]
            lines.append(f"# Batch {i // batch_size + 1} ({len(chunk)} notes)")
            lines.append(" OR ".join(f"nid:{n}" for n in chunk))
            lines.append("")
        (run_dir / out_name).write_text("\n".join(lines), encoding="utf-8")
        print(
            f"Wrote {out_name} ({len(nids)} unique notes in "
            f"{(len(nids) + batch_size - 1) // max(batch_size, 1)} batches)"
        )

    # 3. Remove intermediate files
    removed = 0
    if not keep_intermediates:
        for fname in INTERMEDIATE_FILES:
            p = run_dir / fname
            if p.exists():
                p.unlink()
                removed += 1
    if removed:
        print(f"Cleaned up {removed} intermediate files")


if __name__ == "__main__":
    target_dir = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("data/runs/allhighyield")
    run(target_dir)