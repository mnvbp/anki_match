"""Stage 4: export bucket CSVs, generate Anki Browse nid queries, and clean up intermediates."""

import sys
from pathlib import Path

import pandas as pd
import yaml

INTERMEDIATE_FILES = [
    "matches_long.csv",
]

BUCKET_FILES = {
    "covered": "covered.csv",
    "partial": "partial.csv",
    "none": "not_covered.csv",
}

def write_tag_summary(df: pd.DataFrame, out_path: Path, prefix: str, depth: int):
    tag_rows = []
    for tags, b in zip(df["anking_tags"].fillna(""), df["bucket"]):
        seen = set()
        for t in tags.split():
            if t.startswith(prefix):
                seen.add("::".join(t.split("::")[:depth]))
        tag_rows += [{"tag": t, "bucket": b} for t in seen]
    if not tag_rows:
        print(f"No tags started with {prefix!r}; skipping {out_path.name}.")
        return
    summary = (
        pd.DataFrame(tag_rows)
        .pivot_table(index="tag", columns="bucket", aggfunc="size", fill_value=0)
    )
    for col in ("covered", "partial", "none"):
        if col not in summary:
            summary[col] = 0
    summary["total"] = summary[["covered", "partial", "none"]].sum(axis=1)
    summary["pct_covered"] = (summary["covered"] / summary["total"]).round(3)
    summary.sort_values("total", ascending=False).to_csv(out_path)
    print(f"Wrote {out_path.name} ({len(summary)} tags)")

def run(cfg: dict, run_dir: Path, keep_intermediates: bool = False):
    ec = cfg.get("export", {})
    rc = cfg.get("rerank", {})
    mc = cfg.get("match", {})
    batch_size = int(ec.get("batch_size", 400))
    do_cleanup = ec.get("cleanup_intermediates", True) and not keep_intermediates

    run_dir = Path(run_dir)
    judged_src = run_dir / "coverage_judged.csv"
    src = judged_src if judged_src.exists() else run_dir / "coverage_reranked.csv"
    if not src.exists():
        raise FileNotFoundError(f"Missing {src}")

    print(f"Exporting from {src.name}")
    df = pd.read_csv(src)

    # Re-bucket from rerank thresholds only if Stage 3 judge hasn't been run
    if src.name != "coverage_judged.csv":
        t_cov = rc.get("thresh_covered")
        t_part = rc.get("thresh_partial")
        min_ov = rc.get("min_overlap", 0.0)
        if t_cov is not None and t_part is not None:
            df["bucket"] = "none"
            df.loc[df["rerank_score"] >= t_part, "bucket"] = "partial"
            df.loc[(df["rerank_score"] >= t_cov) & (df["term_overlap"] >= min_ov), "bucket"] = "covered"
            df.to_csv(src, index=False)
            print(f"Re-bucketed with thresh_covered={t_cov}, thresh_partial={t_part}, min_overlap={min_ov}")

    df = df.sort_values(by=["rerank_score", "score"], ascending=[False, False]).reset_index(drop=True)

    for bucket_name, filename in BUCKET_FILES.items():
        sub = df[df["bucket"] == bucket_name].reset_index(drop=True)
        sub.to_csv(run_dir / filename, index=False)
        print(f"Wrote {filename} ({len(sub)} rows)")

    for bucket, out_name in [("covered", "unsuspend_covered.txt"), ("partial", "unsuspend_partial.txt"), ("none", "unsuspend_none.txt")]:
        nids = df.loc[df["bucket"] == bucket, "anking_note_id"].dropna().astype(int).unique()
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
    write_tag_summary(
        df,
        run_dir / "tag_summary.csv",
        mc.get("tag_prefix", "#AK_Step1"),
        int(mc.get("tag_depth", 3)),
    )

    if do_cleanup:
        removed = 0
        for fname in INTERMEDIATE_FILES:
            p = run_dir / fname
            if p.exists():
                p.unlink()
                removed += 1
        if removed:
            print(f"Cleaned up {removed} intermediate files")


if __name__ == "__main__":
    cfg = yaml.safe_load(open("config.yaml", "r", encoding="utf-8"))
    target_dir = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(cfg["data_dir"]) / "runs" / cfg["run_name"]
    run(cfg, target_dir)