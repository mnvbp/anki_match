"""Export stage: write bucket CSVs, Anki Browse nid queries, tag summary, and clean up intermediates."""

from pathlib import Path

import pandas as pd

from stages import export_by_lecture

INTERMEDIATE_FILES = [
    #"matches_long.csv",
]

BUCKET_FILES = {
    "covered": "covered.csv",
    "partial": "partial.csv",
    "none": "not_covered.csv",
}

def write_tag_summary(df: pd.DataFrame, out_path: Path, prefix: str, depth: int):
    """Pivot bucket counts by AnKing tag prefix truncated to depth and write to CSV."""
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
    """Write per-bucket CSVs, batched Anki nid: queries, tag summary, and optionally clean intermediates."""
    ec = cfg["export"]
    rc = cfg["rerank"]
    mc = cfg["match"]
    jc = cfg["judge"]
    batch_size = int(ec["batch_size"])
    do_cleanup = ec["cleanup_intermediates"] and not keep_intermediates

    run_dir = Path(run_dir)
    judged_src = run_dir / "coverage_judged.csv"
    if jc["enabled"]:
        if not judged_src.exists():
            raise FileNotFoundError(f"Missing {judged_src} (judge.enabled is true)")
        src = judged_src
    else:
        src = run_dir / "coverage_reranked.csv"
        if not src.exists():
            raise FileNotFoundError(f"Missing {src}")

    print(f"Exporting from {src.name} (direction={mc.get('direction', 'anking_to_inhouse')})")
    df = pd.read_csv(src)

    # Re-bucket from rerank thresholds only if Stage 3 judge is disabled
    if not jc["enabled"]:
        t_cov = rc["thresh_covered"]
        t_part = rc["thresh_partial"]
        min_ov = rc["min_overlap"]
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
        mc["tag_prefix"],
        int(mc["tag_depth"]),
    )

    if ec.get("by_lecture_enabled", True):
        export_by_lecture.run(cfg, run_dir, src_path=src)

    if do_cleanup:
        removed = 0
        for fname in INTERMEDIATE_FILES:
            p = run_dir / fname
            if p.exists():
                p.unlink()
                removed += 1
        if removed:
            print(f"Cleaned up {removed} intermediate files")