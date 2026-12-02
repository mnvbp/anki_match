"""
Step 5: rerank top-K candidate pairs with a cross-encoder and rebuild coverage.

Run after anki_match.py:
  python anki_rerank.py

Outputs (in OUT_DIR):
  reranked_long.csv          scored candidate pairs with cross-encoder probabilities
  coverage_reranked.csv      one row per AnKing note: reranked best match & bucket
  label_sample_reranked.csv  ~100 pairs spread across the reranked score range
  tag_summary_reranked.csv   bucket counts per AnKing tag
"""

from pathlib import Path

import numpy as np
import pandas as pd

# ----------------------------- CONFIG ---------------------------------------
OUT_DIR = Path("anki_out")

# Cross-encoder model. Fast general default; swap for "BAAI/bge-reranker-base"
# or "BAAI/bge-reranker-v2-m3" if you have a GPU and want higher accuracy.
RERANK_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"
BATCH_SIZE = 64
MAX_LENGTH = 256

# Only rerank candidates above this Stage 1 score (saves huge compute when
# comparing full AnKing against a single block). Below this -> auto "none".
MIN_STAGE1_SCORE = 0.45

# Starting thresholds on sigmoid-normalized cross-encoder score (0..1).
# Tune these using label_sample_reranked.csv before trusting the buckets.
THRESH_COVERED = 0.70
THRESH_PARTIAL = 0.35

# Same tag/sampling settings as anki_match.py.
TAG_PREFIX = "#AK_Step1"
TAG_DEPTH = 3
LABEL_SAMPLE_SIZE = 100
# -----------------------------------------------------------------------------


def sigmoid(x):
    """Map raw cross-encoder logits to (0, 1) for easier thresholding."""
    return 1.0 / (1.0 + np.exp(-np.clip(x, -20, 20)))


def bucket(score):
    if score >= THRESH_COVERED:
        return "covered"
    if score >= THRESH_PARTIAL:
        return "partial"
    return "none"


def rerank(pairs, model):
    logits = model.predict(
        pairs,
        batch_size=BATCH_SIZE,
        show_progress_bar=True,
        convert_to_numpy=True,
    )
    return sigmoid(logits).astype(np.float32)


def main():
    long = pd.read_csv(OUT_DIR / "matches_long.csv")
    anking = pd.read_csv(OUT_DIR / "anking_notes.csv", usecols=["note_id", "tags"])

    # Pre-filter to plausible Stage 1 candidates before running the cross-encoder.
    keep = long["score"] >= MIN_STAGE1_SCORE
    candidates = long[keep].copy()
    print(f"Reranking {len(candidates)}/{len(long)} pairs (score >= {MIN_STAGE1_SCORE})...")

    if candidates.empty:
        raise RuntimeError(f"No pairs met MIN_STAGE1_SCORE={MIN_STAGE1_SCORE}; lower it and retry.")

    print(f"Loading cross-encoder {RERANK_MODEL}...")
    from sentence_transformers import CrossEncoder
    model = CrossEncoder(RERANK_MODEL, max_length=MAX_LENGTH)

    pairs = list(
        zip(
            candidates["anking_text"].fillna(""),
            candidates["inhouse_text"].fillna(""),
        )
    )
    candidates["rerank_score"] = rerank(pairs, model)

    # Re-rank candidates within each AnKing note by rerank_score.
    candidates = candidates.sort_values(
        ["anking_note_id", "rerank_score"], ascending=[True, False]
    ).reset_index(drop=True)
    candidates["rerank_rank"] = candidates.groupby("anking_note_id").cumcount() + 1
    candidates.to_csv(OUT_DIR / "reranked_long.csv", index=False)

    # One row per AnKing note: best reranked match (notes filtered out above -> "none").
    top_reranked = candidates[candidates["rerank_rank"] == 1].drop(columns=["rerank_rank"])
    stage1_best = long[long["rank"] == 1].drop(columns=["rank"])

    best = stage1_best.merge(
        top_reranked[["anking_note_id", "inhouse_note_id", "inhouse_text", "rerank_score"]],
        on="anking_note_id",
        how="left",
        suffixes=("_s1", ""),
    )
    # Fall back to Stage 1 best match text/id for notes that didn't pass MIN_STAGE1_SCORE.
    best["inhouse_note_id"] = best["inhouse_note_id"].fillna(best["inhouse_note_id_s1"]).astype(int)
    best["inhouse_text"] = best["inhouse_text"].fillna(best["inhouse_text_s1"])
    best["rerank_score"] = best["rerank_score"].fillna(0.0)
    best = best.drop(columns=["inhouse_note_id_s1", "inhouse_text_s1"])

    best["bucket"] = best["rerank_score"].map(bucket)
    best = best.merge(anking, left_on="anking_note_id", right_on="note_id", how="left")
    best = best.rename(columns={"tags": "anking_tags"}).drop(columns=["note_id"])
    best.to_csv(OUT_DIR / "coverage_reranked.csv", index=False)

    print("\nCoverage after reranking (AnKing notes by bucket):")
    print(best["bucket"].value_counts().to_string())
    scored = best[best["rerank_score"] > 0]["rerank_score"]
    print(f"\nRerank score percentiles (non-zero): {scored.quantile([.1, .25, .5, .75, .9]).round(3).to_dict()}")

    # Hand-labeling sample: stratified across the reranked (non-zero) score range.
    scored_df = best[best["rerank_score"] > 0]
    bins = pd.qcut(scored_df["rerank_score"], q=10, duplicates="drop")
    per_bin = max(1, LABEL_SAMPLE_SIZE // bins.nunique())
    sample = (
        scored_df.groupby(bins, observed=True, group_keys=False)
        .apply(lambda g: g.sample(min(len(g), per_bin), random_state=0))
        .sort_values("rerank_score")
    )
    sample[
        ["anking_note_id", "anking_text", "inhouse_note_id", "inhouse_text", "score", "rerank_score"]
    ].assign(
        label=""  # fill with: same / partial / different
    ).to_csv(OUT_DIR / "label_sample_reranked.csv", index=False)

    # Per-tag summary.
    tag_rows = []
    for tags, b in zip(best["anking_tags"].fillna(""), best["bucket"]):
        seen = set()
        for t in tags.split():
            if t.startswith(TAG_PREFIX):
                seen.add("::".join(t.split("::")[:TAG_DEPTH]))
        tag_rows += [{"tag": t, "bucket": b} for t in seen]
    if tag_rows:
        summary = (
            pd.DataFrame(tag_rows)
            .pivot_table(index="tag", columns="bucket", aggfunc="size", fill_value=0)
        )
        for col in ("covered", "partial", "none"):
            if col not in summary:
                summary[col] = 0
        summary["total"] = summary[["covered", "partial", "none"]].sum(axis=1)
        summary["pct_covered"] = (summary["covered"] / summary["total"]).round(3)
        summary.sort_values("total", ascending=False).to_csv(OUT_DIR / "tag_summary_reranked.csv")
        print(f"\nWrote tag_summary_reranked.csv ({len(summary)} tags)")
    else:
        print(f"\nNo tags started with {TAG_PREFIX!r}; adjust TAG_PREFIX to see a tag summary.")

    print(f"\nDone. Outputs in {OUT_DIR.resolve()}")


if __name__ == "__main__":
    main()