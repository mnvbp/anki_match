"""Rerank stage: score Top-K candidates with a cross-encoder and assign initial buckets."""

import gc

import numpy as np
import pandas as pd


def sigmoid(x):
    """Compute numerically stable sigmoid probabilities from logits."""
    return 1.0 / (1.0 + np.exp(-np.clip(x, -20, 20)))


def run(cfg, run_dir):
    """Rerank Stage 1 candidates with a cross-encoder, bucket notes, and export a review sample."""
    rc = cfg["rerank"]
    direction = cfg.get("match", {}).get("direction", "anking_to_inhouse")
    is_flipped = direction == "inhouse_to_anking"
    q_col = "inhouse_note_id" if is_flipped else "anking_note_id"
    c_col = "anking_note_id" if is_flipped else "inhouse_note_id"

    if not rc["enabled"]:
        print("Reranking disabled in config. Skipping.")
        return

    long = pd.read_csv(run_dir / "matches_long.csv")
    candidates = long[long["score"] >= rc["min_stage1_score"]].copy()
    print(f"Direction: {direction} | Reranking {len(candidates)}/{len(long)} pairs (score >= {rc['min_stage1_score']})...")
    if candidates.empty:
        raise RuntimeError(f"No pairs met min_stage1_score={rc['min_stage1_score']}.")

    print(f"Loading cross-encoder {rc['model']}...")
    from sentence_transformers import CrossEncoder

    model = CrossEncoder(
        rc["model"],
        max_length=rc["max_length"],
        prompts=rc.get("prompts"),
        default_prompt_name=rc.get("default_prompt_name"),
    )

    if is_flipped:
        pairs = list(zip(candidates["inhouse"].fillna(""), candidates["anking"].fillna("")))
    else:
        pairs = list(zip(candidates["anking"].fillna(""), candidates["inhouse"].fillna("")))
    logits = model.predict(
        pairs,
        batch_size=rc["batch_size"],
        show_progress_bar=True,
        convert_to_numpy=True,
    )
    candidates["rerank_score"] = sigmoid(logits).astype(np.float32)

    del model
    gc.collect()
    import torch
    if torch.backends.mps.is_available():
        torch.mps.empty_cache()

    candidates = candidates.sort_values(
        [q_col, "rerank_score"], ascending=[True, False]
    ).reset_index(drop=True)
    candidates["rerank_rank"] = candidates.groupby(q_col).cumcount() + 1
    candidates.to_csv(run_dir / "reranked_long.csv", index=False)
    print(f"Wrote reranked_long.csv ({len(candidates)} pairs)")

    # Merge best reranked candidate back onto all Stage 1 notes.
    top_rr = candidates[candidates["rerank_rank"] == 1].drop(columns=["rerank_rank"])
    stage1_best = long[long["rank"] == 1].drop(columns=["rank"])

    if is_flipped:
        swap_cols = [
            "anking_note_id", "anking_guid", "yield", "anking", "anking_tags",
            "emb_sim", "kw_sim", "term_overlap", "score",
        ]
    else:
        swap_cols = [
            "inhouse_note_id", "inhouse", "inhouse_tags",
            "emb_sim", "kw_sim", "term_overlap", "score",
        ]
    swap_cols = [col for col in swap_cols if col in top_rr.columns and col in stage1_best.columns]

    best = stage1_best.merge(
        top_rr[[q_col, *swap_cols, "rerank_score"]],
        on=q_col,
        how="left",
        suffixes=("_s1", ""),
    )
    for col in swap_cols:
        best[col] = best[col].fillna(best[f"{col}_s1"])
        best = best.drop(columns=[f"{col}_s1"])
    best[c_col] = best[c_col].astype(int)
    best["rerank_score"] = best["rerank_score"].fillna(0.0)

    best["bucket"] = np.where(
        (best["rerank_score"] >= rc["thresh_covered"]) & (best["term_overlap"] >= rc["min_overlap"]),
        "covered",
        np.where(best["rerank_score"] >= rc["thresh_partial"], "partial", "none"),
    )
    best = best.sort_values("rerank_score", ascending=False).reset_index(drop=True)
    best.to_csv(run_dir / "coverage_reranked.csv", index=False)

    print("\nCoverage after reranking:")
    print(best["bucket"].value_counts().to_string())
    scored = best[best["rerank_score"] > 0]
    print(
        f"Rerank percentiles (non-zero): "
        f"{scored['rerank_score'].quantile([.1, .25, .5, .75, .9]).round(3).to_dict()}"
    )

    # Stratified sample across non-zero rerank scores for hand-labeling.
    if len(scored):
        bins = pd.qcut(scored["rerank_score"], q=10, duplicates="drop")
        per_bin = max(1, rc["label_sample_size"] // bins.nunique())
        sample = (
            scored.groupby(bins, observed=True, group_keys=False)
            .apply(lambda g: g.sample(min(len(g), per_bin), random_state=0))
            .sort_values("rerank_score")
        )
        sample[["score", "rerank_score", "term_overlap", "anking", "inhouse"]].assign(
            label=""  # fill in: same / partial / different
        ).to_csv(run_dir / "review_pairs_reranked.csv", index=False)
        print(f"Exported {len(sample)} pairs to review_pairs_reranked.csv")