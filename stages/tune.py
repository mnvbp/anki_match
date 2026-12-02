"""Stage 4: grid search thresholds on a hand-labeled CSV to hit target precision."""

from pathlib import Path

import numpy as np
import pandas as pd


def run(cfg, run_dir):
    tc = cfg["tune"]
    path = Path(tc["labeled_csv"]) if tc["labeled_csv"] else run_dir / "review_pairs_labeled.csv"
    if not path.exists():
        raise SystemExit(
            f"Labeled file not found: {path}\n"
            "Hand-label review_pairs.csv (or review_pairs_reranked.csv) and save it as review_pairs_labeled.csv."
        )

    df = pd.read_csv(path)
    df = df[df["label"].isin(["same", "partial", "different"])].copy()
    print(f"Loaded {len(df)} labeled pairs from {path.name}:")
    print(df["label"].value_counts().to_string(), "\n")

    score_col = tc["score_col"] or ("rerank_score" if "rerank_score" in df.columns else "score")
    print(f"Tuning on column: {score_col!r} | positives: {tc['positive_labels']}")
    y = df["label"].isin(tc["positive_labels"])

    rows = []
    t_min = 0.20 if score_col == "rerank_score" else 0.60
    for t in np.arange(t_min, 0.96, 0.01):
        for m in np.arange(0.0, 0.60, 0.02):
            pred = (df[score_col] >= t) & (df["term_overlap"] >= m)
            tp = (pred & y).sum()
            prec = tp / pred.sum() if pred.sum() else np.nan
            rec = tp / y.sum() if y.sum() else 0.0
            rows.append((round(t, 2), round(m, 2), round(prec, 3), round(rec, 3), int(pred.sum())))

    res = pd.DataFrame(rows, columns=["thresh_covered", "min_overlap", "precision", "recall", "n_pred"])
    ok = res[res["precision"] >= tc["min_precision"]].sort_values("recall", ascending=False)
    print(f"\nBest combos with precision >= {tc['min_precision']}:")
    print(ok.head(10).to_string(index=False), "\n")

    edges = [0, 0.25, 0.50, 0.70, 0.85, 1.0] if score_col == "rerank_score" else [0, 0.65, 0.70, 0.75, 0.80, 0.85, 1.0]
    df["band"] = pd.cut(df[score_col], edges, include_lowest=True)
    print(pd.crosstab(df["band"], df["label"]))
