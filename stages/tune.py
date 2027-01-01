"""Tune stage: grid search thresholds on a hand-labeled CSV to hit target precision.

Can be called from run.py via run(cfg, run_dir) or executed standalone:
    python stages/tune.py path/to/review_pairs_reranked_labeled.csv
    python stages/tune.py --run-dir data/runs/yield1 --min-precision 0.90
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import yaml


LABEL_MAP = {
    "1": "same",
    "0": "different",
    "same": "same",
    "partial": "partial",
    "different": "different",
}


def tune_df(df, score_col=None, positive_labels=("same", "partial"), min_precision=0.90):
    """Grid search score and term-overlap thresholds and print precision/recall and score bands."""
    df = df.copy()
    df["label"] = (
        df["label"]
        .astype(str)
        .str.strip()
        .str.lower()
        .str.replace(r"\.0$", "", regex=True)
        .map(LABEL_MAP)
    )
    df = df[df["label"].isin(["same", "partial", "different"])].copy()

    print(f"Loaded {len(df)} labeled pairs:")
    print(df["label"].value_counts().to_string(), "\n")

    score_col = score_col or ("rerank_score" if "rerank_score" in df.columns else "score")
    print(f"Tuning on column: {score_col!r} | positives: {list(positive_labels)}")
    y = df["label"].isin(positive_labels)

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
    ok = res[res["precision"] >= min_precision].sort_values(
        ["recall", "precision"], ascending=False
    )
    print(f"\nBest combos with precision >= {min_precision}:")
    print(ok.head(10).to_string(index=False), "\n")

    edges = (
        [0, 0.25, 0.50, 0.70, 0.85, 1.0]
        if score_col == "rerank_score"
        else [0, 0.65, 0.70, 0.75, 0.80, 0.85, 1.0]
    )
    df["band"] = pd.cut(df[score_col], edges, include_lowest=True)
    print(pd.crosstab(df["band"], df["label"]))


def run(cfg, run_dir):
    """Load the configured labeled CSV and run threshold tuning."""
    tc = cfg["tune"]
    path = Path(tc["labeled_csv"])
    if not path.exists():
        raise SystemExit(
            f"Labeled file not found: {path}\n"
            "Hand-label review_pairs.csv (or review_pairs_reranked.csv) and save it as review_pairs_labeled.csv."
        )

    df = pd.read_csv(path)
    tune_df(
        df,
        score_col=tc["score_col"],
        positive_labels=tc["positive_labels"],
        min_precision=tc["min_precision"],
    )


def main():
    """CLI entry point for standalone threshold tuning."""
    parser = argparse.ArgumentParser(description="Grid search thresholds on a labeled CSV.")
    parser.add_argument("csv", nargs="?", help="Path to labeled CSV (overrides config.yaml)")
    parser.add_argument("--config", default=None, help="Optional path to YAML config")
    parser.add_argument("--run-dir", default=".", help="Run directory if using config.yaml")
    parser.add_argument("--score-col", default=None, help="Score column (default: auto)")
    parser.add_argument("--min-precision", type=float, default=None, help="Target minimum precision")
    args = parser.parse_args()

    if args.config is not None:
        cfg_path = Path(args.config)
        if not cfg_path.exists():
            raise FileNotFoundError(f"Config file not found: {cfg_path}")
        with open(cfg_path, "r", encoding="utf-8") as f:
            cfg = yaml.safe_load(f) or {}
    else:
        cfg = {}
    tc = cfg.get("tune", {})

    if args.csv:
        path = Path(args.csv)
    elif tc.get("labeled_csv"):
        path = Path(tc["labeled_csv"])
    else:
        path = Path(args.run_dir) / "review_pairs_labeled.csv"

    if not path.exists():
        raise SystemExit(f"Labeled file not found: {path}")

    df = pd.read_csv(path)
    tune_df(
        df,
        score_col=args.score_col or tc.get("score_col"),
        positive_labels=tc.get("positive_labels", ["same", "partial"]),
        min_precision=args.min_precision if args.min_precision is not None else tc.get("min_precision", 0.90),
    )


if __name__ == "__main__":
    main()