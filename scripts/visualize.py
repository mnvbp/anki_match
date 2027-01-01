#!/usr/bin/env python3
"""Plot KDE score separation by hand-labeled match class."""

import argparse
from pathlib import Path

import matplotlib
import pandas as pd
import seaborn as sns

# --- Defaults ----------------------------------------------------------------
DEFAULT_JUDGE_CUTOFF = 0.70
DEFAULT_PARTIAL_CUTOFF = 0.85
DEFAULT_COVERED_CUTOFF = 0.93
# -----------------------------------------------------------------------------

LABEL_MAP = {
    "1": "same",
    "0": "different",
    "same": "same",
    "partial": "partial",
    "different": "different",
}

PALETTE = {
    "different": "#e74c3c",  # red
    "partial": "#f1c40f",    # gold
    "same": "#2ecc71",       # green
}


def main():
    ap = argparse.ArgumentParser(description="Plot KDE score separation by hand-labeled match class.")
    ap.add_argument("--csv", required=True, help="Path to labeled CSV")
    ap.add_argument("--out", default=None, help="Output PNG path (default: <csv_dir>/score_density_by_label.png)")
    ap.add_argument("--judge-cutoff", type=float, default=DEFAULT_JUDGE_CUTOFF)
    ap.add_argument("--partial-cutoff", type=float, default=DEFAULT_PARTIAL_CUTOFF)
    ap.add_argument("--covered-cutoff", type=float, default=DEFAULT_COVERED_CUTOFF)
    ap.add_argument("--no-show", action="store_true", help="Save PNG without opening a GUI window")
    args = ap.parse_args()

    if args.no_show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    labeled_csv = Path(args.csv)
    if not labeled_csv.exists():
        raise SystemExit(f"Labeled file not found: {labeled_csv}")

    out_png = Path(args.out) if args.out else labeled_csv.with_name("score_density_by_label.png")
    out_png.parent.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(labeled_csv)
    df["label"] = (
        df["label"]
        .astype(str)
        .str.strip()
        .str.lower()
        .str.replace(r"\.0$", "", regex=True)
        .map(LABEL_MAP)
    )

    score_col = next(c for c in ["rerank_score", "score", "qwen_score"] if c in df.columns)

    plt.figure(figsize=(10, 5.5))

    for label in ["different", "partial", "same"]:
        subset = df[df["label"] == label]
        if len(subset) < 2:
            continue
        sns.kdeplot(
            data=subset,
            x=score_col,
            label=f"{label} (n={len(subset)})",
            color=PALETTE[label],
            fill=True,
            alpha=0.35,
            linewidth=2,
            clip=(0, 1),
            bw_adjust=0.7,
        )

    plt.axvline(args.judge_cutoff, color="#7f8c8d", linestyle=":", linewidth=1.5, label=f"judge min ({args.judge_cutoff})")
    plt.axvline(args.partial_cutoff, color="gray", linestyle="--", linewidth=1.5, label=f"partial ({args.partial_cutoff})")
    plt.axvline(args.covered_cutoff, color="black", linestyle="--", linewidth=1.5, label=f"covered ({args.covered_cutoff})")

    plt.xlim(0, 1)
    plt.xlabel("Qwen3 Rerank Score")
    plt.ylabel("Density")
    plt.title(f"Score Separation by Label ({labeled_csv.stem})")
    plt.legend(frameon=True)
    plt.tight_layout()
    plt.savefig(out_png, dpi=300)
    print(f"Saved {out_png}")
    if not args.no_show:
        plt.show()


if __name__ == "__main__":
    main()
