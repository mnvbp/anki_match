#!/usr/bin/env python3
"""Plot KDE score separation by hand-labeled match class."""

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

# --- Configuration -----------------------------------------------------------
LABELED_CSV = Path("data/eval/yield1_labeled.csv")
OUT_PNG = LABELED_CSV.with_name("score_density_by_label.png")

JUDGE_CUTOFF = 0.70
PARTIAL_CUTOFF = 0.85
COVERED_CUTOFF = 0.93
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

df = pd.read_csv(LABELED_CSV)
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

plt.axvline(JUDGE_CUTOFF, color="#7f8c8d", linestyle=":", linewidth=1.5, label=f"judge min ({JUDGE_CUTOFF})")
plt.axvline(PARTIAL_CUTOFF, color="gray", linestyle="--", linewidth=1.5, label=f"partial ({PARTIAL_CUTOFF})")
plt.axvline(COVERED_CUTOFF, color="black", linestyle="--", linewidth=1.5, label=f"covered ({COVERED_CUTOFF})")

plt.xlim(0, 1)
plt.xlabel("Qwen3 Rerank Score")
plt.ylabel("Density")
plt.title(f"Score Separation by Label ({LABELED_CSV.stem})")
plt.legend(frameon=True)
plt.tight_layout()
plt.savefig(OUT_PNG, dpi=300)
print(f"Saved {OUT_PNG}")
plt.show()