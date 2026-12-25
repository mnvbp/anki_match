import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

# Load your labeled pairs
df = pd.read_csv("data/runs/allhighyield/review_pairs_reranked_labeled.csv")

# Auto-detect the rerank score column
score_col = next(c for c in ["rerank_score", "score", "qwen_score"] if c in df.columns)

palette = {
    "different": "#e74c3c",  # red
    "partial": "#f1c40f",    # gold
    "same": "#2ecc71",       # green
}

plt.figure(figsize=(10, 5.5))

for label in ["different", "partial", "same"]:
    subset = df[df["label"] == label]
    sns.kdeplot(
        data=subset,
        x=score_col,
        label=f"{label} (n={len(subset)})",
        color=palette[label],
        fill=True,
        alpha=0.35,
        linewidth=2,
        clip=(0, 1),          # keeps density inside [0, 1]
        bw_adjust=0.7,        # lower = sharper peaks, higher = smoother
    )

# Cutoff lines
plt.axvline(0.25, color="gray", linestyle="--", linewidth=1.5, label="partial cutoff (0.25)")
plt.axvline(0.85, color="black", linestyle="--", linewidth=1.5, label="covered cutoff (0.85)")

plt.xlim(0, 1)
plt.xlabel("Qwen3 Rerank Score")
plt.ylabel("Density")
plt.title("Score Separation by Label (Qwen3-Reranker-8B)")
plt.legend(frameon=True)
plt.tight_layout()
plt.savefig("score_density_by_label.png", dpi=300)
plt.show()