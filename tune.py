import pandas as pd, numpy as np

# Use the fixed file if you made it
df = pd.read_csv("anki_out/review_pairs_labeled.csv")
df = df[df["label"].isin(["same", "partial", "different"])].copy()
print(df["label"].value_counts(), "\n")

POSITIVE = {"same"}  # use {"same", "partial"} for the unsuspend/recall goal
y = df["label"].isin(POSITIVE)

rows = []
for t in np.arange(0.60, 0.95, 0.01):
    for m in np.arange(0.0, 0.60, 0.02):
        pred = (df["score"] >= t) & (df["term_overlap"] >= m)
        tp = (pred & y).sum()
        prec = tp / pred.sum() if pred.sum() else np.nan
        rec = tp / y.sum()
        rows.append((round(t, 2), round(m, 2), prec, rec, int(pred.sum())))
res = pd.DataFrame(rows, columns=["thresh_covered", "min_overlap", "precision", "recall", "n_pred"])

ok = res[res["precision"] >= 0.90].sort_values("recall", ascending=False)
print("Best combos with precision >= 0.90:")
print(ok.head(10).to_string(index=False), "\n")

df["band"] = pd.cut(df["score"], [0, 0.65, 0.70, 0.75, 0.80, 0.85, 1.0])
print(pd.crosstab(df["band"], df["label"]))