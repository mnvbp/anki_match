import numpy as np, pandas as pd

a = pd.read_csv("anki_out/anking_notes.csv")
h = pd.read_csv("anki_out/inhouse_notes.csv")
ae = np.load("anki_out/anking_emb.npy")
he = np.load("anki_out/inhouse_emb.npy")

sims = ae @ he.T                      # every AnKing card vs every in-house card
best = sims.argmax(axis=1)            # best in-house match for each AnKing card

out = pd.DataFrame({
    "score": sims.max(axis=1),
    "anking": a["text"],
    "inhouse": h["text"].values[best],
    "anking_tags": a["tags"],
}).sort_values("score", ascending=False)

out.to_csv("anki_out/top_pairs.csv", index=False)

pd.set_option("display.max_colwidth", 110)
pd.set_option("display.width", 250)
print(out.head(20)[["score", "anking", "inhouse"]].to_string())