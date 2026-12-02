"""
explore.py: filter, bucket, and inspect AnKing-vs-in-house matches.
Uses the saved embeddings, so it runs in seconds. Edit the config, rerun.

  python explore.py
"""
import re
import numpy as np
import pandas as pd

# ------------------------------ CONFIG ---------------------------------------
ANKING_TAGS_ANY = ["musculoskeletal"]  # keep AnKing notes whose tags contain ANY of these; [] = no filter
INHOUSE_TAGS_ANY = []                  # same for in-house tags; [] = no filter (recommended to start)

MAX_YIELD = None                       # e.g. 2 keeps yield 1-2; None = no yield filter
INCLUDE_NO_YIELD = False               # when MAX_YIELD is set, keep notes with no yield tag?
YIELD_REGEX = r"yield\D*(\d)"          # GUESS: must capture one digit; adjust after checking your tags

THRESH_COVERED = 0.70                  # placeholders until you tune them
THRESH_PARTIAL = 0.60
MIN_OVERLAP = 0.5                      # a "covered" card must also share this fraction of the
                                       # AnKing card's key terms; 0 turns the check off

BAND_LOW, BAND_HIGH = 0.70, 0.80       # score band to print a sample from (for tuning thresholds)
BAND_SAMPLE = 15
# -----------------------------------------------------------------------------

STOP = set("the a an of and or in on to is are with by for as that this which from be at it its can may also".split())


def has_any(tags, terms):
    if not terms:
        return True
    t = tags.lower()
    return any(x.lower() in t for x in terms)


def get_yield(tags):
    m = re.search(YIELD_REGEX, tags, flags=re.I)
    return int(m.group(1)) if m else np.nan


def terms(s):
    s = re.sub(r"(Photo credit|Image licensed).*", "", str(s))
    s = re.sub(r"\b[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}\b", " ", s)
    return {w for w in re.findall(r"[a-z0-9\-']{4,}", s.lower()) if w not in STOP}


def overlap(anking_text, inhouse_text):
    t = terms(anking_text)
    return len(t & terms(inhouse_text)) / len(t) if t else 0.0


# ---- load -------------------------------------------------------------------
a = pd.read_csv("anki_out/anking_notes.csv")
h = pd.read_csv("anki_out/inhouse_notes.csv")
ae = np.load("anki_out/anking_emb.npy")
he = np.load("anki_out/inhouse_emb.npy")
a["tags"] = a["tags"].fillna("")
h["tags"] = h["tags"].fillna("")
a["yield"] = a["tags"].map(get_yield)
print(f"AnKing notes with a parsed yield: {a['yield'].notna().sum()}/{len(a)}")
if a["yield"].notna().any():
    print("Yield values found:", a["yield"].value_counts().sort_index().to_dict())

# ---- filter -----------------------------------------------------------------
a_mask = a["tags"].map(lambda t: has_any(t, ANKING_TAGS_ANY)).values
if MAX_YIELD is not None:
    ok = (a["yield"] <= MAX_YIELD).values
    if INCLUDE_NO_YIELD:
        ok |= a["yield"].isna().values
    a_mask &= ok
h_mask = h["tags"].map(lambda t: has_any(t, INHOUSE_TAGS_ANY)).values

a_sub, ae_sub = a[a_mask].reset_index(drop=True), ae[a_mask]
h_sub, he_sub = h[h_mask].reset_index(drop=True), he[h_mask]
print(f"AnKing notes kept: {len(a_sub)} | in-house notes kept: {len(h_sub)}")
if len(a_sub) == 0 or len(h_sub) == 0:
    raise SystemExit("Nothing left after filtering; check your tag terms.")

# ---- match ------------------------------------------------------------------
sims = ae_sub @ he_sub.T
best = sims.argmax(axis=1)
out = pd.DataFrame({
    "score": sims.max(axis=1),
    "yield": a_sub["yield"],
    "anking": a_sub["text"],
    "inhouse": h_sub["text"].values[best],
    "anking_tags": a_sub["tags"],
    "inhouse_tags": h_sub["tags"].values[best],
    "anking_guid": a_sub["guid"] if "guid" in a_sub else "",
})
out["term_overlap"] = [overlap(x, y) for x, y in zip(out["anking"], out["inhouse"])]

# covered needs a high score AND enough shared terms; high score with low overlap falls to partial
out["bucket"] = np.where(
    (out.score >= THRESH_COVERED) & (out.term_overlap >= MIN_OVERLAP), "covered",
    np.where(out.score >= THRESH_PARTIAL, "partial", "none"),
)
out = out.sort_values("score", ascending=False)

# ---- save -------------------------------------------------------------------
out.to_csv("anki_out/filtered_pairs.csv", index=False)
gaps = out[out.bucket == "none"].sort_values(["yield", "score"], na_position="last")
gaps.to_csv("anki_out/gaps.csv", index=False)

# ---- report -----------------------------------------------------------------
print("\nBucket counts:")
print(out["bucket"].value_counts().to_string())
if out["yield"].notna().any():
    print("\nBuckets by yield:")
    print(pd.crosstab(out["yield"], out["bucket"]).to_string())

pd.set_option("display.max_colwidth", 120)
pd.set_option("display.width", 250)
band = out[(out.score >= BAND_LOW) & (out.score < BAND_HIGH)]
print(f"\n{len(band)} pairs with score in [{BAND_LOW}, {BAND_HIGH}); random sample:")
if len(band):
    print(band.sample(min(BAND_SAMPLE, len(band)), random_state=1)
          [["score", "term_overlap", "anking", "inhouse"]].to_string())

print("\nWrote anki_out/filtered_pairs.csv and anki_out/gaps.csv")

print(out.groupby(pd.cut(out.score, np.arange(0.4, 1.01, 0.05)), observed=True).size()) 

# ---- export pairs for hand-labeling ------------------------------------------
REVIEW_MIN_SCORE = 0.65
review = out[out.score >= REVIEW_MIN_SCORE].copy()
review["label"] = ""   # fill in: same / partial / different
review[["score", "term_overlap", "label", "anking", "inhouse"]].to_csv(
    "anki_out/review_pairs.csv", index=False
)
print(len(review), "pairs written to anki_out/review_pairs.csv")