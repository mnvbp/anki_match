"""Stage 2: filter by tag/yield, find Top-K candidates, score overlap, and bucket."""

import re

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

STOP = set(
    "the a an of and or in on to is are with by for as that this which from be at it its can may also".split()
)
CHUNK = 2048


def has_any(tags, terms):
    if not terms:
        return True
    t = tags.lower()
    return any(x.lower() in t for x in terms)


def get_yield(tags, pattern):
    m = re.search(pattern, tags, flags=re.I)
    return int(m.group(1)) if m else np.nan


def extract_terms(s):
    s = re.sub(r"(Photo credit|Image licensed).*", "", str(s))
    s = re.sub(r"\b[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}\b", " ", s)
    return {w for w in re.findall(r"[a-z0-9\-']{4,}", s.lower()) if w not in STOP}


def term_overlap(anking_text, inhouse_text):
    t = extract_terms(anking_text)
    return len(t & extract_terms(inhouse_text)) / len(t) if t else 0.0


def top_k_matches(anking_emb, inhouse_emb, k):
    """Chunked cosine search (unit-normalized vectors -> dot product)."""
    k = min(k, inhouse_emb.shape[0])
    all_idx, all_sim = [], []
    for i in range(0, anking_emb.shape[0], CHUNK):
        sims = anking_emb[i : i + CHUNK] @ inhouse_emb.T
        idx = np.argpartition(-sims, k - 1, axis=1)[:, :k]
        part = np.take_along_axis(sims, idx, axis=1)
        order = np.argsort(-part, axis=1)
        all_idx.append(np.take_along_axis(idx, order, axis=1))
        all_sim.append(np.take_along_axis(part, order, axis=1))
    return np.vstack(all_idx), np.vstack(all_sim)


def keyword_scores(anking_text, inhouse_text, idx):
    corpus = list(anking_text) + list(inhouse_text)
    vec = TfidfVectorizer(
        sublinear_tf=True,
        ngram_range=(1, 2),
        min_df=2 if len(corpus) >= 10 else 1,
        stop_words="english",
    )
    vec.fit(corpus)
    A = vec.transform(anking_text)
    B = vec.transform(inhouse_text)
    out = np.zeros(idx.shape, dtype=np.float32)
    for j in range(idx.shape[1]):
        out[:, j] = np.asarray(A.multiply(B[idx[:, j]]).sum(axis=1)).ravel()
    return out


def write_tag_summary(df, out_path, prefix, depth):
    tag_rows = []
    for tags, b in zip(df["anking_tags"].fillna(""), df["bucket"]):
        seen = set()
        for t in tags.split():
            if t.startswith(prefix):
                seen.add("::".join(t.split("::")[:depth]))
        tag_rows += [{"tag": t, "bucket": b} for t in seen]
    if not tag_rows:
        print(f"No tags started with {prefix!r}; skipping {out_path.name}.")
        return
    summary = (
        pd.DataFrame(tag_rows)
        .pivot_table(index="tag", columns="bucket", aggfunc="size", fill_value=0)
    )
    for col in ("covered", "partial", "none"):
        if col not in summary:
            summary[col] = 0
    summary["total"] = summary[["covered", "partial", "none"]].sum(axis=1)
    summary["pct_covered"] = (summary["covered"] / summary["total"]).round(3)
    summary.sort_values("total", ascending=False).to_csv(out_path)
    print(f"Wrote {out_path.name} ({len(summary)} tags)")


def run(cfg, anking_dir, run_dir):
    mc = cfg["match"]

    a = pd.read_csv(anking_dir / "anking_notes.csv")
    h = pd.read_csv(run_dir / "inhouse_notes.csv")
    ae = np.load(anking_dir / "anking_emb.npy")
    he = np.load(run_dir / "inhouse_emb.npy")

    a["tags"] = a["tags"].fillna("")
    h["tags"] = h["tags"].fillna("")
    a["yield"] = a["tags"].map(lambda t: get_yield(t, mc["yield_regex"]))

    # ---- filter -------------------------------------------------------------
    a_mask = a["tags"].map(lambda t: has_any(t, mc["anking_tags_any"])).values
    if mc["max_yield"] is not None:
        ok = (a["yield"] <= mc["max_yield"]).values
        if mc["include_no_yield"]:
            ok |= a["yield"].isna().values
        a_mask &= ok
    h_mask = h["tags"].map(lambda t: has_any(t, mc["inhouse_tags_any"])).values

    a_sub, ae_sub = a[a_mask].reset_index(drop=True), ae[a_mask]
    h_sub, he_sub = h[h_mask].reset_index(drop=True), he[h_mask]
    print(f"AnKing kept: {len(a_sub)}/{len(a)} | in-house kept: {len(h_sub)}/{len(h)}")
    if len(a_sub) == 0 or len(h_sub) == 0:
        raise SystemExit("Nothing left after filtering; check your tag/yield settings.")

    # ---- top-K search + optional TF-IDF blend -------------------------------
    idx, emb_sim = top_k_matches(ae_sub, he_sub, mc["top_k"])
    kw_w = mc["keyword_weight"]
    if kw_w > 0:
        kw_sim = keyword_scores(a_sub["text"].fillna(""), h_sub["text"].fillna(""), idx)
        combined = (1 - kw_w) * emb_sim + kw_w * kw_sim
    else:
        kw_sim = np.zeros_like(emb_sim)
        combined = emb_sim

    order = np.argsort(-combined, axis=1)
    idx = np.take_along_axis(idx, order, axis=1)
    emb_sim = np.take_along_axis(emb_sim, order, axis=1)
    kw_sim = np.take_along_axis(kw_sim, order, axis=1)
    combined = np.take_along_axis(combined, order, axis=1)

    k = idx.shape[1]
    long = pd.DataFrame({
        "anking_note_id": np.repeat(a_sub["note_id"].values, k),
        "anking_guid": np.repeat(a_sub["guid"].values, k) if "guid" in a_sub else "",
        "yield": np.repeat(a_sub["yield"].values, k),
        "anking": np.repeat(a_sub["text"].values, k),
        "anking_tags": np.repeat(a_sub["tags"].values, k),
        "inhouse_note_id": h_sub["note_id"].values[idx.ravel()],
        "inhouse": h_sub["text"].values[idx.ravel()],
        "inhouse_tags": h_sub["tags"].values[idx.ravel()],
        "rank": np.tile(np.arange(1, k + 1), len(a_sub)),
        "emb_sim": emb_sim.ravel(),
        "kw_sim": kw_sim.ravel(),
        "score": combined.ravel(),
    })
    long["term_overlap"] = [
        term_overlap(x, y) for x, y in zip(long["anking"], long["inhouse"])
    ]
    long.to_csv(run_dir / "matches_long.csv", index=False)

    # ---- best match per AnKing note + bucketing -----------------------------
    best = long[long["rank"] == 1].drop(columns=["rank"]).copy()
    best["bucket"] = np.where(
        (best["score"] >= mc["thresh_covered"]) & (best["term_overlap"] >= mc["min_overlap"]),
        "covered",
        np.where(best["score"] >= mc["thresh_partial"], "partial", "none"),
    )
    best = best.sort_values("score", ascending=False).reset_index(drop=True)
    best.to_csv(run_dir / "coverage.csv", index=False)

    gaps = best[best["bucket"] == "none"].sort_values(["yield", "score"], na_position="last")
    gaps.to_csv(run_dir / "gaps.csv", index=False)

    review = best[best["score"] >= mc["review_min_score"]].copy()
    review["label"] = ""  # fill in: same / partial / different
    review[["score", "term_overlap", "label", "anking", "inhouse"]].to_csv(
        run_dir / "review_pairs.csv", index=False
    )

    write_tag_summary(best, run_dir / "tag_summary.csv", mc["tag_prefix"], mc["tag_depth"])

    # ---- report -------------------------------------------------------------
    print("\nBucket counts:")
    print(best["bucket"].value_counts().to_string())
    if best["yield"].notna().any():
        print("\nBuckets by yield:")
        print(pd.crosstab(best["yield"], best["bucket"]).to_string())

    pd.set_option("display.max_colwidth", 120)
    pd.set_option("display.width", 250)
    band = best[(best["score"] >= mc["band_low"]) & (best["score"] < mc["band_high"])]
    print(f"\n{len(band)} pairs in [{mc['band_low']}, {mc['band_high']}); sample:")
    if len(band):
        print(
            band.sample(min(mc["band_sample"], len(band)), random_state=1)[
                ["score", "term_overlap", "anking", "inhouse"]
            ].to_string()
        )
    print(f"\nExported {len(review)} pairs to review_pairs.csv")
