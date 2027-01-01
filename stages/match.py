"""Match stage: filter notes by tag/yield, find Top-K candidates, and score term overlap."""

import re

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

STOP = set(
    "the a an of and or in on to is are with by for as that this which from be at it its can may also".split()
)
CHUNK = 2048


def has_all(tags, terms):
    """Return True if all terms appear in tags (case-insensitive)."""
    if not terms:
        return True
    t = tags.lower()
    return all(x.lower() in t for x in terms)


def has_any(tags, terms):
    """Return True if any term appears in tags (case-insensitive), or if terms is empty."""
    if not terms:
        return True
    t = tags.lower()
    return any(x.lower() in t for x in terms)


def get_yield(tags, pattern):
    """Extract integer yield rating from tags using regex, or NaN if absent."""
    m = re.search(pattern, tags, flags=re.I)
    return int(m.group(1)) if m else np.nan


def extract_terms(s):
    """Extract normalized content words (4+ chars, excluding stopwords and UUIDs)."""
    s = re.sub(r"(Photo credit|Image licensed).*", "", str(s))
    s = re.sub(r"\b[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}\b", " ", s)
    return {w for w in re.findall(r"[a-z0-9\-']{4,}", s.lower()) if w not in STOP}


def term_overlap(anking_text, inhouse_text):
    """Compute fraction of AnKing terms present in the in-house text."""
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
    """Compute TF-IDF cosine similarity for each (AnKing, candidate) pair in idx."""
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

def run(cfg, cache_dir, run_dir):
    """Filter decks, retrieve Top-K matches, blend optional TF-IDF scores, and write matches_long.csv."""
    mc = cfg["match"]
    direction = mc.get("direction", "anking_to_inhouse")
    if direction not in ("anking_to_inhouse", "inhouse_to_anking"):
        raise ValueError(
            f"Unknown match.direction: {direction!r} "
            "(expected 'anking_to_inhouse' or 'inhouse_to_anking')"
        )
    is_flipped = direction == "inhouse_to_anking"

    a = pd.read_csv(cache_dir / "anking_notes.csv")
    h = pd.read_csv(cache_dir / "inhouse_notes.csv")
    ae = np.load(cache_dir / "anking_emb.npy")
    he = np.load(cache_dir / "inhouse_emb.npy")

    a["tags"] = a["tags"].fillna("")
    h["tags"] = h["tags"].fillna("")
    a["yield"] = a["tags"].map(lambda t: get_yield(t, mc["yield_regex"]))

    # ---- filter -------------------------------------------------------------
    a_mask = a["tags"].map(lambda t: has_all(t, mc["anking_tags_all"])).values
    if mc["max_yield"] is not None:
        ok = (a["yield"] <= mc["max_yield"]).values
        if mc["include_no_yield"]:
            ok |= a["yield"].isna().values
        a_mask &= ok
    h_mask = h["tags"].map(lambda t: has_any(t, mc["inhouse_tags_any"])).values

    a_sub, ae_sub = a[a_mask].reset_index(drop=True), ae[a_mask]
    h_sub, he_sub = h[h_mask].reset_index(drop=True), he[h_mask]
    print(f"Direction: {direction} | AnKing kept: {len(a_sub)}/{len(a)} | in-house kept: {len(h_sub)}/{len(h)}")
    if len(a_sub) == 0 or len(h_sub) == 0:
        raise SystemExit("Nothing left after filtering; check your tag/yield settings.")

    # ---- top-K search + optional TF-IDF blend -------------------------------
    if is_flipped:
        idx, emb_sim = top_k_matches(he_sub, ae_sub, mc["top_k"])
    else:
        idx, emb_sim = top_k_matches(ae_sub, he_sub, mc["top_k"])

    kw_w = mc["keyword_weight"]
    if kw_w > 0:
        if is_flipped:
            kw_sim = keyword_scores(h_sub["text"].fillna(""), a_sub["text"].fillna(""), idx)
        else:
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
    if is_flipped:
        cand_i = idx.ravel()
        long = pd.DataFrame({
            "anking_note_id": a_sub["note_id"].values[cand_i],
            "anking_guid": a_sub["guid"].values[cand_i] if "guid" in a_sub else "",
            "yield": a_sub["yield"].values[cand_i],
            "anking": a_sub["text"].values[cand_i],
            "anking_tags": a_sub["tags"].values[cand_i],
            "inhouse_note_id": np.repeat(h_sub["note_id"].values, k),
            "inhouse": np.repeat(h_sub["text"].values, k),
            "inhouse_tags": np.repeat(h_sub["tags"].values, k),
            "rank": np.tile(np.arange(1, k + 1), len(h_sub)),
            "emb_sim": emb_sim.ravel(),
            "kw_sim": kw_sim.ravel(),
            "score": combined.ravel(),
        })
        long["term_overlap"] = [
            term_overlap(y, x) for x, y in zip(long["anking"], long["inhouse"])
        ]
    else:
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
    print(f"Wrote matches_long.csv ({len(long)} pairs)")