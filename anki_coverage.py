"""
Steps 1-3: load two Anki decks via AnkiConnect, clean the text, embed it.

Setup:
  pip install requests pandas numpy sentence-transformers
  Anki must be open with the AnkiConnect add-on installed (code 2055492159).

Run:
  python anki_embed.py

Outputs (in OUT_DIR):
  inhouse_notes.csv / inhouse_emb.npy
  anking_notes.csv  / anking_emb.npy
Row i of each .npy matches row i of its .csv.
"""

import html
import re
from pathlib import Path
import numpy as np
import pandas as pd
import requests
import io
import json
import sqlite3
import tempfile
import zipfile

# ----------------------------- CONFIG ---------------------------------------
INHOUSE_APKG = "Anki Krewe T1 Decks__T1.02 MSK1.apkg"
ANKING_APKG = "AnKing Step Deck.apkg"

# Which fields count as "the fact". None = use all non-empty fields.
# Check your note type's field names in Anki (Browse > Fields) and adjust.
INHOUSE_FIELDS = None
ANKING_FIELDS = ["Text", "Extra"]           # AnKing's cloze note: Text + Extra

MODEL_NAME = "pritamdeka/BioBERT-mnli-snli-scinli-scitail-mednli-stsb"       # swap for a biomedical model to compare
MIN_CHARS = 15                              # drop notes with less text than this
OUT_DIR = Path("anki_out")
ANKICONNECT_URL = "http://localhost:8765"
# -----------------------------------------------------------------------------


# ---- 1. LOAD ----------------------------------------------------------------
def _extract_db(apkg_path, tmpdir):
    """Pull the SQLite collection out of an .apkg, handling old and new formats."""
    with zipfile.ZipFile(apkg_path) as z:
        names = z.namelist()
        # Newest format first; the plain .anki2 in new exports is only a stub.
        for name in ("collection.anki21b", "collection.anki21", "collection.anki2"):
            if name in names:
                data = z.read(name)
                if name.endswith("anki21b"):
                    import zstandard
                    data = zstandard.ZstdDecompressor().decompressobj().decompress(data)
                out = Path(tmpdir) / "collection.sqlite"
                out.write_bytes(data)
                return out
    raise RuntimeError(f"No collection database found in {apkg_path}")


def load_deck(apkg_path, fields=None):
    """One row per note, read straight from an .apkg file."""
    with tempfile.TemporaryDirectory() as tmp:
        con = sqlite3.connect(_extract_db(apkg_path, tmp))
        # New-format files use a custom collation; register a stand-in.
        con.create_collation(
            "unicase", lambda a, b: (a.lower() > b.lower()) - (a.lower() < b.lower())
        )
        try:
            tables = {r[0] for r in con.execute(
                "select name from sqlite_master where type='table'")}
            field_names, model_names = {}, {}
            if "notetypes" in tables:            # newer schema
                for ntid, _, name in con.execute(
                        "select ntid, ord, name from fields order by ntid, ord"):
                    field_names.setdefault(ntid, []).append(name)
                model_names = dict(con.execute("select id, name from notetypes"))
            else:                                # older schema: models stored as JSON
                models = json.loads(con.execute("select models from col").fetchone()[0])
                for mid, m in models.items():
                    flds = sorted(m["flds"], key=lambda f: f["ord"])
                    field_names[int(mid)] = [f["name"] for f in flds]
                    model_names[int(mid)] = m["name"]

            rows = []
            for nid, guid, mid, tags, flds in con.execute(
                    "select id, guid, mid, tags, flds from notes"):
                names = field_names.get(mid, [])
                values = dict(zip(names, flds.split("\x1f")))
                use = fields if fields else names
                raw = " ".join(values[f] for f in use if values.get(f, "").strip())
                rows.append({
                    "note_id": nid,
                    "guid": guid,
                    "model": model_names.get(mid, ""),
                    "tags": tags.strip(),
                    "raw": raw,
                })
        finally:
            con.close()
    print(f"{apkg_path}: {len(rows)} notes")
    return pd.DataFrame(rows)


# ---- 2. CLEAN ---------------------------------------------------------------
CLOZE = re.compile(r"\{\{c\d+::(.*?)(?:::.*?)?\}\}", re.DOTALL)


def clean(text):
    # Expand clozes to their answers, looping to handle nesting.
    prev = None
    while prev != text:
        prev = text
        text = CLOZE.sub(r"\1", text)
    text = re.sub(r"(?is)<(style|script).*?</\1>", " ", text)   # drop style/script
    text = re.sub(r"(?i)<br\s*/?>|</(div|p|li|tr)>", ". ", text)  # keep sentence breaks
    text = re.sub(r"<[^>]+>", " ", text)                        # strip remaining tags
    text = html.unescape(text)
    text = re.sub(r"\[sound:[^\]]*\]", " ", text)               # audio refs
    text = re.sub(r"\s+", " ", text)
    text = re.sub(r"(\. ){2,}", ". ", text)
    return text.strip(" .")


def prepare(df):
    df = df.copy()
    df["text"] = df["raw"].map(clean)
    before = len(df)
    df = df[df["text"].str.len() >= MIN_CHARS].reset_index(drop=True)
    print(f"  kept {len(df)}/{before} after dropping near-empty notes")
    return df.drop(columns=["raw"])


# ---- 3. EMBED ---------------------------------------------------------------
def embed(texts, model):
    return model.encode(
        texts,
        batch_size=64,
        normalize_embeddings=True,   # unit vectors: cosine similarity = dot product
        show_progress_bar=True,
        convert_to_numpy=True,
    )


def main():
    OUT_DIR.mkdir(exist_ok=True)

    print("Loading decks...")
    inhouse = prepare(load_deck(INHOUSE_APKG, INHOUSE_FIELDS))
    anking = prepare(load_deck(ANKING_APKG, ANKING_FIELDS))

    # Eyeball a few cleaned notes before spending time on embedding.
    print("\nSample cleaned in-house notes:")
    for t in inhouse["text"].head(3):
        print(" -", t[:200])
    print("\nSample cleaned AnKing notes:")
    for t in anking["text"].head(3):
        print(" -", t[:200])

    print(f"\nLoading model {MODEL_NAME}...")
    from sentence_transformers import SentenceTransformer
    model = SentenceTransformer(MODEL_NAME)
    model.max_seq_length = 256   # cards are short; this keeps it fast

    print("Embedding in-house...")
    inhouse_emb = embed(inhouse["text"].tolist(), model)
    print("Embedding AnKing...")
    anking_emb = embed(anking["text"].tolist(), model)

    inhouse.to_csv(OUT_DIR / "inhouse_notes.csv", index=False)
    anking.to_csv(OUT_DIR / "anking_notes.csv", index=False)
    np.save(OUT_DIR / "inhouse_emb.npy", inhouse_emb)
    np.save(OUT_DIR / "anking_emb.npy", anking_emb)
    print(f"\nDone. Saved to {OUT_DIR.resolve()}")


if __name__ == "__main__":
    main()

"""
Step 4: for each AnKing note, find its best in-house matches and bucket coverage.

Run after anki_embed.py:
  pip install scikit-learn   (plus the packages from before)
  python anki_match.py

Outputs (in OUT_DIR):
  matches_long.csv      every AnKing note x its top-K in-house candidates, with scores
  coverage.csv          one row per AnKing note: best match, scores, bucket
  label_sample.csv      ~100 pairs spread across the score range, for hand-labeling
  tag_summary.csv       bucket counts per AnKing tag (if TAG_PREFIX matches anything)
"""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

# ----------------------------- CONFIG ---------------------------------------
OUT_DIR = Path("anki_out")
TOP_K = 5
KEYWORD_WEIGHT = 0.3          # 0 = embeddings only, 1 = keywords only

# Starting thresholds on the combined score. These are guesses:
# tune them using label_sample.csv before trusting the buckets.
THRESH_COVERED = 0.75
THRESH_PARTIAL = 0.60

# For the per-tag summary. Check your AnKing tag names and adjust.
TAG_PREFIX = "#AK_Step1"
TAG_DEPTH = 3                 # keep this many "::" levels of the tag
LABEL_SAMPLE_SIZE = 100
CHUNK = 2048
# -----------------------------------------------------------------------------


def top_k_matches(anking_emb, inhouse_emb, k):
    """Chunked cosine search (embeddings are unit-normalized, so dot product works)."""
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
    """TF-IDF cosine for just the candidate pairs. Catches shared drug/gene/eponym terms."""
    vec = TfidfVectorizer(
        sublinear_tf=True, ngram_range=(1, 2), min_df=2, stop_words="english"
    )
    vec.fit(list(anking_text) + list(inhouse_text))
    A = vec.transform(anking_text)
    B = vec.transform(inhouse_text)
    out = np.zeros(idx.shape, dtype=np.float32)
    for j in range(idx.shape[1]):
        out[:, j] = np.asarray(A.multiply(B[idx[:, j]]).sum(axis=1)).ravel()
    return out


def bucket(score):
    if score >= THRESH_COVERED:
        return "covered"
    if score >= THRESH_PARTIAL:
        return "partial"
    return "none"


def main():
    anking = pd.read_csv(OUT_DIR / "anking_notes.csv")
    inhouse = pd.read_csv(OUT_DIR / "inhouse_notes.csv")
    anking_emb = np.load(OUT_DIR / "anking_emb.npy")
    inhouse_emb = np.load(OUT_DIR / "inhouse_emb.npy")

    print("Searching top candidates...")
    idx, emb_sim = top_k_matches(anking_emb, inhouse_emb, TOP_K)
    kw_sim = keyword_scores(anking["text"].fillna(""), inhouse["text"].fillna(""), idx)
    combined = (1 - KEYWORD_WEIGHT) * emb_sim + KEYWORD_WEIGHT * kw_sim

    # Re-sort each row's candidates by the combined score.
    order = np.argsort(-combined, axis=1)
    idx = np.take_along_axis(idx, order, axis=1)
    emb_sim = np.take_along_axis(emb_sim, order, axis=1)
    kw_sim = np.take_along_axis(kw_sim, order, axis=1)
    combined = np.take_along_axis(combined, order, axis=1)

    # Long table: every candidate pair.
    k = idx.shape[1]
    long = pd.DataFrame(
        {
            "anking_note_id": np.repeat(anking["note_id"].values, k),
            "anking_text": np.repeat(anking["text"].values, k),
            "inhouse_note_id": inhouse["note_id"].values[idx.ravel()],
            "inhouse_text": inhouse["text"].values[idx.ravel()],
            "rank": np.tile(np.arange(1, k + 1), len(anking)),
            "emb_sim": emb_sim.ravel(),
            "kw_sim": kw_sim.ravel(),
            "score": combined.ravel(),
        }
    )
    long.to_csv(OUT_DIR / "matches_long.csv", index=False)

    # One row per AnKing note: its best candidate and bucket.
    best = long[long["rank"] == 1].reset_index(drop=True)
    best["bucket"] = best["score"].map(bucket)
    best["anking_tags"] = anking["tags"].values
    best.to_csv(OUT_DIR / "coverage.csv", index=False)

    print("\nCoverage (AnKing notes by bucket):")
    print(best["bucket"].value_counts().to_string())
    print(f"\nScore percentiles: {best['score'].quantile([.1,.25,.5,.75,.9]).round(3).to_dict()}")

    # Hand-labeling sample: stratified across the score range so you see the
    # borderline pairs, not just obvious ones.
    bins = pd.qcut(best["score"], q=10, duplicates="drop")
    per_bin = max(1, LABEL_SAMPLE_SIZE // bins.nunique())
    sample = (
        best.groupby(bins, observed=True, group_keys=False)
        .apply(lambda g: g.sample(min(len(g), per_bin), random_state=0))
        .sort_values("score")
    )
    sample[["anking_note_id", "anking_text", "inhouse_note_id", "inhouse_text", "score"]].assign(
        label=""  # fill with: same / partial / different
    ).to_csv(OUT_DIR / "label_sample.csv", index=False)

    # Per-tag summary.
    tag_rows = []
    for tags, b in zip(best["anking_tags"].fillna(""), best["bucket"]):
        seen = set()
        for t in tags.split():
            if t.startswith(TAG_PREFIX):
                seen.add("::".join(t.split("::")[:TAG_DEPTH]))
        tag_rows += [{"tag": t, "bucket": b} for t in seen]
    if tag_rows:
        summary = (
            pd.DataFrame(tag_rows)
            .pivot_table(index="tag", columns="bucket", aggfunc="size", fill_value=0)
        )
        for col in ("covered", "partial", "none"):
            if col not in summary:
                summary[col] = 0
        summary["total"] = summary[["covered", "partial", "none"]].sum(axis=1)
        summary["pct_covered"] = (summary["covered"] / summary["total"]).round(3)
        summary.sort_values("total", ascending=False).to_csv(OUT_DIR / "tag_summary.csv")
        print(f"\nWrote tag_summary.csv ({len(summary)} tags)")
    else:
        print(f"\nNo tags started with {TAG_PREFIX!r}; adjust TAG_PREFIX to see a tag summary.")

    print(f"\nDone. Outputs in {OUT_DIR.resolve()}")


if __name__ == "__main__":
    main()