"""Stage 1: extract notes from .apkg files, clean text, and embed (caching AnKing globally)."""

import html
import json
import re
import sqlite3
import tempfile
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

CLOZE = re.compile(r"\{\{c\d+::(.*?)(?:::.*?)?\}\}", re.DOTALL)

ARTIFACT_PATTERNS = [
    re.compile(r"(?i)\bphoto\s+credit:.*$"),
    re.compile(r'(?i)"?\bimage(?:\(s\))?\s+licensed\s+by\b.*$'),
    re.compile(r"\b[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}\b"),
    re.compile(r"(?i)\b\d+\s+images?\.?"),
    re.compile(r"\s+y\s*$"),
]

def _extract_db(apkg_path, tmpdir):
    """Pull the SQLite collection out of an .apkg, handling old and new formats."""
    with zipfile.ZipFile(apkg_path) as z:
        names = z.namelist()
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
        con.create_collation(
            "unicase", lambda a, b: (a.lower() > b.lower()) - (a.lower() < b.lower())
        )
        try:
            tables = {r[0] for r in con.execute(
                "select name from sqlite_master where type='table'")}
            field_names, model_names = {}, {}
            if "notetypes" in tables:
                for ntid, _, name in con.execute(
                    "select ntid, ord, name from fields order by ntid, ord"
                ):
                    field_names.setdefault(ntid, []).append(name)
                model_names = dict(con.execute("select id, name from notetypes"))
            else:
                models = json.loads(con.execute("select models from col").fetchone()[0])
                for mid, m in models.items():
                    flds = sorted(m["flds"], key=lambda f: f["ord"])
                    field_names[int(mid)] = [f["name"] for f in flds]
                    model_names[int(mid)] = m["name"]

            rows = []
            for nid, guid, mid, tags, flds in con.execute(
                "select id, guid, mid, tags, flds from notes"
            ):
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


def clean(text):
    prev = None
    while prev != text:
        prev = text
        text = CLOZE.sub(r"\1", text)
    text = re.sub(r"(?is)<(style|script).*?</\1>", " ", text)
    text = re.sub(r"(?i)<br\s*/?>|</(div|p|li|tr)>", ". ", text)
    text = re.sub(r"<[^>]+>", " ", text)
    text = html.unescape(text)
    text = re.sub(r"\[sound:[^\]]*\]", " ", text)
    for pat in ARTIFACT_PATTERNS:
        text = pat.sub(" ", text)
    text = re.sub(r"\s+", " ", text)
    text = re.sub(r"(\. ){2,}", ". ", text)
    return text.strip(" .")


def prepare(df, min_chars):
    df = df.copy()
    df["text"] = df["raw"].map(clean)
    before = len(df)
    is_meta = df["text"].str.lower().str.startswith("acknowledgement of images")
    df = df[(df["text"].str.len() >= min_chars) & ~is_meta].reset_index(drop=True)
    print(f"  kept {len(df)}/{before} after dropping near-empty/metadata notes")
    return df.drop(columns=["raw"])


def encode_texts(texts, model, batch_size):
    return model.encode(
        texts,
        batch_size=batch_size,
        normalize_embeddings=True,
        show_progress_bar=True,
        convert_to_numpy=True,
    )


import shutil

def run(cfg, anking_dir, run_dir, force=False):
    ec = cfg["embed"]
    anking_csv, anking_npy = anking_dir / "anking_notes.csv", anking_dir / "anking_emb.npy"

    inhouse_cache_dir = anking_dir.parent / "inhouse_cache"
    inhouse_cache_dir.mkdir(parents=True, exist_ok=True)
    inhouse_cache_csv = inhouse_cache_dir / "inhouse_notes.csv"
    inhouse_cache_npy = inhouse_cache_dir / "inhouse_emb.npy"

    inhouse_csv, inhouse_npy = run_dir / "inhouse_notes.csv", run_dir / "inhouse_emb.npy"

    need_anking = force or not (anking_csv.exists() and anking_npy.exists())
    need_inhouse_cache = force or not (inhouse_cache_csv.exists() and inhouse_cache_npy.exists())

    if need_anking or need_inhouse_cache:
        print(f"Loading model {ec['model']}...")
        from sentence_transformers import SentenceTransformer
        model = SentenceTransformer(ec["model"])
        model.max_seq_length = ec["max_seq_length"]

    if need_anking:
        print("Preparing & embedding AnKing (cached globally)...")
        anking = prepare(load_deck(cfg["anking_apkg"], ec["anking_fields"]), ec["min_chars"])
        anking_emb = encode_texts(anking["text"].tolist(), model, ec["batch_size"])
        anking.to_csv(anking_csv, index=False)
        np.save(anking_npy, anking_emb)
    else:
        print(f"Using cached AnKing embeddings in {anking_dir}")

    if need_inhouse_cache:
        print("Preparing & embedding in-house deck (cached globally)...")
        inhouse = prepare(load_deck(cfg["inhouse_apkg"], ec["inhouse_fields"]), ec["min_chars"])
        inhouse_emb = encode_texts(inhouse["text"].tolist(), model, ec["batch_size"])
        inhouse.to_csv(inhouse_cache_csv, index=False)
        np.save(inhouse_cache_npy, inhouse_emb)
    else:
        print(f"Using cached in-house embeddings in {inhouse_cache_dir}")

    # Copy cached in-house files into run_dir if not already there
    if force or not (inhouse_csv.exists() and inhouse_npy.exists()):
        shutil.copy2(inhouse_cache_csv, inhouse_csv)
        shutil.copy2(inhouse_cache_npy, inhouse_npy)