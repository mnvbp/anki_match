#!/usr/bin/env python3
"""
Extract subdeck/lecture names from an Anki Krewe .apkg file, merge with
covered.csv (or coverage_judged.csv), and export:
  - Per-lecture AnKing nid: search strings (unsuspend_by_lecture.txt)
  - Per-lecture summary with top AnKing tags (lecture_summary.csv)
  - Per-lecture AnKing tag breakdown (lecture_anking_tags.csv)
  - Full lecture-to-AnKing match table (lecture_anking_matches.csv)
"""

import json
import sqlite3
import tempfile
import zipfile
from collections import Counter
from pathlib import Path

import pandas as pd

# --- Configuration -----------------------------------------------------------
APKG_PATH = Path("data/decks/Anki Krewe T1 Decks.apkg")
MATCH_FILES = [
    Path("data/runs/yield1/covered.csv"),
    # Path("data/runs/yield2/covered.csv"),
]
OUT_DIR = Path("data/runs/by_lecture")

BUCKETS = {"covered"}             # used if passing coverage_judged.csv instead of covered.csv
MIN_SCORE = 0.0                   # optional extra rerank_score floor (0.0 = trust judge/bucket)
POLICY = "allow_overlap"          # "allow_overlap" or "best_match"
LECTURE_FILTER = None             # optional regex string, e.g. r"Cardio|GI"
TAG_PREFIX = "#AK_Step1_v12::#FirstAid::"
TAG_DEPTH = 4                     # 4 = Block::Subject
BATCH_SIZE = 400
# -----------------------------------------------------------------------------


def extract_inhouse_decks(apkg_path: Path) -> pd.DataFrame:
    """Return a DataFrame mapping inhouse_nid -> lecture_name (subdeck path)."""
    with zipfile.ZipFile(apkg_path, "r") as zf:
        names = set(zf.namelist())

        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = Path(tmpdir) / "collection.sqlite"

            # Check collection.anki21b FIRST so we don't read the 1-note collection.anki2 stub
            if "collection.anki21b" in names:
                try:
                    import zstandard as zstd
                except ImportError as e:
                    raise ImportError(
                        "This .apkg uses zstd-compressed collection.anki21b. "
                        "Install zstandard (`uv pip install zstandard`)."
                    ) from e
                with zf.open("collection.anki21b") as src, open(db_path, "wb") as dst:
                    zstd.ZstdDecompressor().copy_stream(src, dst)
            elif "collection.anki21" in names:
                with zf.open("collection.anki21") as src, open(db_path, "wb") as dst:
                    dst.write(src.read())
            elif "collection.anki2" in names:
                with zf.open("collection.anki2") as src, open(db_path, "wb") as dst:
                    dst.write(src.read())
            else:
                raise FileNotFoundError(f"No Anki SQLite DB found in {apkg_path}")

            conn = sqlite3.connect(db_path)
            cur = conn.cursor()

            tables = {
                row[0]
                for row in cur.execute(
                    "SELECT name FROM sqlite_master WHERE type='table'"
                ).fetchall()
            }

            if "decks" in tables:
                deck_map = {
                    int(did): name.replace("\x1f", "::")
                    for did, name in cur.execute("SELECT id, name FROM decks").fetchall()
                }
            else:
                decks_json = cur.execute("SELECT decks FROM col").fetchone()[0]
                deck_map = {
                    int(did): info["name"]
                    for did, info in json.loads(decks_json).items()
                }

            rows = cur.execute("SELECT DISTINCT nid, did FROM cards").fetchall()
            conn.close()

    df = pd.DataFrame(rows, columns=["inhouse_nid", "did"])
    df["lecture_name"] = df["did"].map(deck_map).fillna("Unknown")
    return df[["inhouse_nid", "lecture_name"]].drop_duplicates()


def load_matches(paths: list[Path]) -> pd.DataFrame:
    """Load and concatenate one or more covered.csv / coverage_judged.csv files."""
    frames = []
    for p in paths:
        df = pd.read_csv(p)
        df = df.rename(
            columns={
                "anking_note_id": "anking_nid",
                "inhouse_note_id": "inhouse_nid",
                "anking_id": "anking_nid",
                "inhouse_id": "inhouse_nid",
            }
        )

        required = {"anking_nid", "inhouse_nid", "rerank_score"}
        missing = required - set(df.columns)
        if missing:
            raise ValueError(f"{p} is missing required columns: {missing}")

        if "bucket" in df.columns and BUCKETS:
            df = df[df["bucket"].isin(BUCKETS)].copy()

        if "anking_tags" not in df.columns:
            df["anking_tags"] = ""

        frames.append(df[["anking_nid", "inhouse_nid", "rerank_score", "anking_tags"]])

    combined = pd.concat(frames, ignore_index=True)
    return (
        combined.sort_values("rerank_score", ascending=False)
        .drop_duplicates(subset=["anking_nid", "inhouse_nid"], keep="first")
    )


def build_per_lecture_table(matches: pd.DataFrame, inhouse_decks: pd.DataFrame) -> pd.DataFrame:
    """Merge matched pairs with lecture names, filter, and deduplicate."""
    df = matches[matches["rerank_score"] >= MIN_SCORE].copy()
    df = df.merge(inhouse_decks, on="inhouse_nid", how="left")
    df["lecture_name"] = df["lecture_name"].fillna("Unknown")

    if LECTURE_FILTER:
        df = df[df["lecture_name"].str.contains(LECTURE_FILTER, case=False, na=False)]

    df = df.sort_values("rerank_score", ascending=False)

    if POLICY == "best_match":
        df = df.drop_duplicates(subset=["anking_nid"], keep="first")
    elif POLICY == "allow_overlap":
        df = df.drop_duplicates(subset=["lecture_name", "anking_nid"], keep="first")
    else:
        raise ValueError(f"Unknown POLICY: {POLICY}")

    return df.sort_values(["lecture_name", "rerank_score"], ascending=[True, False])


def extract_matching_tags(tag_str: str, prefix: str, depth: int = 4) -> list[str]:
    """Pull tags starting with `prefix`, truncated to `depth` hierarchy levels."""
    if not isinstance(tag_str, str) or not tag_str:
        return []
    found = set()
    for t in tag_str.split():
        if t.startswith(prefix):
            parts = t.split("::")
            found.add("::".join(parts[:depth]))
    return sorted(found)


def format_batches(nids: list[int], batch_size: int) -> list[str]:
    """Chunk nid list into Anki browser search strings."""
    return [
        " OR ".join(f"nid:{nid}" for nid in nids[i : i + batch_size])
        for i in range(0, len(nids), batch_size)
    ]


def main() -> None:
    """Extract subdecks, merge with matched pairs, and write per-lecture summaries and nid queries."""
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    print(f"Extracting in-house subdecks from {APKG_PATH}...")
    inhouse_decks = extract_inhouse_decks(APKG_PATH)
    print(
        f"  Mapped {inhouse_decks['inhouse_nid'].nunique():,} in-house notes "
        f"across {inhouse_decks['lecture_name'].nunique():,} subdecks."
    )

    print("Loading matched pairs...")
    matches = load_matches(MATCH_FILES)
    per_lecture = build_per_lecture_table(matches, inhouse_decks)

    # 1. Full lecture-to-AnKing mapping table
    mapping_csv = OUT_DIR / "lecture_anking_matches.csv"
    per_lecture.to_csv(mapping_csv, index=False)

    # 2. Per-lecture summary, tag breakdown, and nid search strings
    summary_rows, tag_rows, txt_lines = [], [], []

    for lecture, group in per_lecture.groupby("lecture_name", sort=True):
        nids = group["anking_nid"].astype(int).tolist()
        batches = format_batches(nids, BATCH_SIZE)

        tag_counts: Counter = Counter()
        for t_str in group["anking_tags"]:
            for t in extract_matching_tags(t_str, TAG_PREFIX, TAG_DEPTH):
                tag_counts[t] += 1

        for tag, cnt in tag_counts.most_common():
            tag_rows.append({"lecture_name": lecture, "anking_tag": tag, "anking_notes": cnt})

        top_tags = "; ".join(
            f"{t.removeprefix(TAG_PREFIX)} ({c})" for t, c in tag_counts.most_common(3)
        )

        summary_rows.append(
            {
                "lecture_name": lecture,
                "anking_notes": len(nids),
                "mean_score": round(group["rerank_score"].mean(), 4),
                "min_score": round(group["rerank_score"].min(), 4),
                "top_anking_tags": top_tags,
            }
        )

        txt_lines.append(f"=== {lecture} ({len(nids)} AnKing notes) ===")
        if top_tags:
            txt_lines.append(f"Top tags: {top_tags}")
        for idx, query in enumerate(batches, 1):
            prefix = f"[Batch {idx}/{len(batches)}] " if len(batches) > 1 else ""
            txt_lines.append(f"{prefix}{query}")
        txt_lines.append("")

    if not summary_rows:
        print("No matching lecture pairs found after filtering; nothing to export.")
        return

    summary_df = pd.DataFrame(summary_rows).sort_values("anking_notes", ascending=False)
    summary_csv = OUT_DIR / "lecture_summary.csv"
    summary_df.to_csv(summary_csv, index=False)

    tags_csv = OUT_DIR / "lecture_anking_tags.csv"
    pd.DataFrame(tag_rows).to_csv(tags_csv, index=False)

    queries_txt = OUT_DIR / "unsuspend_by_lecture.txt"
    queries_txt.write_text("\n".join(txt_lines), encoding="utf-8")

    print("\nDone! Wrote:")
    print(f"  - {summary_csv} ({len(summary_df)} lectures)")
    print(f"  - {tags_csv} (AnKing tag counts per lecture)")
    print(f"  - {mapping_csv} ({len(per_lecture):,} lecture-note pairs)")
    print(f"  - {queries_txt}")


if __name__ == "__main__":
    main()