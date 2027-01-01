"""On-the-fly coverage statistics by First Aid system, subject, yield, and in-house lecture."""

import json
import re
import sqlite3
import tempfile
import zipfile
from collections import Counter
from pathlib import Path

import pandas as pd

FIRSTAID_PATTERN = re.compile(r"#AK_Step1_v12::#FirstAid::([^:\s]+)(?:::([^:\s]+))?")
YIELD_TAG_PATTERN = re.compile(r"yield\D*(\d)", flags=re.I)


def extract_yield_num(row, tag_col: str) -> int | None:
    """Return integer yield rating from the 'yield' column or tags, or None if absent."""
    if "yield" in row and pd.notna(row["yield"]):
        return int(row["yield"])
    m = YIELD_TAG_PATTERN.search(str(row[tag_col]))
    return int(m.group(1)) if m else None


def format_yield_label(y: float | None) -> str:
    """Format numeric yield rating for display and CSV output."""
    return f"Yield {int(y)}" if y is not None and pd.notna(y) else "No Yield"


def normalize_subject_category(subject: str) -> str:
    """Strip leading numeric prefix (e.g. '03_Physiology' -> 'Physiology') for cross-system grouping."""
    cleaned = re.sub(r"^\d+_", "", (subject or "General").strip())
    return cleaned.replace("_", " ") or "General"


def load_deck_yield_counts(anking_notes_path: Path | None) -> dict[int | None, int]:
    """Count total notes per yield rating in the cached anking_notes.csv."""
    if anking_notes_path is None or not Path(anking_notes_path).exists():
        return {}
    notes = pd.read_csv(anking_notes_path, usecols=["tags"])
    counts: Counter = Counter()
    for tag_str in notes["tags"].astype(str):
        m = YIELD_TAG_PATTERN.search(tag_str)
        counts[int(m.group(1)) if m else None] += 1
    return dict(counts)


def compute_yield_totals(
    df: pd.DataFrame,
    anking_notes_path: Path | None = None,
) -> pd.DataFrame:
    """Build a Yield 1–5 (plus any other present yields) summary table with a Total row."""
    tag_col = next((c for c in ["anking_tags", "tags", "anking_tag"] if c in df.columns), None)
    if not tag_col:
        raise ValueError(f"Could not find tags column. Available columns: {list(df.columns)}")

    deck_counts = load_deck_yield_counts(anking_notes_path)

    work = df.copy()
    work["yield_num"] = work.apply(lambda r: extract_yield_num(r, tag_col), axis=1)

    grouped = (
        work.pivot_table(
            index="yield_num",
            columns="bucket",
            values="anking_note_id",
            aggfunc="count",
            fill_value=0,
            dropna=False,
        )
        if not work.empty
        else pd.DataFrame()
    )
    for col in ("covered", "partial", "none"):
        if col not in grouped.columns:
            grouped[col] = 0

    def _get_counts(y: int | None) -> tuple[int, int, int]:
        if grouped.empty:
            return 0, 0, 0
        if y is None:
            mask = grouped.index.isna()
        else:
            mask = grouped.index == y
        if not mask.any():
            return 0, 0, 0
        sub = grouped.loc[mask]
        return (
            int(sub["covered"].sum()),
            int(sub["partial"].sum()),
            int(sub["none"].sum()),
        )

    # Always include Yield 1..5 in order, then any other yield present in run or deck
    ordered_yields: list[int | None] = [1, 2, 3, 4, 5]
    present_extra = sorted(
        {
            int(y)
            for y in set(grouped.index.dropna().tolist() if not grouped.empty else [])
            | {k for k in deck_counts if k is not None}
            if int(y) not in ordered_yields
        }
    )
    ordered_yields.extend(present_extra)
    if (
        (not grouped.empty and grouped.index.isna().any())
        or deck_counts.get(None, 0) > 0
    ):
        ordered_yields.append(None)

    rows = []
    for y in ordered_yields:
        cov, part, none_cnt = _get_counts(y)
        run_total = cov + part + none_cnt
        deck_total = int(deck_counts.get(y, 0)) if deck_counts else None
        pct_cov = round(cov / run_total * 100, 1) if run_total else 0.0
        pct_cp = round((cov + part) / run_total * 100, 1) if run_total else 0.0
        pct_deck = (
            round(cov / deck_total * 100, 1)
            if (deck_total is not None and deck_total > 0)
            else 0.0
        )
        rows.append({
            "yield": format_yield_label(y),
            "covered": cov,
            "partial": part,
            "none": none_cnt,
            "run_total": run_total,
            "deck_total": deck_total,
            "pct_covered": pct_cov,
            "pct_cov_plus_part": pct_cp,
            "pct_of_deck": pct_deck if deck_total is not None else None,
        })

    # Append grand total row
    tot_cov = sum(r["covered"] for r in rows)
    tot_part = sum(r["partial"] for r in rows)
    tot_none = sum(r["none"] for r in rows)
    tot_run = tot_cov + tot_part + tot_none
    tot_deck = sum(r["deck_total"] for r in rows) if deck_counts else None
    rows.append({
        "yield": "Total",
        "covered": tot_cov,
        "partial": tot_part,
        "none": tot_none,
        "run_total": tot_run,
        "deck_total": tot_deck,
        "pct_covered": round(tot_cov / tot_run * 100, 1) if tot_run else 0.0,
        "pct_cov_plus_part": round((tot_cov + tot_part) / tot_run * 100, 1) if tot_run else 0.0,
        "pct_of_deck": round(tot_cov / tot_deck * 100, 1) if (tot_deck and tot_deck > 0) else (0.0 if tot_deck is not None else None),
    })

    return pd.DataFrame(rows)


def summarize_coverage(df: pd.DataFrame, group_cols: list[str], total_col: str = "total_hy") -> pd.DataFrame:
    """Pivot bucket counts by group_cols and compute totals and coverage percentages."""
    if df.empty:
        return pd.DataFrame(
            columns=[*group_cols, "covered", "partial", "none", total_col, "pct_covered", "pct_cov_plus_part"]
        ).set_index(group_cols)

    summary = df.pivot_table(
        index=group_cols,
        columns="bucket",
        values="anking_note_id",
        aggfunc="count",
        fill_value=0,
    )
    for col in ("covered", "partial", "none"):
        if col not in summary.columns:
            summary[col] = 0
    summary[total_col] = summary[["covered", "partial", "none"]].sum(axis=1)
    summary["pct_covered"] = (summary["covered"] / summary[total_col] * 100).round(1)
    summary["pct_cov_plus_part"] = (
        (summary["covered"] + summary["partial"]) / summary[total_col] * 100
    ).round(1)
    return summary[["covered", "partial", "none", total_col, "pct_covered", "pct_cov_plus_part"]]


def compute_coverage_stats(df: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Compute yield, First Aid system, subject, and cross-tab coverage tables from a run DataFrame."""
    df = df.copy()
    tag_col = next((c for c in ["anking_tags", "tags", "anking_tag"] if c in df.columns), None)
    if not tag_col:
        raise ValueError(f"Could not find tags column. Available columns: {list(df.columns)}")

    # Numeric sort key puts Yield 0..N in order and "No Yield" (999) last
    df["yield_num"] = df.apply(lambda r: extract_yield_num(r, tag_col), axis=1)
    df["yield_label"] = df["yield_num"].map(format_yield_label)
    df["_yield_sort"] = df["yield_num"].fillna(999)

    yield_summary = (
        summarize_coverage(df, ["_yield_sort", "yield_label"], total_col="total")
        .sort_index(level="_yield_sort")
        .droplevel("_yield_sort")
    )
    yield_summary.index.name = "yield"

    rows = []
    for _, r in df.iterrows():
        seen_pairs = set()
        for block, subject in FIRSTAID_PATTERN.findall(str(r[tag_col])):
            subject = subject or "General"
            if (block, subject) not in seen_pairs:
                seen_pairs.add((block, subject))
                rows.append({
                    "anking_note_id": r["anking_note_id"],
                    "bucket": r["bucket"],
                    "block": block,
                    "subject": subject,
                    "category": normalize_subject_category(subject),
                    "yield_label": r["yield_label"],
                    "_yield_sort": r["_yield_sort"],
                })

    if not rows:
        empty_block = summarize_coverage(pd.DataFrame(), ["block"])
        empty_subj = summarize_coverage(pd.DataFrame(), ["block", "subject"])
        empty_cat = summarize_coverage(pd.DataFrame(), ["category"], total_col="total")
        empty_by = summarize_coverage(pd.DataFrame(), ["block", "yield"])
        empty_sy = summarize_coverage(pd.DataFrame(), ["block", "subject", "yield"])
        return {
            "yield": yield_summary,
            "block": empty_block,
            "subject": empty_subj,
            "category": empty_cat,
            "block_yield": empty_by,
            "subject_yield": empty_sy,
        }

    # Deduplicate (note, block) so multi-subject notes only count once per system
    tag_df = pd.DataFrame(rows)
    block_unique = tag_df.drop_duplicates(subset=["anking_note_id", "block"])
    cat_unique = tag_df.drop_duplicates(subset=["anking_note_id", "category"])

    block_summary = summarize_coverage(block_unique, ["block"]).sort_values("pct_covered", ascending=False)
    subj_summary = summarize_coverage(tag_df, ["block", "subject"]).sort_values(
        ["block", "covered"], ascending=[True, False]
    )
    cat_summary = summarize_coverage(cat_unique, ["category"], total_col="total").sort_values(
        "total", ascending=False
    )

    block_yield_summary = (
        summarize_coverage(block_unique, ["block", "_yield_sort", "yield_label"])
        .sort_index(level=["block", "_yield_sort"])
        .droplevel("_yield_sort")
    )
    block_yield_summary.index.names = ["block", "yield"]

    subj_yield_summary = (
        summarize_coverage(tag_df, ["block", "subject", "_yield_sort", "yield_label"])
        .sort_index(level=["block", "subject", "_yield_sort"])
        .droplevel("_yield_sort")
    )
    subj_yield_summary.index.names = ["block", "subject", "yield"]

    return {
        "yield": yield_summary,
        "block": block_summary,
        "subject": subj_summary,
        "category": cat_summary,
        "block_yield": block_yield_summary,
        "subject_yield": subj_yield_summary,
    }


def load_inhouse_lectures(apkg_path: Path, cache_dir: Path | None = None) -> pd.DataFrame:
    """Extract (inhouse_note_id, lecture_name) from an .apkg, using a mtime-validated CSV cache."""
    apkg_path = Path(apkg_path)
    if cache_dir is not None:
        cache_csv = Path(cache_dir) / "inhouse_lectures.csv"
        meta_json = Path(cache_dir) / "inhouse_lectures_meta.json"
        expected = {
            "apkg": str(apkg_path),
            "mtime": apkg_path.stat().st_mtime if apkg_path.exists() else None,
        }
        if cache_csv.exists() and meta_json.exists():
            try:
                if json.loads(meta_json.read_text(encoding="utf-8")) == expected:
                    return pd.read_csv(cache_csv)
            except (OSError, json.JSONDecodeError):
                pass

    if not apkg_path.exists():
        raise FileNotFoundError(f"In-house .apkg not found: {apkg_path}")

    # Check anki21b first; anki2 is a 1-note stub in modern exports
    with zipfile.ZipFile(apkg_path, "r") as zf:
        names = set(zf.namelist())
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = Path(tmpdir) / "collection.sqlite"
            if "collection.anki21b" in names:
                import zstandard as zstd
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
            try:
                tables = {
                    r[0]
                    for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()
                }
                if "decks" in tables:
                    deck_map = {
                        int(did): name.replace("\x1f", "::")
                        for did, name in conn.execute("SELECT id, name FROM decks").fetchall()
                    }
                else:
                    decks_json = conn.execute("SELECT decks FROM col").fetchone()[0]
                    deck_map = {
                        int(did): info["name"]
                        for did, info in json.loads(decks_json).items()
                    }
                rows = conn.execute("SELECT DISTINCT nid, did FROM cards").fetchall()
            finally:
                conn.close()

    df = pd.DataFrame(rows, columns=["inhouse_note_id", "did"])
    df["lecture_name"] = df["did"].map(deck_map).fillna("Unknown")
    df = df[["inhouse_note_id", "lecture_name"]].drop_duplicates()

    if cache_dir is not None:
        Path(cache_dir).mkdir(parents=True, exist_ok=True)
        df.to_csv(cache_csv, index=False)
        meta_json.write_text(json.dumps(expected, indent=2), encoding="utf-8")

    return df


def compute_lecture_stats(
    df: pd.DataFrame,
    lectures_df: pd.DataFrame,
    buckets: tuple[str, ...] = ("covered", "partial"),
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compute per-lecture match counts and best-matching First Aid system x subject."""
    total_by_lecture = (
        lectures_df.groupby("lecture_name")["inhouse_note_id"]
        .nunique()
        .rename("total_inhouse")
    )

    # Keep only matched buckets before joining to in-house subdecks
    sub = df[df["bucket"].isin(buckets)].copy()
    if sub.empty:
        return (
            pd.DataFrame(
                columns=[
                    "lecture_name", "total_inhouse", "matched_inhouse", "matched_anking",
                    "covered_anking", "partial_anking", "top_system", "top_subject",
                    "top_subject_pct", "top_3_subjects",
                ]
            ),
            pd.DataFrame(
                columns=["lecture_name", "block", "subject", "anking_notes", "inhouse_notes", "pct_of_lecture"]
            ),
        )

    sub["inhouse_note_id"] = sub["inhouse_note_id"].astype(int)
    merged = sub.merge(lectures_df, on="inhouse_note_id", how="left")
    merged["lecture_name"] = merged["lecture_name"].fillna("Unknown")

    tag_col = next((c for c in ["anking_tags", "tags", "anking_tag"] if c in merged.columns), None)

    summary_rows = []
    detail_rows = []

    for lecture, grp in merged.groupby("lecture_name", sort=True):
        matched_ih = int(grp["inhouse_note_id"].nunique())
        matched_ak = int(grp["anking_note_id"].nunique())
        cov_ak = int(grp.loc[grp["bucket"] == "covered", "anking_note_id"].nunique())
        part_ak = int(grp.loc[grp["bucket"] == "partial", "anking_note_id"].nunique())
        total_ih = int(total_by_lecture.get(lecture, 0))

        sys_counts: Counter = Counter()
        subj_counts: Counter = Counter()
        subj_ih_sets: dict[tuple[str, str], set[int]] = {}

        if tag_col:
            # Deduplicate by (anking_note_id, block, subject) within each lecture
            for _, row in grp.drop_duplicates(subset=["anking_note_id"]).iterrows():
                seen_sys = set()
                seen_subj = set()
                ih_id = int(row["inhouse_note_id"])
                for block, subject in FIRSTAID_PATTERN.findall(str(row[tag_col])):
                    subject = subject or "General"
                    if block not in seen_sys:
                        seen_sys.add(block)
                        sys_counts[block] += 1
                    pair = (block, subject)
                    if pair not in seen_subj:
                        seen_subj.add(pair)
                        subj_counts[pair] += 1
                        subj_ih_sets.setdefault(pair, set()).add(ih_id)

        top_sys, top_sys_cnt = sys_counts.most_common(1)[0] if sys_counts else ("—", 0)
        if subj_counts:
            (b0, s0), s0_cnt = subj_counts.most_common(1)[0]
            top_subj = f"{b0}::{s0}"
            top_subj_pct = round(s0_cnt / matched_ak * 100, 1) if matched_ak else 0.0
            top_3 = "; ".join(f"{b}::{s} ({c})" for (b, s), c in subj_counts.most_common(3))
        else:
            top_subj = "—"
            top_subj_pct = 0.0
            top_3 = ""

        summary_rows.append({
            "lecture_name": lecture,
            "total_inhouse": total_ih,
            "matched_inhouse": matched_ih,
            "matched_anking": matched_ak,
            "covered_anking": cov_ak,
            "partial_anking": part_ak,
            "top_system": f"{top_sys} ({top_sys_cnt})" if top_sys_cnt else "—",
            "top_subject": top_subj,
            "top_subject_pct": top_subj_pct,
            "top_3_subjects": top_3,
        })

        for (b, s), cnt in subj_counts.most_common():
            detail_rows.append({
                "lecture_name": lecture,
                "block": b,
                "subject": s,
                "anking_notes": cnt,
                "inhouse_notes": len(subj_ih_sets[(b, s)]),
                "pct_of_lecture": round(cnt / matched_ak * 100, 1) if matched_ak else 0.0,
            })

    summary_df = pd.DataFrame(summary_rows).sort_values("matched_anking", ascending=False).reset_index(drop=True)
    detail_df = pd.DataFrame(detail_rows).sort_values(
        ["lecture_name", "anking_notes"], ascending=[True, False]
    ).reset_index(drop=True)
    return summary_df, detail_df
