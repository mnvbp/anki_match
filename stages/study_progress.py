"""Live Anki study-progress classification, category rollups, and snapshot exports."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

from stages.analytics import (
    FIRSTAID_PATTERN,
    extract_yield_num,
    format_yield_label,
    normalize_subject_category,
)

FLAG_NAMES: dict[int, str] = {
    1: "red",
    2: "orange",
    3: "green",
    4: "blue",
    5: "pink",
    6: "turquoise",
    7: "purple",
}

ROLLUP_COLUMNS: list[str] = [
    "run_name",
    "yield_num",
    "yield_label",
    "system",
    "category",
    "total",
    "suspended",
    "unsuspended",
    "unseen",
    "young",
    "mature",
    "studied",
    "pct_unsuspended",
    "pct_studied_of_unsuspended",
    "pct_mature",
]

LIVE_PROGRESS_COLUMNS: list[str] = [
    "study_stage",
    "study_reps",
    "max_interval",
    "total_lapses",
    "study_flags",
    "flagged_false_positive",
    "suspended_card_ids",
]


def parse_system_and_category(tags: str) -> tuple[str, str]:
    """Extract (First Aid system, normalized category) from an AnKing tag string."""
    m = FIRSTAID_PATTERN.search(str(tags or ""))
    if not m:
        return ("Unknown", "General")
    block = m.group(1)
    subject = m.group(2) or "General"
    return (block, normalize_subject_category(subject))


def classify_note_stage(cards: list[dict[str, Any]]) -> dict[str, Any]:
    """Classify a note's live Anki study stage and metadata from its cardsInfo dicts.

    Shared stage rules:
      - "suspended": ALL cards for the note have queue == -1
      - "unseen"   : at least 1 card unsuspended (queue != -1), total reps == 0
      - "young"    : at least 1 card unsuspended, reps > 0, max interval < 21
      - "mature"   : at least 1 card unsuspended, max interval >= 21
    """
    if not cards:
        return {
            "study_stage": "unknown",
            "study_reps": 0,
            "max_interval": 0,
            "total_lapses": 0,
            "study_flags": "",
            "flagged_false_positive": False,
            "card_ids": [],
            "suspended_card_ids": [],
        }

    card_ids: list[int] = []
    suspended_card_ids: list[int] = []
    flag_codes: set[int] = set()
    total_reps = 0
    max_interval = 0
    total_lapses = 0
    all_suspended = True

    for card in cards:
        cid = card.get("cardId", card.get("id"))
        cid_int = int(cid) if cid is not None else None
        if cid_int is not None:
            card_ids.append(cid_int)

        queue = int(card.get("queue", 0))
        if queue == -1:
            if cid_int is not None:
                suspended_card_ids.append(cid_int)
        else:
            all_suspended = False

        reps = int(card.get("reps", 0) or 0)
        interval = int(card.get("interval", 0) or 0)
        lapses = int(card.get("lapses", 0) or 0)
        flag = int(card.get("flags", 0) or 0)

        total_reps += reps
        if interval > max_interval:
            max_interval = interval
        total_lapses += lapses
        if flag != 0:
            flag_codes.add(flag)

    sorted_flags = sorted(flag_codes)
    flag_labels = [FLAG_NAMES.get(f, str(f)) for f in sorted_flags]

    if all_suspended:
        stage = "suspended"
    elif max_interval >= 21:
        stage = "mature"
    elif total_reps == 0:
        stage = "unseen"
    else:
        stage = "young"

    return {
        "study_stage": stage,
        "study_reps": total_reps,
        "max_interval": max_interval,
        "total_lapses": total_lapses,
        "study_flags": ",".join(flag_labels),
        "flagged_false_positive": 1 in flag_codes,
        "card_ids": card_ids,
        "suspended_card_ids": suspended_card_ids,
    }


def merge_live_progress(
    df: pd.DataFrame,
    cards_by_note: dict[int, list[dict[str, Any]]],
) -> pd.DataFrame:
    """Attach live Anki study-progress columns to a coverage DataFrame by anking_note_id."""
    out = df.copy()
    drop_cols = [c for c in LIVE_PROGRESS_COLUMNS if c in out.columns]
    if drop_cols:
        out = out.drop(columns=drop_cols)

    if out.empty:
        for col in LIVE_PROGRESS_COLUMNS:
            out[col] = pd.Series(dtype="object")
        return out

    # Normalize lookup keys to int so numpy/int64/str note IDs match reliably
    normalized_lookup: dict[int, list[dict[str, Any]]] = {
        int(nid): clist for nid, clist in cards_by_note.items()
    }

    classified_rows: list[dict[str, Any]] = []
    for raw_nid in out["anking_note_id"]:
        if pd.isna(raw_nid):
            cards: list[dict[str, Any]] = []
        else:
            cards = normalized_lookup.get(int(raw_nid), [])
        info = classify_note_stage(cards)
        classified_rows.append(
            {
                "study_stage": info["study_stage"],
                "study_reps": info["study_reps"],
                "max_interval": info["max_interval"],
                "total_lapses": info["total_lapses"],
                "study_flags": info["study_flags"],
                "flagged_false_positive": info["flagged_false_positive"],
                "suspended_card_ids": info["suspended_card_ids"],
            }
        )

    progress_df = pd.DataFrame(classified_rows, index=out.index)
    for col in LIVE_PROGRESS_COLUMNS:
        out[col] = progress_df[col]
    return out


def compute_category_rollup(merged_df: pd.DataFrame, run_name: str) -> pd.DataFrame:
    """Aggregate note study stages by (yield, system, category) into the shared rollup schema."""
    if merged_df.empty:
        return pd.DataFrame(columns=ROLLUP_COLUMNS)

    tag_col = next(
        (c for c in ["anking_tags", "tags", "anking_tag"] if c in merged_df.columns),
        None,
    )
    if not tag_col:
        raise ValueError(
            f"Could not find tags column. Available columns: {list(merged_df.columns)}"
        )

    records: list[dict[str, Any]] = []
    for _, row in merged_df.iterrows():
        y_num = extract_yield_num(row, tag_col)
        y_label = format_yield_label(y_num)
        system, category = parse_system_and_category(str(row[tag_col]))
        stage = str(row.get("study_stage", "") or "").strip().lower()
        records.append(
            {
                "yield_num": y_num,
                "yield_label": y_label,
                "system": system,
                "category": category,
                "study_stage": stage,
            }
        )

    work = pd.DataFrame(records)
    rollup_rows: list[dict[str, Any]] = []

    for (y_num, y_label, system, category), grp in work.groupby(
        ["yield_num", "yield_label", "system", "category"],
        dropna=False,
        sort=False,
    ):
        total = int(len(grp))
        stage_counts = grp["study_stage"].value_counts()
        suspended = int(stage_counts.get("suspended", 0))
        unseen = int(stage_counts.get("unseen", 0))
        young = int(stage_counts.get("young", 0))
        mature = int(stage_counts.get("mature", 0))
        unsuspended = unseen + young + mature
        studied = young + mature

        pct_unsuspended = round(unsuspended / total * 100.0, 1) if total else 0.0
        pct_studied_of_unsuspended = (
            round(studied / unsuspended * 100.0, 1) if unsuspended else 0.0
        )
        pct_mature = round(mature / total * 100.0, 1) if total else 0.0

        clean_y = None if pd.isna(y_num) else int(y_num)
        rollup_rows.append(
            {
                "run_name": run_name,
                "yield_num": clean_y,
                "yield_label": y_label,
                "system": system,
                "category": category,
                "total": total,
                "suspended": suspended,
                "unsuspended": unsuspended,
                "unseen": unseen,
                "young": young,
                "mature": mature,
                "studied": studied,
                "pct_unsuspended": pct_unsuspended,
                "pct_studied_of_unsuspended": pct_studied_of_unsuspended,
                "pct_mature": pct_mature,
            }
        )

    result = pd.DataFrame(rollup_rows, columns=ROLLUP_COLUMNS)
    if not result.empty:
        result["_y_sort"] = result["yield_num"].fillna(999)
        result = (
            result.sort_values(["_y_sort", "system", "category"])
            .drop(columns=["_y_sort"])
            .reset_index(drop=True)
        )
    return result


def compute_cross_run_matrix(
    runs_dir: Path,
    anki_cards_by_note: dict[int, list[dict[str, Any]]] | None = None,
) -> pd.DataFrame:
    """Aggregate category rollups across all runs under runs_dir containing coverage_judged.csv."""
    runs_dir = Path(runs_dir)
    if not runs_dir.exists():
        return pd.DataFrame(columns=ROLLUP_COLUMNS)

    frames: list[pd.DataFrame] = []
    for run_dir in sorted(p for p in runs_dir.iterdir() if p.is_dir()):
        judged_csv = run_dir / "coverage_judged.csv"
        if not judged_csv.exists():
            continue

        if anki_cards_by_note is not None:
            df = pd.read_csv(judged_csv)
            merged = merge_live_progress(df, anki_cards_by_note)
        else:
            feedback_csv = run_dir / "coverage_judged_feedback.csv"
            if feedback_csv.exists():
                fb_df = pd.read_csv(feedback_csv)
                if "study_stage" in fb_df.columns:
                    merged = fb_df
                else:
                    merged = merge_live_progress(pd.read_csv(judged_csv), {})
            else:
                merged = merge_live_progress(pd.read_csv(judged_csv), {})

        rollup = compute_category_rollup(merged, run_dir.name)
        if not rollup.empty:
            frames.append(rollup)

    if not frames:
        return pd.DataFrame(columns=ROLLUP_COLUMNS)
    return pd.concat(frames, ignore_index=True)


def export_progress_bundle(
    run_dir: Path,
    run_name: str,
    merged_df: pd.DataFrame,
    history_path: Path | None = None,
) -> dict[str, Path]:
    """Write feedback CSV, category rollup CSV, and append timestamped snapshot to history CSV."""
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)

    feedback_csv = run_dir / "coverage_judged_feedback.csv"
    rollup_csv = run_dir / "progress_by_category.csv"
    history_csv = (
        Path(history_path)
        if history_path is not None
        else run_dir.parent.parent / "progress_history.csv"
    )
    history_csv.parent.mkdir(parents=True, exist_ok=True)

    csv_df = merged_df.copy()
    if "suspended_card_ids" in csv_df.columns:
        csv_df["suspended_card_ids"] = csv_df["suspended_card_ids"].apply(
            lambda v: ",".join(str(x) for x in v) if isinstance(v, (list, tuple)) else ("" if pd.isna(v) else str(v))
        )
    csv_df.to_csv(feedback_csv, index=False)

    rollup = compute_category_rollup(merged_df, run_name)
    rollup.to_csv(rollup_csv, index=False)

    timestamp = datetime.now(timezone.utc).isoformat()
    snapshot = rollup.copy()
    snapshot["timestamp"] = timestamp
    write_header = not history_csv.exists() or history_csv.stat().st_size == 0
    snapshot.to_csv(history_csv, mode="a", header=write_header, index=False)

    return {
        "feedback_csv": feedback_csv,
        "rollup_csv": rollup_csv,
        "history_csv": history_csv,
    }
