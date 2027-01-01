"""Smart resource triage: rank third-party videos/topics unlocking remaining AnKing cards."""

from __future__ import annotations

import re
from collections import defaultdict
from typing import Iterable

import pandas as pd

DEFAULT_SOURCES: tuple[str, ...] = ("B&B", "Bootcamp", "Sketchy", "FirstAid")

_AK_TAG_PREFIX = "#AK_Step1_v12::#"
_RANK_COLUMNS = [
    "source",
    "path",
    "short_label",
    "card_count",
    "pct_of_remaining",
    "sample_note_ids",
    "note_ids",
]


def _find_tag_column(df: pd.DataFrame) -> str | None:
    """Return the first recognized tag column name in df, or None."""
    return next((c for c in ("anking_tags", "tags", "anking_tag") if c in df.columns), None)


def _clean_segment(segment: str) -> str:
    """Humanize a single tag segment such as '07_Pulmonary_Circulation' or '*Vertebral_Levels'."""
    s = segment.strip().lstrip("*")
    s = re.sub(r"^\d+_", "", s)
    s = s.replace("_", " ").strip()
    return s


def _build_short_label(segments: list[str], source: str, raw_source: str) -> str:
    """Build a concise display label from normalized tag path segments."""
    cleaned = [_clean_segment(seg) for seg in segments if _clean_segment(seg)]
    if not cleaned:
        return raw_source or source
    if len(cleaned) >= 2:
        label = f"{cleaned[-2]} › {cleaned[-1]}"
    else:
        label = cleaned[-1]
    if source == "Sketchy" and raw_source.startswith("Sketchy") and raw_source != "Sketchy":
        sub = raw_source.removeprefix("Sketchy")
        return f"[{sub}] {label}"
    return label


def _match_source(raw_source: str, sources: tuple[str, ...]) -> str | None:
    """Map a raw tag top-level name (e.g. 'SketchyPharm') to its canonical source, if requested."""
    for src in sources:
        if raw_source == src:
            return src
        if src == "Sketchy" and raw_source.startswith("Sketchy"):
            return "Sketchy"
    return None


def extract_resource_tags(
    tags: str,
    sources: tuple[str, ...] = DEFAULT_SOURCES,
) -> list[dict]:
    """Parse AnKing resource tags into deduplicated ``{source, path, short_label}`` dicts.

    Handles tags such as:
    - ``#AK_Step1_v12::#B&B::20_Pulm::01_Embryology_Anatomy_and_Physiology::06_Hemoglobin``
    - ``#AK_Step1_v12::#Bootcamp::Pulmonology::03_Blood_Physiology::05_Hemoglobin``
    - ``#AK_Step1_v12::#SketchyPharm::04_Smooth_Muscle::02_Allergy_&_Pulmonary::02_Asthma_Therapy``
    - ``#AK_Step1_v12::#FirstAid::16_Respiratory::03_Physiology::12_Hemoglobin``
    """
    if not tags or not isinstance(tags, str):
        return []

    seen: set[tuple[str, str]] = set()
    results: list[dict] = []

    for token in tags.split():
        if not token.startswith(_AK_TAG_PREFIX):
            continue
        remainder = token[len(_AK_TAG_PREFIX):]
        parts = [p for p in remainder.split("::") if p]
        if len(parts) < 2:
            continue

        raw_source = parts[0]
        canonical = _match_source(raw_source, sources)
        if canonical is None:
            continue

        topic_parts = parts[1:]
        # Collapse trailing "::Extra" markers into their parent video/topic node
        while len(topic_parts) > 1 and topic_parts[-1].lower() == "extra":
            topic_parts = topic_parts[:-1]

        if canonical == "Sketchy" and raw_source != "Sketchy":
            path = "::".join([raw_source, *topic_parts])
        else:
            path = "::".join(topic_parts)

        key = (canonical, path)
        if key in seen:
            continue
        seen.add(key)

        results.append({
            "source": canonical,
            "path": path,
            "short_label": _build_short_label(topic_parts, canonical, raw_source),
        })

    return results


def _normalize_note_id(value) -> int | str:
    """Convert numeric note IDs to int when possible."""
    try:
        return int(value)
    except (TypeError, ValueError):
        return str(value)


def rank_missing_resources(
    df: pd.DataFrame,
    source: str = "B&B",
    bucket_filter: tuple[str, ...] = ("none", "partial"),
    only_suspended: bool = False,
    top_n: int = 20,
) -> pd.DataFrame:
    """Rank third-party videos/topics by how many remaining notes they unlock.

    Returns a DataFrame with columns:
    ``source, path, short_label, card_count, pct_of_remaining, sample_note_ids, note_ids``.
    """
    if df is None or df.empty:
        return pd.DataFrame(columns=_RANK_COLUMNS)

    tag_col = _find_tag_column(df)
    if tag_col is None:
        return pd.DataFrame(columns=_RANK_COLUMNS)

    work = df
    if bucket_filter and "bucket" in work.columns:
        work = work[work["bucket"].isin(bucket_filter)]
    if only_suspended and "study_stage" in work.columns:
        work = work[work["study_stage"] == "suspended"]

    if work.empty:
        return pd.DataFrame(columns=_RANK_COLUMNS)

    has_note_id = "anking_note_id" in work.columns
    if has_note_id:
        work = work.drop_duplicates(subset=["anking_note_id"])

    total_remaining = len(work)
    path_notes: dict[str, list[int | str]] = defaultdict(list)
    path_labels: dict[str, str] = {}

    for idx, row in work.iterrows():
        note_id = _normalize_note_id(row["anking_note_id"]) if has_note_id else idx
        tags = str(row[tag_col]) if pd.notna(row[tag_col]) else ""
        for item in extract_resource_tags(tags, sources=(source,)):
            p = item["path"]
            path_notes[p].append(note_id)
            path_labels.setdefault(p, item["short_label"])

    if not path_notes:
        return pd.DataFrame(columns=_RANK_COLUMNS)

    rows = []
    for path, nids in path_notes.items():
        unique_nids = sorted(set(nids))
        count = len(unique_nids)
        rows.append({
            "source": source,
            "path": path,
            "short_label": path_labels[path],
            "card_count": count,
            "pct_of_remaining": round(count / total_remaining * 100, 1) if total_remaining else 0.0,
            "sample_note_ids": unique_nids[:5],
            "note_ids": unique_nids,
        })

    out = pd.DataFrame(rows, columns=_RANK_COLUMNS)
    out = out.sort_values(
        ["card_count", "short_label"],
        ascending=[False, True],
    ).reset_index(drop=True)
    return out.head(max(int(top_n), 0)) if top_n is not None else out


def summarize_available_sources(
    df: pd.DataFrame,
    sources: Iterable[str] = DEFAULT_SOURCES,
) -> dict[str, int]:
    """Count unique notes tagged with each supported resource source."""
    source_tuple = tuple(sources)
    counts: dict[str, int] = {src: 0 for src in source_tuple}
    if df is None or df.empty:
        return counts

    tag_col = _find_tag_column(df)
    if tag_col is None:
        return counts

    work = df.drop_duplicates(subset=["anking_note_id"]) if "anking_note_id" in df.columns else df

    for val in work[tag_col]:
        tags = str(val) if pd.notna(val) else ""
        if not tags:
            continue
        found = {item["source"] for item in extract_resource_tags(tags, sources=source_tuple)}
        for src in found:
            counts[src] += 1

    return counts
