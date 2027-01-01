"""Export stage helper: group covered and partial matched AnKing cards by in-house lecture."""

from collections import Counter
from pathlib import Path

import pandas as pd

from stages.analytics import (
    FIRSTAID_PATTERN,
    load_inhouse_lectures,
    normalize_subject_category,
)

BUCKET_PRIORITY = {"covered": 0, "partial": 1, "none": 2}
DEFAULT_BUCKETS = ("covered", "partial")
OPTIONAL_COLUMNS = ("score", "yield", "anking", "inhouse", "judge_verdict", "judge_reason", "anking_tags")


def extract_matching_tags(tag_str: str, prefix: str, depth: int = 3) -> list[str]:
    """Return unique tags starting with prefix, truncated to depth hierarchy levels."""
    if not isinstance(tag_str, str) or not tag_str:
        return []
    found = set()
    for tag in tag_str.split():
        if tag.startswith(prefix):
            found.add("::".join(tag.split("::")[:depth]))
    return sorted(found)


def format_batches(nids: list[int], batch_size: int) -> list[str]:
    """Chunk a list of AnKing note IDs into Anki Browse nid: search queries."""
    if batch_size <= 0:
        raise ValueError(f"batch_size must be positive, got {batch_size}")
    return [
        " OR ".join(f"nid:{nid}" for nid in nids[i : i + batch_size])
        for i in range(0, len(nids), batch_size)
    ]


def build_lecture_cards(
    df: pd.DataFrame,
    lectures_df: pd.DataFrame,
    buckets: tuple[str, ...] = DEFAULT_BUCKETS,
    policy: str = "allow_overlap",
    min_score: float = 0.0,
    lecture_filter: str | None = None,
) -> pd.DataFrame:
    """Join matched cards with lecture names, filter to buckets, and deduplicate.

    When an AnKing note matches multiple in-house cards inside the same lecture
    (or globally under policy="best_match"), covered takes precedence over partial
    and higher rerank_score breaks ties.
    """
    work = df.rename(
        columns={
            "anking_nid": "anking_note_id",
            "inhouse_nid": "inhouse_note_id",
            "anking_id": "anking_note_id",
            "inhouse_id": "inhouse_note_id",
        }
    ).copy()

    required = {"anking_note_id", "inhouse_note_id", "rerank_score", "bucket"}
    missing = required - set(work.columns)
    if missing:
        raise ValueError(f"Input data is missing required columns: {sorted(missing)}")

    work = work[work["bucket"].isin(buckets) & (work["rerank_score"] >= min_score)].copy()
    if work.empty:
        cols = ["lecture_name", "bucket", "anking_note_id", "inhouse_note_id", "rerank_score"]
        cols += [c for c in OPTIONAL_COLUMNS if c in work.columns]
        return pd.DataFrame(columns=cols)

    work["anking_note_id"] = work["anking_note_id"].astype(int)
    work["inhouse_note_id"] = work["inhouse_note_id"].astype(int)

    lectures = lectures_df.rename(columns={"inhouse_nid": "inhouse_note_id"}).copy()
    lectures["inhouse_note_id"] = lectures["inhouse_note_id"].astype(int)

    merged = work.merge(lectures[["inhouse_note_id", "lecture_name"]], on="inhouse_note_id", how="left")
    merged["lecture_name"] = merged["lecture_name"].fillna("Unknown")

    if lecture_filter:
        merged = merged[merged["lecture_name"].str.contains(lecture_filter, case=False, na=False)]

    merged["_bucket_rank"] = merged["bucket"].map(BUCKET_PRIORITY).fillna(99)
    merged = merged.sort_values(
        by=["_bucket_rank", "rerank_score"],
        ascending=[True, False],
    )

    if policy == "best_match":
        merged = merged.drop_duplicates(subset=["anking_note_id"], keep="first")
    elif policy == "allow_overlap":
        merged = merged.drop_duplicates(subset=["lecture_name", "anking_note_id"], keep="first")
    else:
        raise ValueError(f"Unknown policy: {policy!r} (expected 'allow_overlap' or 'best_match')")

    merged = merged.sort_values(
        by=["lecture_name", "_bucket_rank", "rerank_score"],
        ascending=[True, True, False],
    ).reset_index(drop=True)

    keep_cols = ["lecture_name", "bucket", "anking_note_id", "inhouse_note_id", "rerank_score"]
    keep_cols += [c for c in OPTIONAL_COLUMNS if c in merged.columns]
    return merged[keep_cols]


def export_lecture_outputs(
    lecture_cards: pd.DataFrame,
    out_dir: Path,
    tag_prefix: str = "#AK_Step1",
    tag_depth: int = 3,
    batch_size: int = 400,
) -> dict[str, Path]:
    """Write per-lecture covered/partial CSVs and Anki Browse nid: query file."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    cards_csv = out_dir / "lecture_cards.csv"
    summary_csv = out_dir / "lecture_summary.csv"
    tags_csv = out_dir / "lecture_anking_tags.csv"
    queries_txt = out_dir / "unsuspend_by_lecture.txt"

    lecture_cards.to_csv(cards_csv, index=False)

    summary_rows = []
    tag_rows = []
    txt_lines = []
    has_tags = "anking_tags" in lecture_cards.columns

    for lecture, group in lecture_cards.groupby("lecture_name", sort=True):
        cov_nids = group.loc[group["bucket"] == "covered", "anking_note_id"].astype(int).tolist()
        part_nids = group.loc[group["bucket"] == "partial", "anking_note_id"].astype(int).tolist()
        total_nids = len(group)

        tag_counts: dict[str, Counter] = {"covered": Counter(), "partial": Counter(), "total": Counter()}
        if has_tags:
            for bucket, tag_str in zip(group["bucket"], group["anking_tags"].fillna("")):
                for tag in extract_matching_tags(tag_str, tag_prefix, tag_depth):
                    tag_counts["total"][tag] += 1
                    if bucket in ("covered", "partial"):
                        tag_counts[bucket][tag] += 1

        for tag, total_cnt in tag_counts["total"].most_common():
            tag_rows.append(
                {
                    "lecture_name": lecture,
                    "anking_tag": tag,
                    "covered": tag_counts["covered"][tag],
                    "partial": tag_counts["partial"][tag],
                    "total": total_cnt,
                }
            )

        top_tags = "; ".join(
            f"{t.removeprefix(tag_prefix)} ({c})"
            for t, c in tag_counts["total"].most_common(3)
        )

        summary_rows.append(
            {
                "lecture_name": lecture,
                "covered_notes": len(cov_nids),
                "partial_notes": len(part_nids),
                "total_notes": total_nids,
                "mean_score": round(float(group["rerank_score"].mean()), 4),
                "min_score": round(float(group["rerank_score"].min()), 4),
                "top_anking_tags": top_tags,
            }
        )

        txt_lines.append(
            f"=== {lecture} ({len(cov_nids)} covered, {len(part_nids)} partial, {total_nids} total) ==="
        )
        if top_tags:
            txt_lines.append(f"Top tags: {top_tags}")

        for label, nids in (("Covered", cov_nids), ("Partial", part_nids)):
            if not nids:
                continue
            txt_lines.append(f"-- {label} ({len(nids)} notes) --")
            batches = format_batches(nids, batch_size)
            for idx, query in enumerate(batches, 1):
                prefix = f"[Batch {idx}/{len(batches)}] " if len(batches) > 1 else ""
                txt_lines.append(f"{prefix}{query}")
        txt_lines.append("")

    if summary_rows:
        summary_df = pd.DataFrame(summary_rows).sort_values(
            ["total_notes", "covered_notes"], ascending=[False, False]
        )
    else:
        summary_df = pd.DataFrame(
            columns=[
                "lecture_name",
                "covered_notes",
                "partial_notes",
                "total_notes",
                "mean_score",
                "min_score",
                "top_anking_tags",
            ]
        )
    summary_df.to_csv(summary_csv, index=False)

    if tag_rows:
        tags_df = pd.DataFrame(tag_rows)
    else:
        tags_df = pd.DataFrame(columns=["lecture_name", "anking_tag", "covered", "partial", "total"])
    tags_df.to_csv(tags_csv, index=False)

    queries_txt.write_text("\n".join(txt_lines), encoding="utf-8")

    return {
        "cards": cards_csv,
        "summary": summary_csv,
        "tags": tags_csv,
        "queries": queries_txt,
    }


def run(
    cfg: dict,
    run_dir: Path,
    src_path: Path | None = None,
    out_dir: Path | None = None,
) -> dict[str, Path]:
    """Load run results and in-house lecture mappings, then export covered and partial cards by lecture."""
    ec = cfg["export"]
    mc = cfg["match"]
    jc = cfg["judge"]

    run_dir = Path(run_dir)
    if src_path is not None:
        src = Path(src_path)
    elif jc["enabled"]:
        src = run_dir / "coverage_judged.csv"
    else:
        src = run_dir / "coverage_reranked.csv"

    if not src.exists():
        raise FileNotFoundError(f"Missing {src}")

    apkg_path = Path(cfg["inhouse_apkg"])
    cache_dir = Path(cfg["cache_dir"]) if cfg.get("cache_dir") else None
    target_dir = Path(out_dir) if out_dir is not None else run_dir / "by_lecture"

    buckets = tuple(ec.get("lecture_buckets", DEFAULT_BUCKETS))
    policy = ec.get("lecture_policy", "allow_overlap")
    min_score = float(ec.get("lecture_min_score", 0.0))
    lecture_filter = ec.get("lecture_filter")
    batch_size = int(ec["batch_size"])

    print(f"Exporting by lecture from {src.name} (buckets={list(buckets)}, policy={policy})")
    df = pd.read_csv(src)
    lectures_df = load_inhouse_lectures(apkg_path, cache_dir=cache_dir)
    lecture_cards = build_lecture_cards(
        df,
        lectures_df,
        buckets=buckets,
        policy=policy,
        min_score=min_score,
        lecture_filter=lecture_filter,
    )

    paths = export_lecture_outputs(
        lecture_cards,
        target_dir,
        tag_prefix=mc["tag_prefix"],
        tag_depth=int(mc["tag_depth"]),
        batch_size=batch_size,
    )

    n_lectures = lecture_cards["lecture_name"].nunique() if not lecture_cards.empty else 0
    n_cov = int((lecture_cards["bucket"] == "covered").sum()) if not lecture_cards.empty else 0
    n_part = int((lecture_cards["bucket"] == "partial").sum()) if not lecture_cards.empty else 0
    print(
        f"Wrote {target_dir.name}/ ({n_lectures} lectures: {n_cov} covered, "
        f"{n_part} partial, {len(lecture_cards)} total cards)"
    )
    return paths


def _note_matches_subject(tag_str: str, subject_q: str) -> bool:
    """Return True if any #FirstAid system/subject tag matches subject_q."""
    if not isinstance(tag_str, str) or not tag_str:
        return False
    q = subject_q.strip().lower()
    if not q:
        return True
    for block, subj in FIRSTAID_PATTERN.findall(tag_str):
        norm_subj = normalize_subject_category(subj).lower()
        if q in norm_subj or q in (subj or "").lower() or q in block.lower():
            return True
    return False


def sort_remaining_by_lecture(
    coverage_df: pd.DataFrame,
    reranked_long_df: pd.DataFrame,
    lectures_df: pd.DataFrame,
    subject_filter: str | None = None,
    out_dir: Path | None = None,
    batch_size: int = 400,
) -> tuple[pd.DataFrame, dict[str, Path]]:
    """Assign each 'none' card to the best-fitting lecture using reranked_long.csv.

    Simple rule: for each 'none' note, pick the candidate lecture with the highest
    emb_sim (breaking ties by rerank_score). When subject_filter is given, only
    consider 'none' notes tagged with that subject and lectures that already have
    at least one covered/partial card in that subject.
    """
    cov = coverage_df.rename(
        columns={"anking_nid": "anking_note_id", "inhouse_nid": "inhouse_note_id"}
    ).copy()
    rl = reranked_long_df.rename(
        columns={"anking_nid": "anking_note_id", "inhouse_nid": "inhouse_note_id"}
    ).copy()
    lectures = lectures_df.rename(columns={"inhouse_nid": "inhouse_note_id"}).copy()
    lectures["inhouse_note_id"] = lectures["inhouse_note_id"].astype(int)

    subject_q = (subject_filter or "").strip()
    tag_col = "anking_tags" if "anking_tags" in cov.columns else None

    none_df = cov[cov["bucket"] == "none"].copy()
    if subject_q and tag_col:
        none_df = none_df[none_df[tag_col].apply(lambda t: _note_matches_subject(t, subject_q))]

    if none_df.empty:
        empty_cols = [
            "lecture_name",
            "anking_note_id",
            "inhouse_note_id",
            "emb_sim",
            "rerank_score",
            "anking",
            "inhouse",
        ]
        result = pd.DataFrame(columns=empty_cols)
    else:
        none_ids = set(none_df["anking_note_id"].astype(int).tolist())
        cands = rl[rl["anking_note_id"].astype(int).isin(none_ids)].copy()
        cands["anking_note_id"] = cands["anking_note_id"].astype(int)
        cands["inhouse_note_id"] = cands["inhouse_note_id"].astype(int)
        cands = cands.merge(
            lectures[["inhouse_note_id", "lecture_name"]],
            on="inhouse_note_id",
            how="left",
        )
        cands["lecture_name"] = cands["lecture_name"].fillna("Unknown")

        # Restrict candidate lectures to those that already have covered/partial cards in this subject
        if subject_q and tag_col:
            anchors = cov[cov["bucket"].isin(("covered", "partial"))].copy()
            anchors = anchors[
                anchors[tag_col].apply(lambda t: _note_matches_subject(t, subject_q))
            ]
            if not anchors.empty:
                anchors["inhouse_note_id"] = anchors["inhouse_note_id"].astype(int)
                anchors = anchors.merge(
                    lectures[["inhouse_note_id", "lecture_name"]],
                    on="inhouse_note_id",
                    how="left",
                )
                valid_lectures = set(anchors["lecture_name"].dropna().unique())
                if valid_lectures:
                    cands = cands[cands["lecture_name"].isin(valid_lectures)]

        if cands.empty:
            result = pd.DataFrame(
                columns=[
                    "lecture_name",
                    "anking_note_id",
                    "inhouse_note_id",
                    "emb_sim",
                    "rerank_score",
                    "anking",
                    "inhouse",
                ]
            )
        else:
            result = (
                cands.sort_values(
                    by=["emb_sim", "rerank_score"],
                    ascending=[False, False],
                )
                .drop_duplicates(subset=["anking_note_id"], keep="first")
                .sort_values(
                    by=["lecture_name", "emb_sim", "rerank_score"],
                    ascending=[True, False, False],
                )
                .reset_index(drop=True)
            )
            keep_cols = [
                c
                for c in (
                    "lecture_name",
                    "anking_note_id",
                    "inhouse_note_id",
                    "emb_sim",
                    "rerank_score",
                    "yield",
                    "anking",
                    "inhouse",
                    "anking_tags",
                )
                if c in result.columns
            ]
            result = result[keep_cols]

    paths: dict[str, Path] = {}
    if out_dir is not None:
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        csv_path = out_dir / "remaining_by_lecture.csv"
        txt_path = out_dir / "unsuspend_remaining_by_lecture.txt"
        result.to_csv(csv_path, index=False)

        txt_lines = []
        if not result.empty:
            for lecture, group in result.groupby("lecture_name", sort=True):
                nids = group["anking_note_id"].astype(int).tolist()
                txt_lines.append(f"=== {lecture} ({len(nids)} remaining) ===")
                batches = format_batches(nids, batch_size)
                for idx, query in enumerate(batches, 1):
                    prefix = f"[Batch {idx}/{len(batches)}] " if len(batches) > 1 else ""
                    txt_lines.append(f"{prefix}{query}")
                txt_lines.append("")
        txt_path.write_text("\n".join(txt_lines), encoding="utf-8")
        paths = {"csv": csv_path, "queries": txt_path}

    return result, paths
