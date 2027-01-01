"""Pull Anki review outcomes and progress funnels via AnkiConnect into CSV and judge_cache.jsonl."""

from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
import urllib.request
from pathlib import Path
from typing import Any

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from stages.study_progress import (  # noqa: E402
    compute_category_rollup,
    export_progress_bundle,
    merge_live_progress,
)

ANKI_URL = "http://localhost:8765"
DEFAULT_HISTORY_PATH = ROOT / "data" / "progress_history.csv"
RUNS_DIR = ROOT / "data" / "runs"


def anki(action: str, timeout: float = 15.0, **params: Any) -> Any:
    """Send a JSON-RPC request to AnkiConnect and return its result."""
    payload = json.dumps({"action": action, "version": 6, "params": params}).encode()
    req = urllib.request.Request(
        ANKI_URL,
        data=payload,
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        res = json.loads(resp.read().decode())
    if res.get("error"):
        raise RuntimeError(res["error"])
    return res["result"]


def fetch_cards_by_note_ids(
    note_ids: list[int],
    chunk_size: int = 200,
) -> dict[int, list[dict[str, Any]]]:
    """Query AnkiConnect in batched nid:... chunks and group cardsInfo by note ID."""
    unique_nids = sorted({int(nid) for nid in note_ids})
    by_note: dict[int, list[dict[str, Any]]] = {}

    for i in range(0, len(unique_nids), chunk_size):
        chunk = unique_nids[i : i + chunk_size]
        query = " OR ".join(f"nid:{nid}" for nid in chunk)
        cids = anki("findCards", query=query)
        if not cids:
            continue
        cards = anki("cardsInfo", cards=cids)
        for card in cards:
            by_note.setdefault(int(card["note"]), []).append(card)

    return by_note


def fetch_cards_by_run_tag(run_name: str) -> dict[int, list[dict[str, Any]]]:
    """Fallback query for cards tagged tag:inhouse_match::<run_name>::*."""
    cids = anki("findCards", query=f"tag:inhouse_match::{run_name}::*")
    if not cids:
        return {}
    cards = anki("cardsInfo", cards=cids)
    by_note: dict[int, list[dict[str, Any]]] = {}
    for card in cards:
        by_note.setdefault(int(card["note"]), []).append(card)
    return by_note


def _update_judge_cache(run_dir: Path, merged_df: pd.DataFrame) -> None:
    """Update judge_cache.jsonl with study feedback fields when the file exists."""
    cache_jsonl = run_dir / "judge_cache.jsonl"
    if not cache_jsonl.exists():
        return

    fb_cols = [
        "study_stage",
        "study_reps",
        "max_interval",
        "total_lapses",
        "study_flags",
        "flagged_false_positive",
    ]
    available = [c for c in fb_cols if c in merged_df.columns]
    if not available or "anking_note_id" not in merged_df.columns:
        return

    fb_lookup = (
        merged_df.dropna(subset=["anking_note_id"])
        .drop_duplicates(subset=["anking_note_id"])
        .assign(_nid=lambda d: d["anking_note_id"].astype(int))
        .set_index("_nid")[available]
        .to_dict(orient="index")
    )

    updated_lines: list[str] = []
    with open(cache_jsonl, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            nid = rec.get("anking_note_id")
            if nid is not None and int(nid) in fb_lookup:
                rec.update(fb_lookup[int(nid)])
            updated_lines.append(json.dumps(rec))

    fd, tmp_name = tempfile.mkstemp(dir=run_dir, prefix="judge_cache_", suffix=".jsonl.tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            if updated_lines:
                f.write("\n".join(updated_lines) + "\n")
        os.replace(tmp_name, cache_jsonl)
    except Exception:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)
        raise
    print(f"Updated {cache_jsonl} with study feedback.")


def _print_category_summary(run_name: str, rollup: pd.DataFrame) -> None:
    """Print a concise category funnel summary table."""
    if rollup.empty:
        print(f"[{run_name}] No category rollup rows.")
        return

    grouped = (
        rollup.groupby("category", as_index=False)[
            ["total", "suspended", "unsuspended", "unseen", "young", "mature", "studied"]
        ]
        .sum()
        .sort_values("total", ascending=False)
    )
    print(f"\n=== {run_name} Category Funnel ===")
    print(
        f"{'Category':<24} {'Total':>6} {'Susp':>6} {'Unsusp':>6} "
        f"{'Unseen':>6} {'Young':>6} {'Mature':>6} {'Studied':>7}"
    )
    print("-" * 76)
    for _, row in grouped.iterrows():
        print(
            f"{str(row['category'])[:24]:<24} "
            f"{int(row['total']):>6} {int(row['suspended']):>6} {int(row['unsuspended']):>6} "
            f"{int(row['unseen']):>6} {int(row['young']):>6} {int(row['mature']):>6} "
            f"{int(row['studied']):>7}"
        )


def export_run(
    run_name: str,
    by_note_id: bool = True,
    history_path: Path = DEFAULT_HISTORY_PATH,
    cards_cache: dict[int, list[dict[str, Any]]] | None = None,
) -> pd.DataFrame:
    """Export live Anki study feedback and category rollup for a single run."""
    run_dir = RUNS_DIR / run_name
    judged_csv = run_dir / "coverage_judged.csv"
    if not judged_csv.exists():
        raise FileNotFoundError(f"Missing {judged_csv}")

    df = pd.read_csv(judged_csv)
    if by_note_id:
        nids = [int(x) for x in df["anking_note_id"].dropna().unique().tolist()]
        if cards_cache is not None:
            missing = [nid for nid in nids if nid not in cards_cache]
            if missing:
                fetched = fetch_cards_by_note_ids(missing)
                cards_cache.update(fetched)
            cards_by_note = {nid: cards_cache[nid] for nid in nids if nid in cards_cache}
        else:
            cards_by_note = fetch_cards_by_note_ids(nids)
    else:
        cards_by_note = fetch_cards_by_run_tag(run_name)
        if not cards_by_note:
            print(
                f"No cards found for tag:inhouse_match::{run_name}::*. "
                "Run scripts/push_inhouse_to_anking.py first."
            )

    merged = merge_live_progress(df, cards_by_note)
    paths = export_progress_bundle(run_dir, run_name, merged, history_path=history_path)
    _update_judge_cache(run_dir, merged)

    print(f"Merged {len(cards_by_note)} Anki notes into {paths['feedback_csv']}")
    print(f"Wrote category rollup to {paths['rollup_csv']}")
    print(f"Appended snapshot to {paths['history_csv']}")

    rollup = compute_category_rollup(merged, run_name)
    _print_category_summary(run_name, rollup)
    return rollup


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Pull study progress and feedback from Anki back to CSV/JSONL."
    )
    target = ap.add_mutually_exclusive_group(required=True)
    target.add_argument("--run", help="Run name under data/runs/")
    target.add_argument(
        "--all-runs",
        action="store_true",
        help="Export progress for all runs under data/runs/ containing coverage_judged.csv",
    )
    ap.add_argument(
        "--by-note-id",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Query AnkiConnect by batched nid:... chunks (default: True). "
        "Use --no-by-note-id to query tag:inhouse_match::<run>::* only.",
    )
    ap.add_argument(
        "--history-path",
        type=Path,
        default=DEFAULT_HISTORY_PATH,
        help="Path to append-only progress history CSV (default: data/progress_history.csv)",
    )
    args = ap.parse_args()

    try:
        if args.all_runs:
            run_names = sorted(
                p.name
                for p in RUNS_DIR.iterdir()
                if p.is_dir() and (p / "coverage_judged.csv").exists()
            )
            if not run_names:
                print(f"No runs with coverage_judged.csv found under {RUNS_DIR}")
                return
            shared_cache: dict[int, list[dict[str, Any]]] = {}
            for rname in run_names:
                export_run(
                    rname,
                    by_note_id=args.by_note_id,
                    history_path=args.history_path,
                    cards_cache=shared_cache if args.by_note_id else None,
                )
        else:
            export_run(
                args.run,
                by_note_id=args.by_note_id,
                history_path=args.history_path,
            )
    except Exception as exc:
        print(f"[ERROR] AnkiConnect export failed: {exc}", file=sys.stderr)
        raise SystemExit(1) from exc


if __name__ == "__main__":
    main()
