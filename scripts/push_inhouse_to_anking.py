"""Inject matched in-house card HTML and judge reasoning into AnKing Lecture Notes via AnkiConnect."""

import argparse
import html
import json
import re
import urllib.request
from pathlib import Path
import pandas as pd

ap = argparse.ArgumentParser(description="Push matched in-house cards to AnKing Lecture Notes.")
ap.add_argument("--run", required=True, help="Run name under data/runs/")
args = ap.parse_args()

ROOT = Path(__file__).resolve().parent.parent
RUN_NAME = args.run
CSV_PATH = ROOT / f"data/runs/{RUN_NAME}/coverage_judged.csv"
ANKI_URL = "http://localhost:8765"

START_MARKER = "<!-- inhouse-match-start -->"
END_MARKER = "<!-- inhouse-match-end -->"


def anki(action, **params):
    """Send a JSON-RPC request to AnkiConnect and return its result."""
    payload = json.dumps({"action": action, "version": 6, "params": params}).encode()
    req = urllib.request.Request(ANKI_URL, data=payload, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=10) as resp:
        res = json.loads(resp.read().decode())
    if res.get("error"):
        raise RuntimeError(res["error"])
    return res["result"]


def strip_cloze(html: str) -> str:
    """Convert Anki cloze deletions into bold HTML text."""
    return re.sub(r"\{\{c\d+::(.*?)(?:::(.*?))?\}\}", r"<b>\1</b>", html)


df = pd.read_csv(CSV_PATH)
# Adjust column name if yours is "final_bucket" instead of "bucket"
bucket_col = "final_bucket" if "final_bucket" in df.columns else "bucket"
reason_col = "judge_reason" if "judge_reason" in df.columns else "reason"

df = df[df[bucket_col].isin(["covered", "partial"])].copy()

ak_ids = df["anking_note_id"].astype(int).tolist()
ih_ids = df["inhouse_note_id"].astype(int).tolist()

ak_notes = {n["noteId"]: n for n in anki("notesInfo", notes=ak_ids)}
ih_notes = {n["noteId"]: n for n in anki("notesInfo", notes=ih_ids)}

tagged_by_bucket = {"covered": [], "partial": []}
update_actions = []

for row in df.itertuples():
    ak = ak_notes.get(int(row.anking_note_id))
    ih = ih_notes.get(int(row.inhouse_note_id))
    if not ak or not ih:
        continue

    bucket = getattr(row, bucket_col)
    reason = getattr(row, reason_col, "")
    reason = "" if pd.isna(reason) else html.escape(str(reason).strip())

    ih_html = "<br><br>".join(
        strip_cloze(f["value"]) for f in ih["fields"].values() if f["value"].strip()
    )

    block = (
        f"{START_MARKER}<hr>"
        f"<div style='font-size: 0.9em; text-align: left;'>"
        f"<b>In-House Match:</b> {bucket.upper()} (score: {row.rerank_score:.2f})<br>"
        f"{f'<i>Judge: {reason}</i><br><br>' if reason else '<br>'}"
        f"{ih_html}"
        f"</div>{END_MARKER}"
    )

    existing = ak["fields"].get("Lecture Notes", {}).get("value", "")
    # Replace old block if re-running, otherwise append
    if START_MARKER in existing and END_MARKER in existing:
        new_val = re.sub(
            rf"{re.escape(START_MARKER)}.*?{re.escape(END_MARKER)}",
            lambda _: block,
            existing,
            flags=re.DOTALL,
        )
    else:
        new_val = f"{existing}<br>{block}" if existing.strip() else block

    update_actions.append({
        "action": "updateNoteFields",
        "params": {"note": {"id": ak["noteId"], "fields": {"Lecture Notes": new_val}}},
    })
    tagged_by_bucket[bucket].append(ak["noteId"])

BATCH_SIZE = 100
for i in range(0, len(update_actions), BATCH_SIZE):
    anki("multi", actions=update_actions[i : i + BATCH_SIZE])

for bucket, nids in tagged_by_bucket.items():
    if nids:
        anki("addTags", notes=nids, tags=f"inhouse_match::{RUN_NAME}::{bucket}")

print(f"Updated and tagged {len(update_actions)} AnKing notes.")