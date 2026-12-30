"""Pull Anki review outcomes (studied, unseen, suspended, flags) via AnkiConnect into CSV and judge_cache.jsonl."""

import argparse
import json
import os
import tempfile
import urllib.request
from pathlib import Path
import pandas as pd

ap = argparse.ArgumentParser(description="Pull study feedback from Anki back to CSV/JSONL.")
ap.add_argument("--run", required=True, help="Run name under data/runs/")
args = ap.parse_args()

ROOT = Path(__file__).resolve().parent.parent
RUN_NAME = args.run
RUN_DIR = ROOT / f"data/runs/{RUN_NAME}"
JUDGED_CSV = RUN_DIR / "coverage_judged.csv"
OUT_CSV = RUN_DIR / "coverage_judged_feedback.csv"
ANKI_URL = "http://localhost:8765"

FLAG_NAMES = {1: "red", 2: "orange", 3: "green", 4: "blue", 5: "pink", 6: "turquoise", 7: "purple"}


def anki(action, **params):
    """Send a JSON-RPC request to AnkiConnect and return its result."""
    payload = json.dumps({"action": action, "version": 6, "params": params}).encode()
    req = urllib.request.Request(ANKI_URL, data=payload, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=10) as resp:
        res = json.loads(resp.read().decode())
    if res.get("error"):
        raise RuntimeError(res["error"])
    return res["result"]


cids = anki("findCards", query=f"tag:inhouse_match::{RUN_NAME}::*")
if not cids:
    raise SystemExit(
        f"No cards found for tag:inhouse_match::{RUN_NAME}::*. "
        "Run scripts/push_inhouse_to_anking.py first."
    )
cards = anki("cardsInfo", cards=cids)

by_note = {}
for c in cards:
    by_note.setdefault(c["note"], []).append(c)

rows = []
for nid, clist in by_note.items():
    all_suspended = all(c["queue"] == -1 for c in clist)
    total_reps = sum(c["reps"] for c in clist)
    flag_codes = sorted({c["flags"] for c in clist if c["flags"] != 0})
    flag_labels = [FLAG_NAMES.get(f, str(f)) for f in flag_codes]

    if all_suspended:
        outcome = "suspended_rejected"
    elif total_reps > 0:
        outcome = "kept_studied"
    else:
        outcome = "kept_unseen"

    rows.append({
        "anking_note_id": int(nid),
        "study_outcome": outcome,
        "study_reps": total_reps,
        "study_flags": ",".join(flag_labels),
        "flagged_false_positive": 1 in flag_codes,  # True if Red-flagged (Cmd+1)
    })

fb = pd.DataFrame(rows)
df = pd.read_csv(JUDGED_CSV)

# Drop old feedback columns if re-running
drop_cols = [c for c in ["study_outcome", "study_reps", "study_flags", "flagged_false_positive"] if c in df.columns]
if drop_cols:
    df = df.drop(columns=drop_cols)

merged = df.merge(fb, on="anking_note_id", how="left")
merged.to_csv(OUT_CSV, index=False)
print(f"Merged {len(fb)} Anki notes into {OUT_CSV}")


CACHE_JSONL = RUN_DIR / "judge_cache.jsonl"
fb_lookup = fb.set_index("anking_note_id").to_dict(orient="index")

if CACHE_JSONL.exists():
    updated_lines = []
    with open(CACHE_JSONL, "r", encoding="utf-8") as f:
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
    fd, tmp_name = tempfile.mkstemp(dir=RUN_DIR, prefix="judge_cache_", suffix=".jsonl.tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            if updated_lines:
                f.write("\n".join(updated_lines) + "\n")
        os.replace(tmp_name, CACHE_JSONL)
    except Exception:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)
        raise
    print(f"Updated {CACHE_JSONL} with study feedback.")