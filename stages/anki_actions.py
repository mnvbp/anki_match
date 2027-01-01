"""Async AnkiConnect bulk actions, browse query builder, and study checklist helpers."""

from __future__ import annotations

import json
import os
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from dashboard.state import anki_request_async

VALID_CHECKLIST_STATUSES = frozenset({"done", "skipped", "todo"})
DEFAULT_CHECKLIST_PATH = Path("data") / "study_checklist.json"


def _unique_int_ids(ids: list[int]) -> list[int]:
    """Return sorted unique integer IDs from an input list."""
    result: set[int] = set()
    for item in ids:
        if item is None:
            continue
        result.add(int(item))
    return sorted(result)


def classify_note_stage(cards: list[dict[str, Any]]) -> str:
    """Classify a note's study stage from its AnkiConnect cardsInfo list.

    Shared Contract #1:
    - "suspended" : ALL cards for the note have queue == -1
    - "unseen"    : at least 1 card unsuspended (queue != -1), total reps == 0
    - "young"     : at least 1 card unsuspended, reps > 0, max interval < 21
    - "mature"    : at least 1 card unsuspended, max interval >= 21
    """
    if not cards:
        return "suspended"
    unsuspended = [c for c in cards if c.get("queue", -1) != -1]
    if not unsuspended:
        return "suspended"
    total_reps = sum(int(c.get("reps", 0) or 0) for c in unsuspended)
    max_interval = max(int(c.get("interval", 0) or 0) for c in unsuspended)
    if max_interval >= 21:
        return "mature"
    if total_reps > 0:
        return "young"
    return "unseen"


async def fetch_cards_by_note_ids(
    note_ids: list[int],
    batch_size: int = 200,
) -> dict[int, list[dict[str, Any]]]:
    """Fetch AnkiConnect cardsInfo grouped by note ID using batched nid:... queries.

    Gracefully skips failing batches or returns an empty dict if AnkiConnect is down.
    """
    unique_nids = _unique_int_ids(note_ids)
    if not unique_nids:
        return {}

    step = max(1, int(batch_size))
    by_note: dict[int, list[dict[str, Any]]] = {}

    for i in range(0, len(unique_nids), step):
        chunk = unique_nids[i : i + step]
        query = " OR ".join(f"nid:{nid}" for nid in chunk)
        try:
            cids = await anki_request_async("findCards", query=query)
            if not cids:
                continue
            cards = await anki_request_async("cardsInfo", cards=cids)
        except Exception:
            # Gracefully degrade when AnkiConnect is unavailable or a batch fails.
            return by_note
        for card in cards or []:
            nid = card.get("note")
            if nid is not None:
                by_note.setdefault(int(nid), []).append(card)

    return by_note


async def preview_unsuspend_cards(
    card_ids: list[int],
    batch_size: int = 200,
) -> dict[str, Any]:
    """Inspect cards and summarize how many are suspended vs already unsuspended.

    Returns:
        {total_requested, already_unsuspended, to_unsuspend, to_unsuspend_ids, note_ids}
    """
    unique_cids = _unique_int_ids(card_ids)
    if not unique_cids:
        return {
            "total_requested": 0,
            "already_unsuspended": 0,
            "to_unsuspend": 0,
            "to_unsuspend_ids": [],
            "note_ids": [],
        }

    step = max(1, int(batch_size))
    cards: list[dict[str, Any]] = []
    for i in range(0, len(unique_cids), step):
        chunk = unique_cids[i : i + step]
        try:
            batch_info = await anki_request_async("cardsInfo", cards=chunk)
            cards.extend(batch_info or [])
        except Exception as exc:
            return {
                "total_requested": len(unique_cids),
                "already_unsuspended": 0,
                "to_unsuspend": 0,
                "to_unsuspend_ids": [],
                "note_ids": [],
                "error": str(exc),
            }

    already_unsuspended = 0
    to_unsuspend_ids: list[int] = []
    note_ids: set[int] = set()

    for card in cards:
        cid = card.get("cardId")
        if card.get("queue", -1) == -1:
            if cid is not None:
                to_unsuspend_ids.append(int(cid))
            nid = card.get("note")
            if nid is not None:
                note_ids.add(int(nid))
        else:
            already_unsuspended += 1

    to_unsuspend_ids.sort()
    return {
        "total_requested": len(unique_cids),
        "already_unsuspended": already_unsuspended,
        "to_unsuspend": len(to_unsuspend_ids),
        "to_unsuspend_ids": to_unsuspend_ids,
        "note_ids": sorted(note_ids),
    }


async def unsuspend_cards(
    card_ids: list[int],
    max_batch: int | None = None,
    tag: str | None = None,
) -> dict[str, Any]:
    """Unsuspend cards (respecting optional max_batch cap) and optionally tag their notes.

    Returns:
        {unsuspended_count, card_ids, note_ids, tag_applied}
    """
    unique_cids = _unique_int_ids(card_ids)
    if max_batch is not None:
        unique_cids = unique_cids[: max(0, int(max_batch))]

    if not unique_cids:
        return {
            "unsuspended_count": 0,
            "card_ids": [],
            "note_ids": [],
            "tag_applied": None,
        }

    try:
        cards_info = await anki_request_async("cardsInfo", cards=unique_cids)
        note_ids = sorted(
            {int(c["note"]) for c in (cards_info or []) if c.get("note") is not None}
        )
        await anki_request_async("unsuspend", cards=unique_cids)
    except Exception as exc:
        return {
            "unsuspended_count": 0,
            "card_ids": [],
            "note_ids": [],
            "tag_applied": None,
            "error": str(exc),
        }

    clean_tag = (tag or "").strip() or None
    tag_applied: str | None = None
    if clean_tag and note_ids:
        try:
            await anki_request_async("addTags", notes=note_ids, tags=clean_tag)
            tag_applied = clean_tag
        except Exception as exc:
            return {
                "unsuspended_count": len(unique_cids),
                "card_ids": unique_cids,
                "note_ids": note_ids,
                "tag_applied": None,
                "error": f"Unsuspended cards, but failed to apply tag '{clean_tag}': {exc}",
            }

    return {
        "unsuspended_count": len(unique_cids),
        "card_ids": unique_cids,
        "note_ids": note_ids,
        "tag_applied": tag_applied,
    }


def build_anki_browse_query(note_ids: list[int], max_chars: int = 3500) -> list[str]:
    """Return chunked 'nid:1 OR nid:2 ...' search strings for pasting into Anki Browse."""
    unique_nids = _unique_int_ids(note_ids)
    if not unique_nids:
        return []

    limit = max(1, int(max_chars))
    sep = " OR "
    chunks: list[str] = []
    current_parts: list[str] = []
    current_len = 0

    for nid in unique_nids:
        token = f"nid:{nid}"
        if not current_parts:
            current_parts.append(token)
            current_len = len(token)
            continue

        projected = current_len + len(sep) + len(token)
        if projected <= limit:
            current_parts.append(token)
            current_len = projected
        else:
            chunks.append(sep.join(current_parts))
            current_parts = [token]
            current_len = len(token)

    if current_parts:
        chunks.append(sep.join(current_parts))

    return chunks


def load_checklist_state(path: Path) -> dict[str, dict[str, str]]:
    """Load manual study checklist state JSON matching Shared Contract #4."""
    target = Path(path)
    if not target.exists():
        return {}
    try:
        raw = target.read_text(encoding="utf-8").strip()
        if not raw:
            return {}
        data = json.loads(raw)
    except (OSError, json.JSONDecodeError):
        return {}
    if not isinstance(data, dict):
        return {}
    return data


def save_checklist_item(path: Path, key: str, status: str) -> dict[str, dict[str, str]]:
    """Atomically update a single checklist entry and return the full checklist state."""
    clean_status = str(status).strip().lower()
    if clean_status not in VALID_CHECKLIST_STATUSES:
        raise ValueError(
            f"Invalid checklist status {status!r}; expected one of {sorted(VALID_CHECKLIST_STATUSES)}"
        )

    target = Path(path)
    state = load_checklist_state(target)
    state[str(key)] = {
        "status": clean_status,
        "updated_at": datetime.now(timezone.utc).isoformat(),
    }

    target.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=target.parent, prefix="study_checklist_", suffix=".json.tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(state, f, indent=2, sort_keys=True)
            f.write("\n")
        os.replace(tmp_name, target)
    except Exception:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)
        raise

    return state
