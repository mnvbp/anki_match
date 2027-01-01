"""Tab 4: AnkiConnect sync and live study stats (via async httpx)."""

from __future__ import annotations

import asyncio
import sys
from collections import Counter

import pandas as pd
from nicegui import ui

from dashboard.components import kpi_card
from dashboard.state import (
    COLOR_COVERED,
    COLOR_DANGER,
    COLOR_INFO,
    COLOR_PARTIAL,
    COLOR_PRIMARY,
    COLOR_SECONDARY,
    RUNS_DIR,
    ClientSession,
    anki_request_async,
    list_runs,
)
from stages.anki_actions import classify_note_stage, fetch_cards_by_note_ids

MODE_ALL_RUN_NOTES = "All run notes"
MODE_INHOUSE_TAG_ONLY = "inhouse_match tag only"


def _load_run_note_ids(rtag: str) -> list[int]:
    """Read unique anking_note_id values from data/runs/<rtag>/coverage_judged.csv."""
    judged_csv = RUNS_DIR / rtag / "coverage_judged.csv"
    if not judged_csv.exists():
        raise FileNotFoundError(f"Missing {judged_csv}")
    df = pd.read_csv(judged_csv, usecols=["anking_note_id"])
    return sorted({int(nid) for nid in df["anking_note_id"].dropna().tolist()})


def build_ankiconnect_tab(session: ClientSession) -> None:
    """Populate the AnkiConnect tab panel."""
    runs = list_runs()
    default_run = runs[0] if runs else None

    with ui.element("section").classes("w-full app-surface border-b border-zinc-200 px-4 sm:px-6 py-3"):
        with ui.row().classes("items-center gap-2.5 flex-wrap"):
            anki_run_input = ui.select(
                options=runs,
                value=default_run,
                label="Run tag",
                with_input=True,
                new_value_mode="add-unique",
            ).props("dense outlined").classes("w-full sm:w-56")
            session.run_selectors["anki"] = anki_run_input

            query_mode = ui.toggle(
                [MODE_ALL_RUN_NOTES, MODE_INHOUSE_TAG_ONLY],
                value=MODE_ALL_RUN_NOTES,
            ).props("dense no-caps unelevated size=sm toggle-color=primary")

            def run_anki_script(script: str, label: str) -> None:
                rtag = (anki_run_input.value or "").strip()
                if not rtag:
                    ui.notify("Enter a run tag name first.", type="negative")
                    return
                asyncio.create_task(
                    session.run_cmd([sys.executable, script, "--run", rtag], job_label=f"{label}: {rtag}")
                )

            ui.button(
                "Refresh Stats",
                icon="refresh",
                on_click=lambda: asyncio.create_task(load_anki_stats()),
                color="primary",
            ).props("unelevated size=sm")
            ui.button(
                "Push to Lecture Notes",
                icon="upload",
                on_click=lambda: run_anki_script("scripts/push_inhouse_to_anking.py", "Push notes"),
                color="dark",
            ).props("unelevated size=sm").tooltip("Inject matched in-house cards into AnKing Lecture Notes")
            ui.button(
                "Export Feedback",
                icon="sync",
                on_click=lambda: run_anki_script("scripts/export_study_feedback.py", "Export feedback"),
                color="secondary",
            ).props("outline size=sm").tooltip("Pull suspend/flag outcomes back to CSV")
            ui.button(
                "Export Progress CSV",
                icon="download",
                on_click=lambda: run_anki_script("scripts/export_study_feedback.py", "Export progress CSV"),
                color="primary",
            ).props("outline size=sm").tooltip("Export live Anki study progress CSV and category rollup")

    with ui.element("section").classes("w-full px-4 sm:px-6 py-4"):
        stats_row = ui.element("div").classes(
            "grid grid-cols-2 sm:grid-cols-3 lg:grid-cols-6 gap-3 w-full"
        )
        anki_msg = ui.label("").classes("text-xs text-zinc-500 mt-3")

    async def load_anki_stats() -> None:
        """Query AnkiConnect asynchronously for note study funnel and flags for the selected run."""
        stats_row.clear()
        anki_msg.set_text("")
        rtag = (anki_run_input.value or "").strip()
        if not rtag:
            ui.notify("Enter a run tag name first.", type="negative")
            return

        mode = query_mode.value or MODE_ALL_RUN_NOTES
        try:
            if mode == MODE_ALL_RUN_NOTES:
                note_ids = _load_run_note_ids(rtag)
                if not note_ids:
                    session.safe_ui(anki_msg.set_text, f"No note IDs found in data/runs/{rtag}/coverage_judged.csv")
                    return
                by_note = await fetch_cards_by_note_ids(note_ids)
                if not by_note:
                    session.safe_ui(
                        anki_msg.set_text,
                        f"No cards returned by AnkiConnect for {len(note_ids):,} run notes (is Anki running?).",
                    )
                    return
                source_label = f"{rtag} · all run notes"
            else:
                cids = await anki_request_async("findCards", query=f"tag:inhouse_match::{rtag}::*")
                if not cids:
                    session.safe_ui(anki_msg.set_text, f"No cards found for tag:inhouse_match::{rtag}::*")
                    return
                cards = await anki_request_async("cardsInfo", cards=cids)
                by_note = {}
                for card in cards or []:
                    nid = card.get("note")
                    if nid is not None:
                        by_note.setdefault(int(nid), []).append(card)
                source_label = f"{rtag} · inhouse_match tag"

            counts: Counter[str] = Counter()
            red_flags = 0
            total_cards = 0
            for note_cards in by_note.values():
                total_cards += len(note_cards)
                stage = classify_note_stage(note_cards)
                counts[stage] += 1
                if any(c.get("flags") == 1 for c in note_cards):
                    red_flags += 1

            total_notes = len(by_note)
            if not session.disconnected:
                with stats_row:
                    kpi_card("Total", f"{total_notes:,}", f"{total_cards:,} cards", COLOR_SECONDARY)
                    kpi_card("Mature", f"{counts['mature']:,}", "interval ≥ 21d", COLOR_COVERED)
                    kpi_card("Young", f"{counts['young']:,}", "reps > 0, < 21d", COLOR_PRIMARY)
                    kpi_card("Unseen (Unsuspended)", f"{counts['unseen']:,}", "queue ≠ -1, 0 reps", COLOR_INFO)
                    kpi_card("Suspended", f"{counts['suspended']:,}", "all cards queue = -1", COLOR_PARTIAL)
                    kpi_card("Red Flagged", f"{red_flags:,}", "flag = 1", COLOR_DANGER)
                session.safe_ui(anki_msg.set_text, f"Loaded {total_notes:,} notes ({total_cards:,} cards) from {source_label}.")
        except Exception as e:
            session.safe_ui(anki_msg.set_text, f"AnkiConnect unavailable: {e}")
            session.safe_ui(ui.notify, f"AnkiConnect error: {e}", type="negative")

    anki_run_input.on_value_change(lambda e: session.sync_run_selectors("anki", e.value))
