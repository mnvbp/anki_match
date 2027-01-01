"""Tab 2: Match explorer with Browse queries, CSV export, empty-state actions, and Cloze detail dialog."""

from __future__ import annotations

import asyncio
import sys
from typing import Callable

import pandas as pd
from nicegui import ui

from dashboard.components import GRID_COMMON, copy_to_clipboard, render_cloze_html
from dashboard.state import (
    RUNS_DIR,
    ClientSession,
    find_config_for_run,
    get_run_direction,
    list_runs,
)


def build_explorer_tab(session: ClientSession) -> Callable[[], None]:
    """Populate the Explorer tab panel and return its initial load callback."""
    runs = list_runs()
    default_run = runs[0] if runs else None
    last_filtered_df: dict[str, pd.DataFrame | str | None] = {"df": None, "name": "matches.csv"}
    detail_state: dict[str, dict | str] = {"row": {}, "mode": "preview"}

    # --- Match Inspection Dialog (with Preview / Raw toggle for HTML & Cloze) ---
    detail_dialog = ui.dialog()
    with detail_dialog:
        with ui.card().classes("w-full max-w-4xl p-5 rounded app-surface border border-zinc-200"):
            with ui.row().classes("items-center justify-between w-full pb-3 border-b border-zinc-200 gap-2 flex-wrap"):
                detail_title = ui.label("Match Detail").classes("text-sm font-semibold text-zinc-900")
                with ui.row().classes("items-center gap-2"):
                    detail_mode_toggle = ui.toggle(
                        {"preview": "Preview", "raw": "Raw"},
                        value="preview",
                    ).props("dense no-caps unelevated size=sm toggle-color=primary")
                    detail_bucket_badge = ui.badge("", color="grey-8")
                    ui.button(icon="close", on_click=detail_dialog.close).props(
                        "flat round dense size=sm color=secondary"
                    ).tooltip("Close")

            detail_meta_row = ui.row().classes("gap-2 flex-wrap mt-3 text-xs text-zinc-600")
            with ui.element("div").classes("grid grid-cols-1 md:grid-cols-2 gap-4 mt-4 w-full"):
                with ui.element("div").classes("p-3 rounded border border-zinc-200 bg-zinc-50 min-w-0"):
                    ui.label("AnKing Note").classes("text-[11px] font-semibold text-zinc-500 uppercase mb-1.5")
                    detail_anking_html = ui.html("").classes("text-xs text-zinc-900 leading-relaxed break-words")
                    detail_anking_raw = ui.label("").classes("text-xs font-mono text-zinc-900 whitespace-pre-wrap break-words hidden")
                with ui.element("div").classes("p-3 rounded border border-zinc-200 bg-zinc-50 min-w-0"):
                    ui.label("In-House Note").classes("text-[11px] font-semibold text-zinc-500 uppercase mb-1.5")
                    detail_inhouse_html = ui.html("").classes("text-xs text-zinc-900 leading-relaxed break-words")
                    detail_inhouse_raw = ui.label("").classes("text-xs font-mono text-zinc-900 whitespace-pre-wrap break-words hidden")

            detail_reason_wrap = ui.element("div").classes("p-3 rounded border border-zinc-200 app-surface mt-3 w-full")
            with detail_reason_wrap:
                ui.label("Judge Reasoning").classes("text-[11px] font-semibold text-zinc-500 uppercase mb-1")
                detail_reason = ui.label("").classes("text-xs text-zinc-800 whitespace-pre-wrap break-words")

            detail_tags_wrap = ui.element("div").classes("mt-3 w-full")
            with detail_tags_wrap:
                ui.label("Tags").classes("text-[11px] font-semibold text-zinc-500 uppercase mb-1")
                detail_tags = ui.label("").classes("text-[11px] font-mono text-zinc-600 break-all")

    def _apply_detail_mode(mode: str) -> None:
        is_preview = mode == "preview"
        detail_anking_html.classes(remove="hidden" if is_preview else "", add="" if is_preview else "hidden")
        detail_inhouse_html.classes(remove="hidden" if is_preview else "", add="" if is_preview else "hidden")
        detail_anking_raw.classes(remove="" if is_preview else "hidden", add="hidden" if is_preview else "")
        detail_inhouse_raw.classes(remove="" if is_preview else "hidden", add="hidden" if is_preview else "")

    detail_mode_toggle.on_value_change(lambda e: _apply_detail_mode(str(e.value)))

    def open_match_detail(row: dict) -> None:
        if not row:
            return
        detail_state["row"] = row
        bucket = str(row.get("bucket") or row.get("tag") or "row")
        color_map = {"covered": "positive", "partial": "warning", "none": "grey-6"}
        detail_title.set_text(f"Match Detail · {bucket.title()}" if "bucket" in row else "Row Detail")
        detail_bucket_badge.set_text(bucket.upper())
        detail_bucket_badge.props(f"color={color_map.get(bucket.lower(), 'grey-7')}")

        detail_meta_row.clear()
        with detail_meta_row:
            for key, label in [
                ("rerank_score", "Rerank"),
                ("score", "Score"),
                ("emb_sim", "Emb Sim"),
                ("term_overlap", "Overlap"),
                ("yield", "Yield"),
                ("judge_verdict", "Verdict"),
                ("study_outcome", "Outcome"),
                ("study_reps", "Reps"),
                ("study_flags", "Flags"),
            ]:
                if key in row and str(row[key]) != "":
                    ui.badge(f"{label}: {row[key]}", color="grey-8").props("outline")

        anking_text = str(row.get("anking") or "")
        inhouse_text = str(row.get("inhouse") or "")
        detail_anking_html.set_content(render_cloze_html(anking_text))
        detail_inhouse_html.set_content(render_cloze_html(inhouse_text))
        detail_anking_raw.set_text(anking_text or "—")
        detail_inhouse_raw.set_text(inhouse_text or "—")
        _apply_detail_mode(str(detail_mode_toggle.value))

        reason = str(row.get("judge_reason") or "").strip()
        detail_reason.set_text(reason or "—")
        detail_reason_wrap.set_visibility(bool(reason))

        tags_val = str(row.get("anking_tags") or row.get("tag") or "").strip()
        detail_tags.set_text(tags_val or "—")
        detail_tags_wrap.set_visibility(bool(tags_val))

        detail_dialog.open()

    # --- Filter Toolbar Band ---
    with ui.element("section").classes("w-full app-surface border-b border-zinc-200 px-4 sm:px-6 py-3"):
        with ui.row().classes("items-center gap-2.5 w-full flex-wrap"):
            run_select = ui.select(
                options=runs, value=default_run, label="Run"
            ).props("dense outlined").classes("w-full sm:w-44")
            session.run_selectors["explorer"] = run_select

            dataset_select = ui.select(
                options={
                    "coverage": "Coverage (Judged)",
                    "feedback": "Study Feedback",
                    "review": "Hand-Label Sample",
                    "tags": "Tag Summary",
                },
                value="coverage",
                label="Dataset",
            ).props("dense outlined").classes("w-full sm:w-48")
            bucket_filter = ui.select(
                options=["all", "covered", "partial", "none"],
                value="all",
                label="Bucket",
            ).props("dense outlined").classes("w-28 sm:w-32")
            min_rerank = ui.number(
                label="Min Rerank", value=0.0, min=0.0, max=1.0, step=0.05
            ).props("dense outlined").classes("w-28")
            search_input = ui.input(
                label="Search text / tags",
                placeholder="Enter to filter",
            ).props("dense outlined clearable").classes("w-full sm:flex-1 sm:min-w-48 max-w-sm")
            ui.button("Filter", icon="filter_list", on_click=lambda: load_run_data(), color="primary").props(
                "unelevated size=sm"
            )

            def analyze_blocks() -> None:
                if not run_select.value:
                    ui.notify("Select a run directory first.", type="negative")
                    return
                asyncio.create_task(
                    session.run_cmd(
                        [sys.executable, "scripts/analyze_blocks.py", "--run", run_select.value],
                        on_done=load_run_data,
                        job_label=f"Analyze: {run_select.value}",
                    )
                )

            ui.button(
                "Analyze Blocks",
                icon="analytics",
                on_click=analyze_blocks,
                color="secondary",
            ).props("outline size=sm").tooltip("scripts/analyze_blocks.py")

            def download_filtered_csv() -> None:
                df = last_filtered_df["df"]
                if not isinstance(df, pd.DataFrame) or df.empty:
                    ui.notify("No rows to export.", type="warning")
                    return
                csv_bytes = df.to_csv(index=False).encode("utf-8")
                ui.download(csv_bytes, str(last_filtered_df["name"]))

            ui.button(icon="download", on_click=download_filtered_csv).props(
                "flat round dense size=sm color=secondary"
            ).tooltip("Download filtered rows as CSV")

    # --- Content Area ---
    with ui.element("section").classes("w-full px-4 sm:px-6 py-4"):
        with ui.row().classes("items-center justify-between w-full mb-2 flex-wrap gap-2"):
            with ui.row().classes("items-center gap-2"):
                row_count_label = ui.label("").classes("text-xs text-zinc-600 tabular-nums")
                direction_badge = ui.badge("", color="grey-6").props("outline hidden")

        # Exported Browse Queries (with copy button & auto-load)
        with ui.expansion("Anki Browse Queries", icon="content_copy", value=False).classes(
            "w-full mb-4 app-surface border border-zinc-200 rounded"
        ):
            with ui.row().classes("items-center gap-2.5 w-full flex-wrap"):
                query_file_select = ui.select(
                    options={
                        "unsuspend_covered.txt": "Covered (unsuspend_covered.txt)",
                        "unsuspend_partial.txt": "Partial (unsuspend_partial.txt)",
                        "unsuspend_none.txt": "Not Covered (unsuspend_none.txt)",
                        "by_lecture/unsuspend_by_lecture.txt": "By Lecture",
                        "by_lecture/remaining/unsuspend_remaining_by_lecture.txt": "Remaining by Lecture",
                    },
                    value="unsuspend_covered.txt",
                    label="Query File",
                ).props("dense outlined").classes("w-full sm:w-80 max-w-full")
                ui.button("Load", icon="refresh", on_click=lambda: load_query_file(), color="primary").props(
                    "outline size=sm"
                )
                ui.button(
                    "Copy",
                    icon="content_copy",
                    on_click=lambda: copy_to_clipboard(query_text_area.value, "Query copied to clipboard"),
                    color="dark",
                ).props("unelevated size=sm")
                query_file_status = ui.label("").classes("text-xs text-zinc-500 tabular-nums")

            query_text_area = ui.textarea(
                placeholder="Select a query file to inspect and copy..."
            ).props("readonly outlined rows=5").classes("w-full font-mono text-xs mt-2")

            def load_query_file() -> None:
                rname = run_select.value
                rel = query_file_select.value
                if not rname or not rel:
                    return
                fpath = RUNS_DIR / rname / rel
                if not fpath.exists():
                    query_text_area.value = ""
                    query_file_status.set_text(f"Missing {rel}")
                    return
                text = fpath.read_text(encoding="utf-8")
                query_text_area.value = text
                query_file_status.set_text(f"{len(text):,} chars")

            query_file_select.on_value_change(lambda _: load_query_file())

        # Empty state banner with contextual action button
        explorer_empty_box = ui.row().classes(
            "hidden items-center justify-between w-full px-4 py-3 mb-4 rounded border border-amber-200 bg-amber-50 text-amber-900 text-xs gap-3 flex-wrap"
        )
        with explorer_empty_box:
            explorer_empty_label = ui.label("")
            explorer_empty_action_slot = ui.row().classes("gap-2")

        # Matches Grid (compact rows + click to inspect)
        with ui.row().classes("items-center justify-between w-full mb-1.5"):
            matches_grid_label = ui.label("Matches").classes("text-sm font-semibold text-zinc-900")
            ui.label("Click a row to inspect full cards").classes("text-[11px] text-zinc-500")

        matches_grid = ui.aggrid(
            {
                **GRID_COMMON,
                "rowSelection": "single",
                "columnDefs": [
                    {"field": "rerank_score", "width": 105},
                    {"field": "bucket", "width": 95},
                    {"field": "anking", "flex": 1.3, "minWidth": 220},
                    {"field": "inhouse", "flex": 1.3, "minWidth": 220},
                    {"field": "judge_reason", "flex": 1.2, "minWidth": 200},
                ],
                "rowData": [],
            }
        ).classes("w-full h-[26rem] border border-zinc-200 rounded")

        matches_grid.on("cellClicked", lambda e: open_match_detail(e.args.get("data", {})))

        # Block & Subject Breakdown Grid + missing banner
        with ui.row().classes("items-center justify-between w-full mt-5 mb-1.5 gap-2 flex-wrap"):
            ui.label("Block & Subject Breakdown").classes("text-sm font-semibold text-zinc-900")
            block_missing_btn = ui.button(
                "Run Analyze Blocks",
                icon="analytics",
                on_click=analyze_blocks,
                color="warning",
            ).props("outline size=xs hidden")

        block_grid = ui.aggrid(
            {
                **GRID_COMMON,
                "columnDefs": [
                    {"field": "block", "flex": 1.4, "minWidth": 180},
                    {"field": "subject", "flex": 1.4, "minWidth": 180},
                    {"field": "covered", "flex": 0.7, "minWidth": 90},
                    {"field": "partial", "flex": 0.7, "minWidth": 90},
                    {"field": "none", "flex": 0.7, "minWidth": 90},
                    {"field": "total_hy", "flex": 0.8, "minWidth": 95},
                    {"field": "pct_covered", "flex": 0.9, "minWidth": 105},
                ],
                "rowData": [],
            }
        ).classes("w-full h-64 border border-zinc-200 rounded")

    def _col_def(col: str) -> dict:
        widths = {
            "rerank_score": 105,
            "score": 90,
            "emb_sim": 90,
            "term_overlap": 100,
            "yield": 72,
            "bucket": 92,
            "bucket_before_judge": 130,
            "judge_verdict": 130,
            "judge_supporting_ranks": 115,
            "study_outcome": 140,
            "study_reps": 88,
            "study_flags": 100,
            "flagged_false_positive": 110,
            "label": 90,
            "tag": 240,
            "anking": 320,
            "inhouse": 320,
            "judge_reason": 300,
            "anking_tags": 220,
        }
        d: dict = {"field": col, "width": widths.get(col, 110)}
        if col in ("anking", "inhouse", "judge_reason"):
            d.update({"flex": 1.2, "minWidth": 200, "tooltipField": col})
        return d

    def _show_empty_action(rname: str, dataset: str, src_name: str) -> None:
        explorer_empty_label.set_text(f"Missing {src_name} in {rname}.")
        explorer_empty_action_slot.clear()
        with explorer_empty_action_slot:
            if dataset == "coverage":
                cfg_path = find_config_for_run(rname)
                if cfg_path:
                    ui.button(
                        "Run Judge",
                        icon="gavel",
                        color="primary",
                        on_click=lambda cp=cfg_path: asyncio.create_task(
                            session.run_cmd(
                                [sys.executable, "run.py", "--config", cp, "--step", "judge"],
                                on_done=load_run_data,
                                job_label=f"{rname}: judge",
                            )
                        ),
                    ).props("unelevated size=xs")
            elif dataset == "feedback":
                ui.button(
                    "Export Feedback",
                    icon="sync",
                    color="primary",
                    on_click=lambda rn=rname: asyncio.create_task(
                        session.run_cmd(
                            [sys.executable, "scripts/export_study_feedback.py", "--run", rn],
                            on_done=load_run_data,
                            job_label=f"Export feedback: {rn}",
                        )
                    ),
                ).props("unelevated size=xs")
            elif dataset == "tags":
                cfg_path = find_config_for_run(rname)
                if cfg_path:
                    ui.button(
                        "Run Export",
                        icon="file_download",
                        color="primary",
                        on_click=lambda cp=cfg_path: asyncio.create_task(
                            session.run_cmd(
                                [sys.executable, "run.py", "--config", cp, "--step", "export"],
                                on_done=load_run_data,
                                job_label=f"{rname}: export",
                            )
                        ),
                    ).props("unelevated size=xs")
        explorer_empty_box.classes(remove="hidden", add="flex")

    def load_run_data() -> None:
        """Load block breakdown and filtered dataset rows for the selected run."""
        rname = run_select.value
        if not rname:
            return
        rdir = RUNS_DIR / rname

        bpath = rdir / "block_subject_breakdown.csv"
        if bpath.exists():
            bdf = pd.read_csv(bpath)
            block_grid.options["rowData"] = bdf.to_dict(orient="records")
            block_missing_btn.props(add="hidden")
        else:
            block_grid.options["rowData"] = []
            block_missing_btn.props(remove="hidden")
        block_grid.update()

        dataset = dataset_select.value
        if dataset == "feedback":
            src = rdir / "coverage_judged_feedback.csv"
            label_text = "Study Feedback (top 500)"
            preferred_cols = [
                "rerank_score", "bucket", "study_outcome", "study_reps",
                "study_flags", "flagged_false_positive", "judge_verdict",
                "anking", "inhouse", "judge_reason",
            ]
        elif dataset == "review":
            src = rdir / "review_pairs_reranked.csv"
            label_text = "Hand-Label Sample"
            preferred_cols = ["score", "rerank_score", "term_overlap", "label", "anking", "inhouse"]
        elif dataset == "tags":
            src = rdir / "tag_summary.csv"
            label_text = "Tag Summary"
            preferred_cols = ["tag", "covered", "partial", "none", "total", "pct_covered"]
        else:
            src = rdir / "coverage_judged.csv"
            label_text = f"Matches · {src.name} (top 500)"
            preferred_cols = [
                "rerank_score", "score", "emb_sim", "term_overlap", "yield",
                "bucket", "bucket_before_judge", "judge_verdict",
                "judge_supporting_ranks", "anking", "inhouse", "judge_reason",
                "anking_tags",
            ]

        matches_grid_label.set_text(label_text)
        if not src.exists():
            _show_empty_action(rname, dataset, src.name)
            row_count_label.set_text("")
            last_filtered_df["df"] = None
            matches_grid.options["rowData"] = []
            matches_grid.update()
            return

        explorer_empty_box.classes(remove="flex", add="hidden")
        df = pd.read_csv(src)
        if bucket_filter.value != "all" and "bucket" in df.columns:
            df = df[df["bucket"] == bucket_filter.value]
        if min_rerank.value and "rerank_score" in df.columns:
            df = df[df["rerank_score"] >= float(min_rerank.value)]
        q = (search_input.value or "").strip()
        if q:
            search_cols = [
                c for c in ("anking", "inhouse", "anking_tags", "inhouse_tags", "judge_reason", "tag", "study_outcome")
                if c in df.columns
            ]
            if search_cols:
                mask = pd.Series(False, index=df.index)
                for c in search_cols:
                    mask |= df[c].astype(str).str.contains(q, case=False, na=False)
                df = df[mask]

        total = len(df)
        if "rerank_score" in df.columns:
            df = df.sort_values("rerank_score", ascending=False)
        last_filtered_df["df"] = df
        last_filtered_df["name"] = f"{rname}_{dataset}_filtered.csv"

        df = df.head(500)
        for num_col in ("rerank_score", "score", "emb_sim", "term_overlap"):
            if num_col in df.columns:
                df[num_col] = pd.to_numeric(df[num_col], errors="coerce").round(4)

        cols = [c for c in preferred_cols if c in df.columns]
        matches_grid.options["columnDefs"] = [_col_def(c) for c in cols]
        matches_grid.options["rowData"] = df[cols].fillna("").to_dict(orient="records")
        matches_grid.update()
        row_count_label.set_text(f"Showing {len(df):,} of {total:,} rows · {src.name}")
        direction = get_run_direction(rname)
        is_ih2ak = direction == "inhouse_to_anking"
        direction_badge.set_text("IH → AK" if is_ih2ak else "AK → IH")
        direction_badge.props(f"color={'info' if is_ih2ak else 'grey-6'} outline")
        direction_badge.props(remove="hidden")

    def _on_explorer_run_change(e) -> None:
        session.sync_run_selectors("explorer", e.value)
        load_run_data()
        if query_file_select.value:
            load_query_file()

    def _on_search_change(e) -> None:
        # Automatically reload when cleared via the clearable icon
        if not (e.value or "").strip():
            load_run_data()

    run_select.on_value_change(_on_explorer_run_change)
    dataset_select.on_value_change(lambda _: load_run_data())
    bucket_filter.on_value_change(lambda _: load_run_data())
    search_input.on("keydown.enter", lambda _: load_run_data())
    search_input.on_value_change(_on_search_change)
    session.on_explorer_reload = load_run_data

    return load_run_data
