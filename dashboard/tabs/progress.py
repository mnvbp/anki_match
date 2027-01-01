"""Tab 4: Live Anki study progress, checklist sweep, cross-yield matrix, and resource triage."""

from __future__ import annotations

import asyncio
import re
from pathlib import Path
from typing import Any

import pandas as pd
from nicegui import ui

from dashboard.components import (
    GRID_COMMON,
    clean_label,
    copy_to_clipboard,
    kpi_card,
    system_sort_key,
)
from dashboard.state import (
    COLOR_BORDER,
    COLOR_COVERED,
    COLOR_DANGER,
    COLOR_INFO,
    COLOR_MUTED,
    COLOR_NONE,
    COLOR_PARTIAL,
    COLOR_PRIMARY,
    COLOR_SECONDARY,
    ROOT,
    RUNS_DIR,
    ClientSession,
    list_runs,
)
from stages.anki_actions import (
    build_anki_browse_query,
    fetch_cards_by_note_ids,
    load_checklist_state,
    preview_unsuspend_cards,
    save_checklist_item,
    unsuspend_cards,
)
from stages.resource_triage import rank_missing_resources, summarize_available_sources
from stages.study_progress import (
    compute_category_rollup,
    compute_cross_run_matrix,
    export_progress_bundle,
    merge_live_progress,
    parse_system_and_category,
)

ALL_RUNS = "__all__"
CHECKLIST_PATH = ROOT / "data" / "study_checklist.json"
HISTORY_PATH = ROOT / "data" / "progress_history.csv"
SOURCE_OPTIONS = ("B&B", "Bootcamp", "Sketchy", "FirstAid")


def _slugify_tag_part(value: str) -> str:
    """Convert a label like 'Pathology & Lab' into a safe Anki tag segment."""
    slug = re.sub(r"[^a-zA-Z0-9_]+", "_", str(value or "").strip().lower())
    return slug.strip("_") or "general"


def _stage_stacked_bar_option(
    labels: list[str],
    mature: list[int],
    young: list[int],
    unseen: list[int],
    suspended: list[int],
    dark: bool = False,
) -> dict[str, Any]:
    """Build a horizontal stacked ECharts bar config for Anki study stages."""
    label_color = "#a1a1aa" if dark else COLOR_SECONDARY
    muted_color = "#71717a" if dark else COLOR_MUTED
    axis_color = "#3f3f46" if dark else COLOR_BORDER
    split_color = "#27272a" if dark else "#f4f4f5"

    mature_color = "#22c55e" if dark else COLOR_COVERED
    young_color = "#f59e0b" if dark else COLOR_PARTIAL
    unseen_color = "#38bdf8" if dark else COLOR_INFO
    suspended_color = "#52525b" if dark else COLOR_NONE

    cat_axis = {
        "type": "category",
        "data": labels,
        "axisLabel": {
            "color": label_color,
            "fontSize": 11,
            "interval": 0,
            "width": 145,
            "overflow": "truncate",
        },
        "axisLine": {"lineStyle": {"color": axis_color}},
        "axisTick": {"show": False},
    }
    val_axis = {
        "type": "value",
        "axisLabel": {"color": muted_color, "fontSize": 11},
        "splitLine": {"lineStyle": {"color": split_color}},
    }

    series = [
        {
            "name": "Mature",
            "type": "bar",
            "stack": "total",
            "data": mature,
            "itemStyle": {"color": mature_color},
            "barMaxWidth": 26,
        },
        {
            "name": "Young",
            "type": "bar",
            "stack": "total",
            "data": young,
            "itemStyle": {"color": young_color},
            "barMaxWidth": 26,
        },
        {
            "name": "Unseen",
            "type": "bar",
            "stack": "total",
            "data": unseen,
            "itemStyle": {"color": unseen_color},
            "barMaxWidth": 26,
        },
        {
            "name": "Suspended",
            "type": "bar",
            "stack": "total",
            "data": suspended,
            "itemStyle": {"color": suspended_color},
            "barMaxWidth": 26,
        },
    ]

    return {
        "backgroundColor": "transparent",
        "tooltip": {
            "trigger": "axis",
            "axisPointer": {"type": "shadow"},
            "backgroundColor": "#18181b" if dark else "#ffffff",
            "borderColor": "#3f3f46" if dark else "#e4e4e7",
            "textStyle": {"color": "#f4f4f5" if dark else "#18181b", "fontSize": 12},
        },
        "legend": {
            "top": 0,
            "right": 0,
            "itemWidth": 10,
            "itemHeight": 10,
            "textStyle": {"fontSize": 11, "color": label_color},
        },
        "grid": {
            "left": 12,
            "right": 16,
            "top": 30,
            "bottom": 12,
            "containLabel": True,
        },
        "xAxis": val_axis,
        "yAxis": cat_axis,
        "series": series,
    }


def _checklist_key(run_name: str, system: str, category: str) -> str:
    """Build Shared Contract #4 checklist key."""
    return f"{run_name}::{system}::{category}"


def _derive_status_label(row: dict[str, Any], manual_status: str | None) -> str:
    """Combine manual checklist status with auto-computed study stage progress."""
    if manual_status == "done":
        return "Done"
    if manual_status == "skipped":
        return "Skipped"
    total = int(row.get("total", 0) or 0)
    suspended = int(row.get("suspended", 0) or 0)
    unsuspended = int(row.get("unsuspended", 0) or 0)
    studied = int(row.get("studied", 0) or 0)
    if total > 0 and suspended == 0 and studied == total:
        return "Auto-Complete"
    if total > 0 and suspended == 0 and unsuspended == total:
        return "Swept"
    if unsuspended > 0:
        return "In Progress"
    return "Todo"


def _load_runs_raw_df(selected_run: str | None) -> pd.DataFrame:
    """Load coverage_judged.csv for a single run or concatenate across all runs."""
    if not RUNS_DIR.exists():
        return pd.DataFrame()
    if not selected_run:
        return pd.DataFrame()

    if selected_run == ALL_RUNS:
        run_names = list_runs()
    else:
        run_names = [selected_run]

    frames: list[pd.DataFrame] = []
    for rname in run_names:
        judged_path = RUNS_DIR / rname / "coverage_judged.csv"
        if not judged_path.exists():
            continue
        df = pd.read_csv(judged_path)
        df["_run_name"] = rname
        frames.append(df)

    if not frames:
        return pd.DataFrame()
    return pd.concat(frames, ignore_index=True)


def _extract_note_ids(df: pd.DataFrame) -> list[int]:
    """Return sorted unique integer AnKing note IDs from a DataFrame."""
    if df.empty or "anking_note_id" not in df.columns:
        return []
    nids: set[int] = set()
    for val in df["anking_note_id"].dropna():
        try:
            nids.add(int(val))
        except (TypeError, ValueError):
            continue
    return sorted(nids)


def _filter_by_bucket(df: pd.DataFrame, bucket_value: str) -> pd.DataFrame:
    """Filter a coverage DataFrame by bucket selection."""
    if df.empty or bucket_value == "all" or "bucket" not in df.columns:
        return df
    return df[df["bucket"] == bucket_value].copy()


def _attach_system_category(df: pd.DataFrame) -> pd.DataFrame:
    """Ensure _system and _category helper columns exist for fast row lookups."""
    if df.empty:
        return df
    out = df.copy()
    tag_col = next(
        (c for c in ("anking_tags", "tags", "anking_tag") if c in out.columns),
        None,
    )
    if tag_col is None:
        out["_system"] = "Unknown"
        out["_category"] = "General"
        return out
    parsed = out[tag_col].fillna("").astype(str).map(parse_system_and_category)
    out["_system"] = [p[0] for p in parsed]
    out["_category"] = [p[1] for p in parsed]
    return out


def _aggregate_cross_yield(rollup_df: pd.DataFrame) -> list[dict[str, Any]]:
    """Collapse cross-run rollup DataFrame into System × Yield (1, 2, 3+) matrix rows."""
    if rollup_df.empty:
        return []

    rows: list[dict[str, Any]] = []
    for system, grp in rollup_df.groupby("system", dropna=False):
        runs_str = ", ".join(sorted(grp["run_name"].astype(str).unique().tolist()))

        def _bucket_stats(sub: pd.DataFrame) -> tuple[int, float, float]:
            tot = int(sub["total"].sum())
            unsusp = int(sub["unsuspended"].sum())
            studied = int(sub["studied"].sum())
            pct_u = round(unsusp / tot * 100.0, 1) if tot else 0.0
            pct_s = round(studied / unsusp * 100.0, 1) if unsusp else 0.0
            return tot, pct_u, pct_s

        y_col = grp["yield_num"]
        y1_tot, y1_pu, y1_ps = _bucket_stats(grp[y_col == 1])
        y2_tot, y2_pu, y2_ps = _bucket_stats(grp[y_col == 2])
        y3_tot, y3_pu, y3_ps = _bucket_stats(grp[y_col.fillna(0) >= 3])
        all_tot, all_pu, all_ps = _bucket_stats(grp)

        rows.append(
            {
                "system": clean_label(str(system)),
                "_system_raw": str(system),
                "runs": runs_str,
                "y1_total": y1_tot,
                "y1_pct_unsusp": y1_pu,
                "y1_pct_studied": y1_ps,
                "y2_total": y2_tot,
                "y2_pct_unsusp": y2_pu,
                "y2_pct_studied": y2_ps,
                "y3p_total": y3_tot,
                "y3p_pct_unsusp": y3_pu,
                "y3p_pct_studied": y3_ps,
                "total_all": all_tot,
                "pct_unsusp_all": all_pu,
                "pct_studied_all": all_ps,
            }
        )

    rows.sort(key=lambda r: system_sort_key(r["_system_raw"]))
    return rows


def build_progress_tab(session: ClientSession) -> None:
    """Populate the Study Progress & Checklist tab panel."""
    runs = list_runs()
    run_options: dict[str, str] = {ALL_RUNS: "All Runs"}
    for r in runs:
        run_options[r] = r
    default_run = runs[0] if runs else ALL_RUNS

    state: dict[str, Any] = {
        "raw_df": pd.DataFrame(),
        "merged_df": pd.DataFrame(),
        "cards_by_note": {},
        "is_live_synced": False,
        "checklist_state": load_checklist_state(CHECKLIST_PATH),
        "selected_checklist_row": None,
        "selected_resource_row": None,
        "triage_notes_by_path": {},
        "cross_run_df": pd.DataFrame(),
    }

    # --- Toolbar Band ---
    with ui.element("section").classes(
        "w-full app-surface border-b border-zinc-200 px-4 sm:px-6 py-3"
    ):
        with ui.row().classes("items-center justify-between gap-3 w-full flex-wrap"):
            with ui.row().classes("items-center gap-2.5 flex-wrap w-full sm:w-auto"):
                run_select = ui.select(
                    options=run_options, value=default_run, label="Run"
                ).props("dense outlined").classes("w-full sm:w-48")

                bucket_select = ui.select(
                    options={
                        "all": "All",
                        "covered": "Covered",
                        "partial": "Partial",
                        "none": "Not Covered",
                    },
                    value="all",
                    label="Bucket Filter",
                ).props("dense outlined").classes("w-full sm:w-40")

                sync_btn = ui.button(
                    "Sync Live Anki",
                    icon="sync",
                    on_click=lambda: asyncio.create_task(sync_live_anki()),
                    color="primary",
                ).props("unelevated size=sm")

                export_btn = ui.button(
                    "Export Progress CSV",
                    icon="download",
                    on_click=lambda: asyncio.create_task(export_csv_bundle()),
                    color="secondary",
                ).props("outline size=sm")

            progress_status = ui.label("Loading runs...").classes(
                "text-xs text-zinc-500 tabular-nums"
            )

    with ui.element("section").classes("w-full px-4 sm:px-6 py-4"):
        # --- KPI Strip ---
        kpi_container = ui.element("div").classes(
            "grid grid-cols-2 sm:grid-cols-3 lg:grid-cols-5 gap-3 w-full"
        )

        # --- Stacked Horizontal ECharts Bar Chart by Category ---
        with ui.element("div").classes(
            "p-4 app-surface border border-zinc-200 rounded mt-3 w-full"
        ):
            with ui.row().classes("items-center justify-between w-full mb-2"):
                ui.label("Study Stage by Category").classes(
                    "text-sm font-semibold text-zinc-900"
                )
                chart_caption = ui.label("Mature / Young / Unseen / Suspended").classes(
                    "text-xs text-zinc-500"
                )
            cat_stage_chart = ui.echart({}).classes("w-full h-72")

        # --- Sub-tabs ---
        with ui.tabs().classes(
            "w-full mt-4 app-surface border border-zinc-200 rounded"
        ).props(
            "align=left active-color=primary indicator-color=primary dense no-caps"
        ) as p_tabs:
            ptab_checklist = ui.tab("Checklist & Sweep", icon="checklist")
            ptab_matrix = ui.tab("Cross-Yield Matrix", icon="grid_on")
            ptab_triage = ui.tab("Resource Triage", icon="video_library")

        with ui.tab_panels(p_tabs, value=ptab_checklist).classes(
            "w-full bg-transparent p-0 mt-3"
        ):
            # ---- Sub-tab 1: Checklist & Sweep ----
            with ui.tab_panel(ptab_checklist).classes("p-0"):
                with ui.element("div").classes(
                    "p-4 app-surface border border-zinc-200 rounded w-full"
                ):
                    with ui.row().classes(
                        "items-center justify-between gap-2 w-full flex-wrap mb-3"
                    ):
                        selected_checklist_label = ui.label(
                            "Select a row to preview unsuspend or toggle status."
                        ).classes("text-xs text-zinc-500")

                        with ui.row().classes("items-center gap-2 flex-wrap"):
                            preview_unsuspend_btn = ui.button(
                                "Preview & Unsuspend Remaining",
                                icon="lock_open",
                                on_click=lambda: asyncio.create_task(
                                    open_unsuspend_dialog()
                                ),
                                color="primary",
                            ).props("unelevated size=sm")
                            copy_checklist_query_btn = ui.button(
                                "Copy Browse Query",
                                icon="content_copy",
                                on_click=lambda: copy_selected_checklist_query(),
                                color="secondary",
                            ).props("outline size=sm")
                            ui.button(
                                "Done",
                                icon="check_circle",
                                on_click=lambda: set_selected_checklist_status("done"),
                                color="positive",
                            ).props("outline size=sm")
                            ui.button(
                                "Skip",
                                icon="skip_next",
                                on_click=lambda: set_selected_checklist_status("skipped"),
                                color="warning",
                            ).props("outline size=sm")
                            ui.button(
                                "Todo",
                                icon="radio_button_unchecked",
                                on_click=lambda: set_selected_checklist_status("todo"),
                                color="secondary",
                            ).props("flat size=sm")

                    checklist_grid = ui.aggrid(
                        {
                            **GRID_COMMON,
                            "rowSelection": "single",
                            "columnDefs": [
                                {
                                    "field": "run_name",
                                    "headerName": "Run",
                                    "flex": 1.1,
                                    "minWidth": 110,
                                },
                                {
                                    "field": "system_display",
                                    "headerName": "System",
                                    "flex": 1.5,
                                    "minWidth": 140,
                                },
                                {
                                    "field": "yield_label",
                                    "headerName": "Yield",
                                    "flex": 0.9,
                                    "minWidth": 90,
                                },
                                {
                                    "field": "category",
                                    "headerName": "Category",
                                    "flex": 1.4,
                                    "minWidth": 130,
                                },
                                {"field": "total", "headerName": "Total", "flex": 0.75},
                                {
                                    "field": "unsuspended",
                                    "headerName": "Unsuspended",
                                    "flex": 0.95,
                                },
                                {
                                    "field": "studied",
                                    "headerName": "Studied",
                                    "flex": 0.8,
                                },
                                {
                                    "field": "mature",
                                    "headerName": "Mature",
                                    "flex": 0.8,
                                },
                                {
                                    "field": "suspended",
                                    "headerName": "Suspended",
                                    "flex": 0.9,
                                },
                                {
                                    "field": "pct_studied_of_unsuspended",
                                    "headerName": "% Studied",
                                    "flex": 0.9,
                                },
                                {
                                    "field": "status_pill",
                                    "headerName": "Status",
                                    "flex": 1.1,
                                    "minWidth": 115,
                                },
                            ],
                            "rowData": [],
                        }
                    ).classes("w-full h-96")

            # ---- Sub-tab 2: Cross-Yield Matrix ----
            with ui.tab_panel(ptab_matrix).classes("p-0"):
                with ui.element("div").classes(
                    "p-4 app-surface border border-zinc-200 rounded w-full"
                ):
                    with ui.row().classes(
                        "items-center justify-between w-full mb-2 flex-wrap gap-2"
                    ):
                        ui.label(
                            "Cross-Run Progress Matrix (System × Yield)"
                        ).classes("text-sm font-semibold text-zinc-900")
                        matrix_status = ui.label(
                            "All runs under data/runs/*"
                        ).classes("text-xs text-zinc-500")

                    matrix_grid = ui.aggrid(
                        {
                            **GRID_COMMON,
                            "columnDefs": [
                                {
                                    "field": "system",
                                    "headerName": "System",
                                    "flex": 1.8,
                                    "minWidth": 150,
                                },
                                {
                                    "field": "runs",
                                    "headerName": "Runs",
                                    "flex": 1.3,
                                    "minWidth": 120,
                                },
                                {
                                    "field": "y1_total",
                                    "headerName": "Y1 Total",
                                    "flex": 0.8,
                                },
                                {
                                    "field": "y1_pct_unsusp",
                                    "headerName": "Y1 % Unsusp",
                                    "flex": 0.95,
                                },
                                {
                                    "field": "y1_pct_studied",
                                    "headerName": "Y1 % Studied",
                                    "flex": 0.95,
                                },
                                {
                                    "field": "y2_total",
                                    "headerName": "Y2 Total",
                                    "flex": 0.8,
                                },
                                {
                                    "field": "y2_pct_unsusp",
                                    "headerName": "Y2 % Unsusp",
                                    "flex": 0.95,
                                },
                                {
                                    "field": "y2_pct_studied",
                                    "headerName": "Y2 % Studied",
                                    "flex": 0.95,
                                },
                                {
                                    "field": "y3p_total",
                                    "headerName": "Y3+ Total",
                                    "flex": 0.85,
                                },
                                {
                                    "field": "y3p_pct_unsusp",
                                    "headerName": "Y3+ % Unsusp",
                                    "flex": 1.0,
                                },
                                {
                                    "field": "y3p_pct_studied",
                                    "headerName": "Y3+ % Studied",
                                    "flex": 1.0,
                                },
                                {
                                    "field": "total_all",
                                    "headerName": "All Total",
                                    "flex": 0.85,
                                },
                                {
                                    "field": "pct_unsusp_all",
                                    "headerName": "All % Unsusp",
                                    "flex": 1.0,
                                },
                                {
                                    "field": "pct_studied_all",
                                    "headerName": "All % Studied",
                                    "flex": 1.0,
                                },
                            ],
                            "rowData": [],
                        }
                    ).classes("w-full h-96")

            # ---- Sub-tab 3: Resource Triage ----
            with ui.tab_panel(ptab_triage).classes("p-0"):
                with ui.element("div").classes(
                    "p-4 app-surface border border-zinc-200 rounded w-full"
                ):
                    with ui.row().classes(
                        "items-center justify-between gap-2.5 w-full flex-wrap mb-3"
                    ):
                        with ui.row().classes("items-center gap-3 flex-wrap"):
                            source_select = ui.select(
                                options=list(SOURCE_OPTIONS),
                                value="B&B",
                                label="Resource Source",
                            ).props("dense outlined").classes("w-44")
                            only_suspended_switch = ui.switch(
                                "Only still suspended", value=False
                            )
                        with ui.row().classes("items-center gap-2 flex-wrap"):
                            triage_source_counts = ui.label("").classes(
                                "text-xs text-zinc-500 tabular-nums"
                            )
                            ui.button(
                                "Copy Browse Query",
                                icon="content_copy",
                                on_click=lambda: copy_selected_resource_query(),
                                color="secondary",
                            ).props("outline size=sm")

                    triage_grid = ui.aggrid(
                        {
                            **GRID_COMMON,
                            "rowSelection": "single",
                            "columnDefs": [
                                {
                                    "field": "short_label",
                                    "headerName": "Video / Topic",
                                    "flex": 2.4,
                                    "minWidth": 220,
                                },
                                {
                                    "field": "card_count",
                                    "headerName": "Remaining Cards",
                                    "flex": 1.0,
                                    "minWidth": 120,
                                },
                                {
                                    "field": "pct_of_remaining",
                                    "headerName": "% of Remaining",
                                    "flex": 1.0,
                                    "minWidth": 120,
                                },
                                {
                                    "field": "path",
                                    "headerName": "Tag Path",
                                    "flex": 2.6,
                                    "minWidth": 240,
                                },
                            ],
                            "rowData": [],
                        }
                    ).classes("w-full h-96")

    def _get_selected_row_matching_df() -> pd.DataFrame:
        """Return rows of merged_df matching the currently selected checklist row."""
        row = state["selected_checklist_row"]
        merged = _filter_by_bucket(state["merged_df"], bucket_select.value or "all")
        if not row or merged.empty:
            return pd.DataFrame()
        work = _attach_system_category(merged)
        mask = (
            (work["_run_name"].astype(str) == str(row.get("run_name", "")))
            & (work["_system"].astype(str) == str(row.get("system", "")))
            & (work["_category"].astype(str) == str(row.get("category", "")))
        )
        if "yield_label" in row:
            from stages.analytics import extract_yield_num, format_yield_label

            tag_col = next(
                (c for c in ("anking_tags", "tags", "anking_tag") if c in work.columns),
                None,
            )
            if tag_col:
                y_labels = work.apply(
                    lambda r: format_yield_label(extract_yield_num(r, tag_col)),
                    axis=1,
                )
                mask = mask & (y_labels == str(row.get("yield_label", "")))
        return work[mask]

    def _collect_row_suspended_card_ids(subset: pd.DataFrame) -> list[int]:
        """Collect all suspended card IDs from a merged subset DataFrame."""
        cids: set[int] = set()
        if subset.empty or "suspended_card_ids" not in subset.columns:
            return []
        for val in subset["suspended_card_ids"]:
            if isinstance(val, (list, tuple)):
                for cid in val:
                    try:
                        cids.add(int(cid))
                    except (TypeError, ValueError):
                        continue
            elif isinstance(val, str) and val.strip():
                for part in val.split(","):
                    part = part.strip()
                    if part.isdigit():
                        cids.add(int(part))
        return sorted(cids)

    def _render_kpis(filtered_df: pd.DataFrame) -> None:
        kpi_container.clear()
        total = len(filtered_df)
        if total == 0 or "study_stage" not in filtered_df.columns:
            with kpi_container:
                kpi_card("Total Notes", f"{total:,}", "", COLOR_SECONDARY)
                kpi_card("Unsuspended", "—", "Sync Live Anki", COLOR_INFO)
                kpi_card("Studied", "—", "% of unsuspended", COLOR_PARTIAL)
                kpi_card("Mature", "—", "% of total", COLOR_COVERED)
                kpi_card("Still Suspended", "—", "% of total", COLOR_DANGER)
            return

        stages = filtered_df["study_stage"].astype(str).str.lower()
        suspended = int((stages == "suspended").sum())
        unseen = int((stages == "unseen").sum())
        young = int((stages == "young").sum())
        mature = int((stages == "mature").sum())
        unsuspended = unseen + young + mature
        studied = young + mature

        pct_unsusp = unsuspended / total * 100.0 if total else 0.0
        pct_studied = studied / unsuspended * 100.0 if unsuspended else 0.0
        pct_mature = mature / total * 100.0 if total else 0.0
        pct_susp = suspended / total * 100.0 if total else 0.0

        with kpi_container:
            kpi_card(
                "Total Notes",
                f"{total:,}",
                "Live synced" if state["is_live_synced"] else "Not yet synced",
                COLOR_SECONDARY,
            )
            kpi_card(
                "Unsuspended",
                f"{unsuspended:,}",
                f"{pct_unsusp:.1f}% of total",
                COLOR_INFO,
            )
            kpi_card(
                "Studied",
                f"{studied:,}",
                f"{pct_studied:.1f}% of unsuspended",
                COLOR_PARTIAL,
            )
            kpi_card(
                "Mature",
                f"{mature:,}",
                f"{pct_mature:.1f}% of total",
                COLOR_COVERED,
            )
            kpi_card(
                "Still Suspended",
                f"{suspended:,}",
                f"{pct_susp:.1f}% of total",
                COLOR_DANGER,
            )

    def _render_category_chart(rollup_df: pd.DataFrame) -> None:
        is_dark = bool(session.dark_mode.value) if session.dark_mode is not None else True
        if rollup_df.empty:
            cat_stage_chart.options.clear()
            cat_stage_chart.update()
            return

        grouped = (
            rollup_df.groupby("category", as_index=False)[
                ["mature", "young", "unseen", "suspended", "total"]
            ]
            .sum()
            .sort_values("total", ascending=False)
            .head(14)
            .iloc[::-1]
        )
        cat_stage_chart.options.clear()
        cat_stage_chart.options.update(
            _stage_stacked_bar_option(
                labels=[clean_label(x) for x in grouped["category"]],
                mature=grouped["mature"].astype(int).tolist(),
                young=grouped["young"].astype(int).tolist(),
                unseen=grouped["unseen"].astype(int).tolist(),
                suspended=grouped["suspended"].astype(int).tolist(),
                dark=is_dark,
            )
        )
        cat_stage_chart.update()

    def _render_checklist_grid(rollup_df: pd.DataFrame) -> None:
        checklist_state: dict[str, dict[str, str]] = state["checklist_state"]
        records: list[dict[str, Any]] = []
        for rec in rollup_df.to_dict(orient="records"):
            rname = str(rec.get("run_name", ""))
            sys_name = str(rec.get("system", ""))
            cat_name = str(rec.get("category", ""))
            key = _checklist_key(rname, sys_name, cat_name)
            manual_entry = checklist_state.get(key)
            manual_status = (
                str(manual_entry.get("status", "")).lower()
                if isinstance(manual_entry, dict)
                else None
            )
            rec["system_display"] = clean_label(sys_name)
            rec["checklist_key"] = key
            rec["status_pill"] = _derive_status_label(rec, manual_status)
            records.append(rec)

        checklist_grid.options["rowData"] = records
        checklist_grid.update()

    def _render_triage(filtered_df: pd.DataFrame) -> None:
        if filtered_df.empty:
            triage_source_counts.set_text("")
            state["triage_notes_by_path"] = {}
            triage_grid.options["rowData"] = []
            triage_grid.update()
            return

        bucket_val = bucket_select.value or "all"
        triage_buckets = (
            ("none", "partial") if bucket_val == "all" else (bucket_val,)
        )
        src = source_select.value or "B&B"
        only_susp = bool(only_suspended_switch.value)

        counts = summarize_available_sources(filtered_df, sources=SOURCE_OPTIONS)
        triage_source_counts.set_text(
            " · ".join(f"{k}: {v:,}" for k, v in counts.items())
        )

        ranked = rank_missing_resources(
            filtered_df,
            source=src,
            bucket_filter=triage_buckets,
            only_suspended=only_susp,
            top_n=50,
        )
        if ranked.empty:
            state["triage_notes_by_path"] = {}
            triage_grid.options["rowData"] = []
            triage_grid.update()
            return

        state["triage_notes_by_path"] = {
            str(r["path"]): list(r["note_ids"]) for _, r in ranked.iterrows()
        }
        view = ranked[["short_label", "card_count", "pct_of_remaining", "path"]].copy()
        triage_grid.options["rowData"] = view.to_dict(orient="records")
        triage_grid.update()

    def _render_cross_matrix() -> None:
        cross_df: pd.DataFrame = state["cross_run_df"]
        matrix_rows = _aggregate_cross_yield(cross_df)
        matrix_grid.options["rowData"] = matrix_rows
        matrix_grid.update()
        n_runs = int(cross_df["run_name"].nunique()) if not cross_df.empty else 0
        matrix_status.set_text(
            f"{len(matrix_rows)} systems across {n_runs} run(s)"
            + (" · live synced" if state["is_live_synced"] else " · local snapshot")
        )

    def _compute_combined_rollup(filtered_df: pd.DataFrame) -> pd.DataFrame:
        if filtered_df.empty:
            return pd.DataFrame()
        frames: list[pd.DataFrame] = []
        for rname, grp in filtered_df.groupby("_run_name", dropna=False):
            r = compute_category_rollup(grp, str(rname))
            if not r.empty:
                frames.append(r)
        if not frames:
            return pd.DataFrame()
        return pd.concat(frames, ignore_index=True)

    def _rerender_all() -> None:
        merged: pd.DataFrame = state["merged_df"]
        filtered = _filter_by_bucket(merged, bucket_select.value or "all")
        rollup = _compute_combined_rollup(filtered)
        _render_kpis(filtered)
        _render_category_chart(rollup)
        _render_checklist_grid(rollup)
        _render_triage(filtered)
        _render_cross_matrix()

    def _resize_charts() -> None:
        session.safe_ui(cat_stage_chart.run_chart_method, "resize")

    def _load_local_data() -> None:
        selected = run_select.value
        session.safe_ui(progress_status.set_text, "Loading local CSV...")
        try:
            raw = _load_runs_raw_df(selected)
            state["raw_df"] = raw
            state["checklist_state"] = load_checklist_state(CHECKLIST_PATH)
            if raw.empty:
                state["merged_df"] = pd.DataFrame()
                state["cross_run_df"] = compute_cross_run_matrix(RUNS_DIR)
                session.safe_ui(_rerender_all)
                session.safe_ui(
                    progress_status.set_text, "No coverage_judged.csv found."
                )
                return

            if state["cards_by_note"]:
                state["merged_df"] = merge_live_progress(raw, state["cards_by_note"])
                state["cross_run_df"] = compute_cross_run_matrix(
                    RUNS_DIR, anki_cards_by_note=state["cards_by_note"]
                )
            else:
                state["merged_df"] = merge_live_progress(raw, {})
                state["cross_run_df"] = compute_cross_run_matrix(RUNS_DIR)

            session.safe_ui(_rerender_all)
            label = "All Runs" if selected == ALL_RUNS else str(selected)
            sync_tag = "live synced" if state["is_live_synced"] else "local CSV (click Sync Live Anki)"
            session.safe_ui(
                progress_status.set_text,
                f"{label} · {len(raw):,} notes · {sync_tag}",
            )
            session.schedule_once(0.08, _resize_charts)
        except Exception as exc:
            session.safe_ui(progress_status.set_text, f"Error: {exc}")
            session.safe_ui(ui.notify, f"Failed to load progress data: {exc}", type="negative")

    async def sync_live_anki() -> None:
        raw: pd.DataFrame = state["raw_df"]
        if raw.empty:
            raw = await asyncio.to_thread(_load_runs_raw_df, run_select.value)
            state["raw_df"] = raw
        if raw.empty:
            ui.notify("No coverage_judged.csv found to sync.", type="warning")
            return

        note_ids = _extract_note_ids(raw)
        if not note_ids:
            ui.notify("No anking_note_id values found.", type="warning")
            return

        sync_btn.disable()
        session.safe_ui(
            progress_status.set_text,
            f"Syncing {len(note_ids):,} notes from AnkiConnect...",
        )
        try:
            cards_by_note = await fetch_cards_by_note_ids(note_ids)
        except Exception as exc:
            session.safe_ui(
                ui.notify,
                f"AnkiConnect sync failed: {exc}",
                type="negative",
            )
            session.safe_ui(progress_status.set_text, f"Sync failed: {exc}")
            sync_btn.enable()
            return

        sync_btn.enable()
        if not cards_by_note:
            session.safe_ui(
                ui.notify,
                "Could not fetch cards from AnkiConnect (is Anki running with AnkiConnect enabled?).",
                type="warning",
            )
            session.safe_ui(
                progress_status.set_text,
                "AnkiConnect unreachable — showing local data.",
            )
            return

        state["cards_by_note"] = {**state["cards_by_note"], **cards_by_note}
        state["is_live_synced"] = True
        state["merged_df"] = merge_live_progress(raw, state["cards_by_note"])
        state["cross_run_df"] = await asyncio.to_thread(
            compute_cross_run_matrix, RUNS_DIR, state["cards_by_note"]
        )
        session.safe_ui(_rerender_all)
        label = "All Runs" if run_select.value == ALL_RUNS else str(run_select.value)
        session.safe_ui(
            progress_status.set_text,
            f"{label} · {len(cards_by_note):,} / {len(note_ids):,} notes synced live",
        )
        session.safe_ui(
            ui.notify,
            f"Synced live Anki status for {len(cards_by_note):,} notes.",
            type="positive",
        )

    async def export_csv_bundle() -> None:
        merged: pd.DataFrame = state["merged_df"]
        if merged.empty:
            ui.notify("Nothing to export.", type="warning")
            return

        export_btn.disable()
        try:
            def _work() -> list[dict[str, Path]]:
                results: list[dict[str, Path]] = []
                for rname, grp in merged.groupby("_run_name", dropna=False):
                    rdir = RUNS_DIR / str(rname)
                    out = export_progress_bundle(
                        rdir,
                        str(rname),
                        grp,
                        history_path=HISTORY_PATH,
                    )
                    results.append(out)
                return results

            bundles = await asyncio.to_thread(_work)
            hist_rel = HISTORY_PATH.relative_to(ROOT)
            if len(bundles) == 1:
                rollup_rel = bundles[0]["rollup_csv"].relative_to(ROOT)
                msg = f"Exported {rollup_rel} & appended {hist_rel}"
            else:
                msg = f"Exported {len(bundles)} runs & appended {hist_rel}"
            session.safe_ui(ui.notify, msg, type="positive")
            session.safe_ui(progress_status.set_text, msg)
        except Exception as exc:
            session.safe_ui(ui.notify, f"Export failed: {exc}", type="negative")
        finally:
            export_btn.enable()

    def set_selected_checklist_status(new_status: str) -> None:
        row = state["selected_checklist_row"]
        if not row:
            ui.notify("Select a row in Checklist & Sweep first.", type="warning")
            return
        key = row.get("checklist_key") or _checklist_key(
            str(row.get("run_name", "")),
            str(row.get("system", "")),
            str(row.get("category", "")),
        )
        try:
            state["checklist_state"] = save_checklist_item(
                CHECKLIST_PATH, key, new_status
            )
            _rerender_all()
            ui.notify(f"Marked {key} as '{new_status}'.", type="positive")
        except Exception as exc:
            ui.notify(f"Failed to save checklist status: {exc}", type="negative")

    def copy_selected_checklist_query() -> None:
        subset = _get_selected_row_matching_df()
        if subset.empty:
            ui.notify("Select a row in Checklist & Sweep first.", type="warning")
            return
        nids = _extract_note_ids(subset)
        chunks = build_anki_browse_query(nids)
        if not chunks:
            ui.notify("No note IDs found for this row.", type="warning")
            return
        suffix = f" (chunk 1 of {len(chunks)})" if len(chunks) > 1 else ""
        copy_to_clipboard(chunks[0], f"Copied Anki browse query for {len(nids):,} notes{suffix}")

    def copy_selected_resource_query() -> None:
        row = state["selected_resource_row"]
        if not row:
            ui.notify("Select a resource row first.", type="warning")
            return
        path_key = str(row.get("path", ""))
        raw_nids = state["triage_notes_by_path"].get(path_key, [])
        nids = []
        for nid in raw_nids:
            try:
                nids.append(int(nid))
            except (TypeError, ValueError):
                continue
        chunks = build_anki_browse_query(nids)
        if not chunks:
            ui.notify("No note IDs found for this resource.", type="warning")
            return
        suffix = f" (chunk 1 of {len(chunks)})" if len(chunks) > 1 else ""
        copy_to_clipboard(
            chunks[0], f"Copied browse query for {len(nids):,} notes{suffix}"
        )

    unsuspend_dialog = ui.dialog()

    async def open_unsuspend_dialog() -> None:
        row = state["selected_checklist_row"]
        if not row:
            session.safe_ui(
                ui.notify, "Select a row in Checklist & Sweep first.", type="warning"
            )
            return
        subset = _get_selected_row_matching_df()
        if subset.empty:
            session.safe_ui(
                ui.notify, "No notes found for the selected row.", type="warning"
            )
            return

        rname = str(row.get("run_name", ""))
        cat_name = str(row.get("category", ""))
        default_tag = f"anki_match::swept::{_slugify_tag_part(rname)}::{_slugify_tag_part(cat_name)}"

        susp_cids = _collect_row_suspended_card_ids(subset)
        all_nids = _extract_note_ids(subset)
        if not susp_cids and state["is_live_synced"]:
            session.safe_ui(
                ui.notify, "No remaining suspended cards in this row.", type="info"
            )
            return

        preview = await preview_unsuspend_cards(susp_cids) if susp_cids else {
            "total_requested": 0,
            "already_unsuspended": 0,
            "to_unsuspend": 0,
            "to_unsuspend_ids": [],
            "note_ids": all_nids,
            "error": (
                "Sync Live Anki first to load exact suspended card IDs."
                if not state["is_live_synced"]
                else None
            ),
        }

        to_unsuspend_ids: list[int] = list(preview.get("to_unsuspend_ids", []))
        browse_nids: list[int] = list(preview.get("note_ids", [])) or all_nids
        preview_err = preview.get("error")

        unsuspend_dialog.clear()
        with unsuspend_dialog, ui.card().classes("w-full max-w-lg p-5"):
            ui.label("Preview & Unsuspend Remaining").classes(
                "text-base font-semibold text-zinc-900"
            )
            ui.label(
                f"{rname} · {clean_label(str(row.get('system', '')))} · {row.get('yield_label', '')} · {cat_name}"
            ).classes("text-xs text-zinc-500 mb-3")

            if preview_err:
                ui.label(f"Warning: {preview_err}").classes(
                    "text-xs text-amber-600 bg-amber-50 border border-amber-200 rounded px-3 py-2 mb-3 w-full"
                )

            with ui.row().classes("gap-4 mb-3 flex-wrap"):
                ui.label(
                    f"To unsuspend: {preview.get('to_unsuspend', 0):,} card(s)"
                ).classes("text-sm font-semibold text-zinc-800 tabular-nums")
                ui.label(
                    f"Already unsuspended: {preview.get('already_unsuspended', 0):,}"
                ).classes("text-xs text-zinc-500 tabular-nums self-center")

            batch_cap = ui.number(
                label="Optional batch cap (blank = all)",
                value=None,
                min=1,
                step=1,
            ).props("dense outlined clearable").classes("w-full mb-2")

            apply_tag_chk = ui.checkbox(
                "Add tag to unsuspended notes", value=True
            ).classes("mb-1")
            tag_input = ui.input(
                label="Tag", value=default_tag
            ).props("dense outlined").classes("w-full mb-3")

            def _copy_dialog_query() -> None:
                chunks = build_anki_browse_query(browse_nids)
                if not chunks:
                    ui.notify("No note IDs available to copy.", type="warning")
                    return
                suffix = f" (chunk 1 of {len(chunks)})" if len(chunks) > 1 else ""
                copy_to_clipboard(
                    chunks[0],
                    f"Copied browse query for {len(browse_nids):,} notes{suffix}",
                )

            async def _confirm_unsuspend() -> None:
                if not to_unsuspend_ids:
                    session.safe_ui(
                        ui.notify, "No suspended cards to unsuspend.", type="warning"
                    )
                    return
                cap_val = (
                    int(batch_cap.value)
                    if batch_cap.value is not None and int(batch_cap.value) > 0
                    else None
                )
                tag_val = (tag_input.value or "").strip() if apply_tag_chk.value else None
                res = await unsuspend_cards(
                    to_unsuspend_ids, max_batch=cap_val, tag=tag_val
                )
                if res.get("error"):
                    session.safe_ui(
                        ui.notify, f"Unsuspend error: {res['error']}", type="negative"
                    )
                    return
                session.safe_ui(
                    ui.notify,
                    f"Unsuspended {res['unsuspended_count']:,} card(s)"
                    + (f" and tagged '{res['tag_applied']}'" if res.get("tag_applied") else "")
                    + ".",
                    type="positive",
                )
                unsuspend_dialog.close()
                await sync_live_anki()

            with ui.row().classes("justify-between items-center w-full gap-2 mt-2"):
                ui.button(
                    "Copy Browse Query",
                    icon="content_copy",
                    on_click=_copy_dialog_query,
                    color="secondary",
                ).props("outline size=sm")
                with ui.row().classes("gap-2"):
                    ui.button("Cancel", on_click=unsuspend_dialog.close).props("flat size=sm")
                    confirm_btn = ui.button(
                        "Unsuspend",
                        icon="lock_open",
                        on_click=lambda: asyncio.create_task(_confirm_unsuspend()),
                        color="primary",
                    ).props("unelevated size=sm")
                    if not to_unsuspend_ids:
                        confirm_btn.disable()

        unsuspend_dialog.open()

    def _on_checklist_row_click(e: Any) -> None:
        args = getattr(e, "args", None) or {}
        data = args.get("data")
        if isinstance(data, dict):
            state["selected_checklist_row"] = data
            selected_checklist_label.set_text(
                f"Selected: {data.get('run_name', '')} · {data.get('system_display', '')} · {data.get('yield_label', '')} · {data.get('category', '')} ({data.get('suspended', 0)} suspended)"
            )

    def _on_resource_row_click(e: Any) -> None:
        args = getattr(e, "args", None) or {}
        data = args.get("data")
        if isinstance(data, dict):
            state["selected_resource_row"] = data

    def _refresh_run_options() -> None:
        current = run_select.value
        new_opts: dict[str, str] = {ALL_RUNS: "All Runs"}
        for r in list_runs():
            new_opts[r] = r
        run_select.options = new_opts
        if current not in new_opts:
            run_select.value = ALL_RUNS
        run_select.update()

    # Wire events
    checklist_grid.on("cellClicked", _on_checklist_row_click)
    triage_grid.on("cellClicked", _on_resource_row_click)
    run_select.on_value_change(lambda _: _load_local_data())
    bucket_select.on_value_change(lambda _: _rerender_all())
    source_select.on_value_change(
        lambda _: _render_triage(_filter_by_bucket(state["merged_df"], bucket_select.value or "all"))
    )
    only_suspended_switch.on_value_change(
        lambda _: _render_triage(_filter_by_bucket(state["merged_df"], bucket_select.value or "all"))
    )
    p_tabs.on_value_change(lambda _: session.schedule_once(0.08, _resize_charts))
    session.on_runs_changed.append(_refresh_run_options)

    # Initial load of local CSV data (no automatic AnkiConnect hit until user clicks Sync)
    session.schedule_once(0.25, _load_local_data)
