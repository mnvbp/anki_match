"""Tab 3: Coverage analytics, debounced filtering, numeric system sort, and export by lecture."""

from __future__ import annotations

import asyncio
from pathlib import Path

import pandas as pd
from nicegui import ui

from dashboard.components import (
    GRID_COMMON,
    clean_label,
    clean_lecture_name,
    kpi_card,
    stacked_bar_option,
    system_sort_key,
)
from dashboard.state import (
    CACHE_DIR,
    COLOR_COVERED,
    COLOR_DANGER,
    COLOR_PARTIAL,
    COLOR_PRIMARY,
    COLOR_SECONDARY,
    ROOT,
    RUNS_DIR,
    ClientSession,
    get_run_direction,
    list_runs,
    load_run_config,
)
from stages.analytics import (
    compute_coverage_stats,
    compute_lecture_stats,
    compute_yield_totals,
    load_inhouse_lectures,
)
from stages.export_by_lecture import (
    build_lecture_cards,
    export_lecture_outputs,
    sort_remaining_by_lecture,
)


def build_analytics_tab(session: ClientSession) -> dict:
    """Populate the Analytics tab panel and return control hooks for app.py."""
    runs = list_runs()
    default_run = runs[0] if runs else None
    filter_timer: dict[str, object] = {"t": None}
    load_state: dict[str, int | str | None] = {"seq": 0, "rendered_run": None}

    # --- Toolbar Band ---
    with ui.element("section").classes("w-full app-surface border-b border-zinc-200 px-4 sm:px-6 py-3"):
        with ui.row().classes("items-center justify-between gap-3 w-full flex-wrap"):
            with ui.row().classes("items-center gap-2.5 flex-wrap w-full sm:w-auto"):
                analytics_run = ui.select(
                    options=runs, value=default_run, label="Run"
                ).props("dense outlined").classes("w-full sm:w-44")
                session.run_selectors["analytics"] = analytics_run

                analytics_buckets = ui.select(
                    options={"covered": "Covered only", "covered_partial": "Covered + Partial"},
                    value="covered_partial",
                    label="Lecture Buckets",
                ).props("dense outlined").classes("w-full sm:w-44")
                analytics_filter = ui.input(
                    label="Filter System / Subject / Lecture",
                    placeholder="e.g. Cardio, Anatomy",
                ).props("dense outlined clearable").classes("w-full sm:w-64")
                ui.button(
                    "Refresh",
                    icon="refresh",
                    on_click=lambda: asyncio.create_task(load_analytics(force_recompute=True)),
                    color="primary",
                ).props("unelevated size=sm")
            analytics_status = ui.label("").classes("text-xs text-zinc-500 tabular-nums")

    with ui.element("section").classes("w-full px-4 sm:px-6 py-4"):
        # KPI Strip + Stacked Coverage Bar
        analytics_kpis = ui.element("div").classes(
            "grid grid-cols-2 sm:grid-cols-3 lg:grid-cols-5 gap-3 w-full"
        )
        coverage_bar_container = ui.element("div").classes(
            "w-full mt-3 px-4 py-3 app-surface border border-zinc-200 rounded"
        )

        # Sub-tabs
        with ui.tabs().classes("w-full mt-4 app-surface border border-zinc-200 rounded").props(
            "align=left active-color=primary indicator-color=primary dense no-caps"
        ) as a_tabs:
            atab_overview = ui.tab("Overview", icon="bar_chart")
            atab_systems = ui.tab("Systems & Subjects", icon="category")
            atab_lectures = ui.tab("Lectures", icon="menu_book")

        with ui.tab_panels(a_tabs, value=atab_overview).classes("w-full bg-transparent p-0 mt-3"):
            # ---- Sub-tab 1: Overview ----
            with ui.tab_panel(atab_overview).classes("p-0"):
                with ui.element("div").classes("grid grid-cols-1 lg:grid-cols-2 gap-3 w-full"):
                    with ui.element("div").classes("p-4 app-surface border border-zinc-200 rounded"):
                        ui.label("Coverage by Yield (1–5)").classes("text-sm font-semibold text-zinc-900 mb-2")
                        yield_chart = ui.echart({}).classes("w-full h-64")

                    with ui.element("div").classes("p-4 app-surface border border-zinc-200 rounded"):
                        ui.label("Coverage by Category").classes("text-sm font-semibold text-zinc-900 mb-2")
                        cat_chart = ui.echart({}).classes("w-full h-64")

                with ui.element("div").classes("p-4 app-surface border border-zinc-200 rounded mt-3 w-full"):
                    ui.label("Coverage by First Aid System").classes("text-sm font-semibold text-zinc-900 mb-2")
                    sys_chart = ui.echart({}).classes("w-full h-72")

                with ui.element("div").classes("p-4 app-surface border border-zinc-200 rounded mt-3 w-full"):
                    ui.label("Yield Breakdown (Run vs. AnKing Deck)").classes(
                        "text-sm font-semibold text-zinc-900 mb-2"
                    )
                    yield_grid = ui.aggrid(
                        {
                            **GRID_COMMON,
                            "domLayout": "autoHeight",
                            "columnDefs": [
                                {"field": "yield", "headerName": "Yield", "flex": 1.1, "minWidth": 100},
                                {"field": "covered", "headerName": "Covered", "flex": 1},
                                {"field": "partial", "headerName": "Partial", "flex": 1},
                                {"field": "none", "headerName": "None", "flex": 1},
                                {"field": "run_total", "headerName": "Run Total", "flex": 1},
                                {"field": "deck_total", "headerName": "Deck Total", "flex": 1},
                                {"field": "pct_covered", "headerName": "% Covered", "flex": 1.1},
                                {"field": "pct_cov_plus_part", "headerName": "% Cov+Part", "flex": 1.1},
                                {"field": "pct_of_deck", "headerName": "% of Deck", "flex": 1.1},
                            ],
                            "rowClassRules": {
                                "font-bold bg-zinc-100": "data.yield === 'Total'",
                            },
                            "rowData": [],
                        }
                    ).classes("w-full")

            # ---- Sub-tab 2: Systems & Subjects ----
            with ui.tab_panel(atab_systems).classes("p-0"):
                with ui.element("div").classes("grid grid-cols-1 lg:grid-cols-2 gap-3 w-full"):
                    with ui.element("div").classes("p-4 app-surface border border-zinc-200 rounded"):
                        ui.label("First Aid System Summary").classes("text-sm font-semibold text-zinc-900 mb-2")
                        sys_grid = ui.aggrid(
                            {
                                **GRID_COMMON,
                                "columnDefs": [
                                    {"field": "block", "headerName": "System", "flex": 2, "minWidth": 150},
                                    {"field": "covered", "headerName": "Cov", "flex": 0.8},
                                    {"field": "partial", "headerName": "Part", "flex": 0.8},
                                    {"field": "none", "headerName": "None", "flex": 0.8},
                                    {"field": "total_hy", "headerName": "Total", "flex": 0.8},
                                    {"field": "pct_covered", "headerName": "% Cov", "flex": 0.9},
                                    {"field": "pct_cov_plus_part", "headerName": "% C+P", "flex": 0.9},
                                ],
                                "rowData": [],
                            }
                        ).classes("w-full h-80")

                    with ui.element("div").classes("p-4 app-surface border border-zinc-200 rounded"):
                        ui.label("Category Summary").classes("text-sm font-semibold text-zinc-900 mb-2")
                        cat_grid = ui.aggrid(
                            {
                                **GRID_COMMON,
                                "columnDefs": [
                                    {"field": "category", "headerName": "Category", "flex": 2, "minWidth": 150},
                                    {"field": "covered", "headerName": "Cov", "flex": 0.8},
                                    {"field": "partial", "headerName": "Part", "flex": 0.8},
                                    {"field": "none", "headerName": "None", "flex": 0.8},
                                    {"field": "total", "headerName": "Total", "flex": 0.8},
                                    {"field": "pct_covered", "headerName": "% Cov", "flex": 0.9},
                                    {"field": "pct_cov_plus_part", "headerName": "% C+P", "flex": 0.9},
                                ],
                                "rowData": [],
                            }
                        ).classes("w-full h-80")

                with ui.element("div").classes("p-4 app-surface border border-zinc-200 rounded mt-3 w-full"):
                    ui.label("System × Subject").classes("text-sm font-semibold text-zinc-900 mb-2")
                    subj_grid = ui.aggrid(
                        {
                            **GRID_COMMON,
                            "columnDefs": [
                                {"field": "block", "headerName": "System", "flex": 1.6, "minWidth": 150},
                                {"field": "subject", "headerName": "Subject", "flex": 1.8, "minWidth": 150},
                                {"field": "covered", "headerName": "Covered", "flex": 0.8},
                                {"field": "partial", "headerName": "Partial", "flex": 0.8},
                                {"field": "none", "headerName": "None", "flex": 0.8},
                                {"field": "total_hy", "headerName": "Total", "flex": 0.8},
                                {"field": "pct_covered", "headerName": "% Covered", "flex": 0.9},
                                {"field": "pct_cov_plus_part", "headerName": "% Cov+Part", "flex": 1.0},
                            ],
                            "rowData": [],
                        }
                    ).classes("w-full h-80")

                with ui.element("div").classes("p-4 app-surface border border-zinc-200 rounded mt-3 w-full"):
                    ui.label("System × Yield").classes("text-sm font-semibold text-zinc-900 mb-2")
                    sys_yield_grid = ui.aggrid(
                        {
                            **GRID_COMMON,
                            "columnDefs": [
                                {"field": "block", "headerName": "System", "flex": 2, "minWidth": 150},
                                {"field": "yield", "headerName": "Yield", "flex": 1},
                                {"field": "covered", "headerName": "Covered", "flex": 0.9},
                                {"field": "partial", "headerName": "Partial", "flex": 0.9},
                                {"field": "none", "headerName": "None", "flex": 0.9},
                                {"field": "total_hy", "headerName": "Total", "flex": 0.9},
                                {"field": "pct_covered", "headerName": "% Covered", "flex": 1},
                            ],
                            "rowData": [],
                        }
                    ).classes("w-full h-80")

                with ui.element("div").classes("p-4 app-surface border border-zinc-200 rounded mt-3 w-full"):
                    ui.label("System × Subject × Yield").classes("text-sm font-semibold text-zinc-900 mb-2")
                    subj_yield_grid = ui.aggrid(
                        {
                            **GRID_COMMON,
                            "columnDefs": [
                                {"field": "block", "headerName": "System", "flex": 1.6, "minWidth": 150},
                                {"field": "subject", "headerName": "Subject", "flex": 1.6, "minWidth": 150},
                                {"field": "yield", "headerName": "Yield", "flex": 0.9},
                                {"field": "covered", "headerName": "Covered", "flex": 0.8},
                                {"field": "partial", "headerName": "Partial", "flex": 0.8},
                                {"field": "none", "headerName": "None", "flex": 0.8},
                                {"field": "total_hy", "headerName": "Total", "flex": 0.8},
                                {"field": "pct_covered", "headerName": "% Covered", "flex": 0.9},
                            ],
                            "rowData": [],
                        }
                    ).classes("w-full h-80")

            # ---- Sub-tab 3: Lectures ----
            with ui.tab_panel(atab_lectures).classes("p-0"):
                with ui.element("div").classes("p-4 app-surface border border-zinc-200 rounded mb-3 w-full"):
                    ui.label("Export by Lecture").classes("text-sm font-semibold text-zinc-900 mb-3")
                    with ui.row().classes("items-center gap-2.5 flex-wrap w-full"):
                        export_policy_select = ui.select(
                            options={
                                "allow_overlap": "Allow Overlap (per lecture)",
                                "best_match": "Best Match Only (global)",
                            },
                            value="allow_overlap",
                            label="Overlap Policy",
                        ).props("dense outlined").classes("w-full sm:w-56")
                        export_min_score = ui.number(
                            label="Min Score", value=0.0, min=0.0, max=1.0, step=0.01
                        ).props("dense outlined").classes("w-28")
                        export_lecture_filter = ui.input(
                            label="Lecture Filter",
                            placeholder="substring match",
                        ).props("dense outlined clearable").classes("w-full sm:w-52")
                        export_subject_input = ui.input(
                            label="Subject (Remaining)",
                            placeholder="e.g. Anatomy (blank = all)",
                        ).props("dense outlined clearable").classes("w-full sm:w-56")
                    with ui.row().classes("items-center gap-2.5 flex-wrap w-full mt-2.5"):
                        ui.button(
                            "Sort by Lecture",
                            icon="folder_copy",
                            on_click=lambda: asyncio.create_task(run_export_by_lecture()),
                            color="primary",
                        ).props("unelevated size=sm")
                        ui.button(
                            "Sort Remaining (None)",
                            icon="auto_awesome",
                            on_click=lambda: asyncio.create_task(run_sort_remaining()),
                            color="secondary",
                        ).props("outline size=sm").tooltip("Sort unmatched 'none' cards via reranked_long.csv emb_sim")
                        export_lecture_status = ui.label("").classes("text-xs text-zinc-600")

                    remaining_grid_wrap = ui.column().classes("w-full mt-3 hidden")
                    with remaining_grid_wrap:
                        remaining_grid_label = ui.label("Sorted Remaining (None) Cards").classes(
                            "text-xs font-semibold text-zinc-700"
                        )
                        remaining_grid = ui.aggrid(
                            {
                                **GRID_COMMON,
                                "columnDefs": [
                                    {"field": "lecture_short", "headerName": "Matched Lecture", "flex": 2.0, "minWidth": 200},
                                    {"field": "emb_sim", "headerName": "Emb Sim", "flex": 0.7, "minWidth": 90},
                                    {"field": "rerank_score", "headerName": "Rerank", "flex": 0.7, "minWidth": 90},
                                    {"field": "anking", "headerName": "AnKing Card", "flex": 2.5, "minWidth": 220},
                                    {"field": "inhouse", "headerName": "Closest In-House Card", "flex": 2.5, "minWidth": 220},
                                ],
                                "rowData": [],
                            }
                        ).classes("w-full h-72")

                with ui.element("div").classes("p-4 app-surface border border-zinc-200 rounded w-full"):
                    ui.label("Top Matched Lectures").classes("text-sm font-semibold text-zinc-900 mb-2")
                    lecture_chart = ui.echart({}).classes("w-full h-80")

                with ui.element("div").classes("p-4 app-surface border border-zinc-200 rounded mt-3 w-full"):
                    ui.label("Per-Lecture Summary").classes("text-sm font-semibold text-zinc-900 mb-2")
                    lecture_grid = ui.aggrid(
                        {
                            **GRID_COMMON,
                            "columnDefs": [
                                {"field": "lecture_short", "headerName": "Lecture", "flex": 2.4, "minWidth": 200},
                                {"field": "total_inhouse", "headerName": "Deck Notes", "flex": 0.9},
                                {"field": "matched_inhouse", "headerName": "IH Matched", "flex": 0.9},
                                {"field": "matched_anking", "headerName": "AK Matched", "flex": 0.9},
                                {"field": "covered_anking", "headerName": "Covered", "flex": 0.8},
                                {"field": "partial_anking", "headerName": "Partial", "flex": 0.8},
                                {"field": "top_system", "headerName": "Top System", "flex": 1.4, "minWidth": 120},
                                {"field": "top_subject", "headerName": "Best System::Subject", "flex": 1.8, "minWidth": 160},
                                {"field": "top_subject_pct", "headerName": "Top %", "flex": 0.8},
                                {"field": "top_3_subjects", "headerName": "Top 3 Subjects", "flex": 2.2, "minWidth": 180},
                            ],
                            "rowData": [],
                        }
                    ).classes("w-full h-80")

                with ui.element("div").classes("p-4 app-surface border border-zinc-200 rounded mt-3 w-full"):
                    ui.label("Lecture × System × Subject Detail").classes(
                        "text-sm font-semibold text-zinc-900 mb-2"
                    )
                    lecture_detail_grid = ui.aggrid(
                        {
                            **GRID_COMMON,
                            "columnDefs": [
                                {"field": "lecture_short", "headerName": "Lecture", "flex": 2.4, "minWidth": 200},
                                {"field": "block", "headerName": "System", "flex": 1.5, "minWidth": 130},
                                {"field": "subject", "headerName": "Subject", "flex": 1.5, "minWidth": 130},
                                {"field": "anking_notes", "headerName": "AK Matched", "flex": 0.9},
                                {"field": "inhouse_notes", "headerName": "IH Matched", "flex": 0.9},
                                {"field": "pct_of_lecture", "headerName": "% of Lecture", "flex": 1.0},
                            ],
                            "rowData": [],
                        }
                    ).classes("w-full h-80")

    def _resolve_inhouse_apkg(rname: str) -> Path:
        cfg = load_run_config(rname)
        return ROOT / cfg["inhouse_apkg"]

    def _compute_all(rname: str, buckets: tuple[str, ...]) -> dict:
        rdir = RUNS_DIR / rname
        src = rdir / "coverage_judged.csv"
        if not src.exists():
            raise FileNotFoundError(f"Missing {src}")

        df = pd.read_csv(src)
        cov_stats = compute_coverage_stats(df)
        yield_totals = compute_yield_totals(df, CACHE_DIR / "anking_notes.csv")

        apkg = _resolve_inhouse_apkg(rname)
        lectures_df = load_inhouse_lectures(apkg, CACHE_DIR)
        lec_summary, lec_detail = compute_lecture_stats(df, lectures_df, buckets=buckets)

        return {
            "src_name": src.name,
            "total": len(df),
            "covered": int((df["bucket"] == "covered").sum()),
            "partial": int((df["bucket"] == "partial").sum()),
            "none": int((df["bucket"] == "none").sum()),
            "cov_stats": cov_stats,
            "yield_totals": yield_totals,
            "lec_summary": lec_summary,
            "lec_detail": lec_detail,
        }

    def _filter_df(frame: pd.DataFrame, q: str, cols: list[str]) -> pd.DataFrame:
        if frame.empty:
            return pd.DataFrame()
        out = frame.reset_index()
        if q:
            mask = pd.Series(False, index=out.index)
            for c in cols:
                if c in out.columns:
                    mask |= out[c].astype(str).str.contains(q, case=False, na=False)
            out = out[mask]
        return out

    def _resize_analytics_charts() -> None:
        for chart in (yield_chart, cat_chart, sys_chart, lecture_chart):
            session.safe_ui(chart.run_chart_method, "resize")

    async def run_export_by_lecture() -> None:
        rname = analytics_run.value
        if not rname:
            ui.notify("Select a run directory first.", type="warning")
            return
        buckets = ("covered",) if analytics_buckets.value == "covered" else ("covered", "partial")
        policy_val = export_policy_select.value
        min_score_val = float(export_min_score.value or 0.0)
        lec_filter_val = (export_lecture_filter.value or "").strip() or None
        export_lecture_status.set_text("Exporting by lecture...")

        def _work():
            rdir = RUNS_DIR / rname
            src = rdir / "coverage_judged.csv"
            if not src.exists():
                raise FileNotFoundError(f"Missing {src}")
            cfg = load_run_config(rname)
            mc = cfg["match"]
            ec = cfg["export"]
            apkg = _resolve_inhouse_apkg(rname)
            df = pd.read_csv(src)
            lectures_df = load_inhouse_lectures(apkg, CACHE_DIR)
            lecture_cards = build_lecture_cards(
                df,
                lectures_df,
                buckets=buckets,
                policy=policy_val,
                min_score=min_score_val,
                lecture_filter=lec_filter_val,
            )
            out_dir = rdir / "by_lecture"
            export_lecture_outputs(
                lecture_cards,
                out_dir,
                tag_prefix=str(mc["tag_prefix"]),
                tag_depth=int(mc["tag_depth"]),
                batch_size=int(ec["batch_size"]),
            )
            n_lec = int(lecture_cards["lecture_name"].nunique()) if not lecture_cards.empty else 0
            return (len(lecture_cards), n_lec, out_dir)

        try:
            n_cards, n_lec, out_dir = await asyncio.to_thread(_work)
        except Exception as e:
            export_lecture_status.set_text(str(e))
            ui.notify(str(e), type="negative")
            return
        msg = f"Exported {n_cards:,} cards across {n_lec} lectures → {out_dir.relative_to(ROOT)}"
        export_lecture_status.set_text(msg)
        ui.notify(msg, type="positive")

    async def run_sort_remaining() -> None:
        rname = analytics_run.value
        if not rname:
            ui.notify("Select a run directory first.", type="warning")
            return
        subject_q = (export_subject_input.value or "").strip() or None
        export_lecture_status.set_text("Sorting remaining 'none' cards...")

        def _work():
            rdir = RUNS_DIR / rname
            src = rdir / "coverage_judged.csv"
            rl_path = rdir / "reranked_long.csv"
            if not src.exists():
                raise FileNotFoundError(f"Missing {src}")
            if not rl_path.exists():
                raise FileNotFoundError(f"Missing {rl_path}")
            cfg = load_run_config(rname)
            ec = cfg["export"]
            apkg = _resolve_inhouse_apkg(rname)
            cov_df = pd.read_csv(src)
            rl_df = pd.read_csv(rl_path)
            lectures_df = load_inhouse_lectures(apkg, CACHE_DIR)
            out_dir = rdir / "by_lecture" / "remaining"
            if subject_q:
                slug = "".join(ch if ch.isalnum() else "_" for ch in subject_q.lower()).strip("_")
                out_dir = out_dir / slug
            res_df, _ = sort_remaining_by_lecture(
                cov_df,
                rl_df,
                lectures_df,
                subject_filter=subject_q,
                out_dir=out_dir,
                batch_size=int(ec["batch_size"]),
            )
            return (res_df, out_dir)

        try:
            res_df, out_dir = await asyncio.to_thread(_work)
        except Exception as e:
            export_lecture_status.set_text(str(e))
            ui.notify(str(e), type="negative")
            return
        n_cards = len(res_df)
        n_lec = int(res_df["lecture_name"].nunique()) if not res_df.empty else 0
        scope = f" for '{subject_q}'" if subject_q else ""
        msg = f"Sorted {n_cards:,} cards{scope} across {n_lec} lectures → {out_dir.relative_to(ROOT)}"
        export_lecture_status.set_text(msg)
        ui.notify(msg, type="positive")

        def _render_remaining() -> None:
            remaining_grid_wrap.classes(remove="hidden")
            remaining_grid_label.set_text(
                f"Sorted Remaining (None) Cards{scope} — {n_cards:,} across {n_lec} lectures"
            )
            if res_df.empty:
                remaining_grid.options["rowData"] = []
            else:
                view = res_df.copy()
                view["lecture_short"] = view["lecture_name"].map(clean_lecture_name)
                if "emb_sim" in view.columns:
                    view["emb_sim"] = view["emb_sim"].round(4)
                if "rerank_score" in view.columns:
                    view["rerank_score"] = view["rerank_score"].round(4)
                remaining_grid.options["rowData"] = view.fillna("").to_dict(orient="records")
            remaining_grid.update()

        session.safe_ui(_render_remaining)

    def _render_analytics_data(rname: str, buckets: tuple[str, ...], res: dict) -> None:
        q = (analytics_filter.value or "").strip()
        total = res["total"] or 1
        cov, part, none_cnt = res["covered"], res["partial"], res["none"]
        cov_pct = cov / total * 100
        part_pct = part / total * 100
        none_pct = none_cnt / total * 100
        lec_sum = res["lec_summary"]

        direction = get_run_direction(rname)
        is_ih2ak = direction == "inhouse_to_anking"
        total_label = "Total In-House" if is_ih2ak else "Total AnKing"
        analytics_kpis.clear()
        with analytics_kpis:
            kpi_card(total_label, f"{res['total']:,}", res["src_name"], COLOR_SECONDARY)
            kpi_card("Covered", f"{cov:,}", f"{cov_pct:.1f}% of run", COLOR_COVERED)
            kpi_card("Partial", f"{part:,}", f"{part_pct:.1f}% of run", COLOR_PARTIAL)
            kpi_card("Not Covered", f"{none_cnt:,}", f"{none_pct:.1f}% of run", COLOR_DANGER)
            kpi_card("Lectures Matched", f"{len(lec_sum):,}", ", ".join(buckets), COLOR_PRIMARY)

        is_dark = bool(session.dark_mode.value) if session.dark_mode is not None else True
        cov_bar_color = "#22c55e" if is_dark else COLOR_COVERED
        part_bar_color = "#f59e0b" if is_dark else COLOR_PARTIAL

        coverage_bar_container.clear()
        with coverage_bar_container:
            with ui.row().classes("items-center justify-between w-full mb-1.5 flex-wrap gap-1"):
                ui.label("Overall Run Coverage").classes("text-xs font-semibold text-zinc-800")
                ui.label(
                    f"{cov_pct + part_pct:.1f}% covered or partial ({cov + part:,} / {res['total']:,})"
                ).classes("text-xs text-zinc-500 tabular-nums")
            with ui.element("div").classes("w-full h-3 rounded overflow-hidden flex bg-zinc-200"):
                if cov_pct > 0:
                    ui.element("div").style(f"width: {cov_pct:.2f}%; background-color: {cov_bar_color};").classes("h-full")
                if part_pct > 0:
                    ui.element("div").style(f"width: {part_pct:.2f}%; background-color: {part_bar_color};").classes("h-full")

        cs = res["cov_stats"]
        yt = res["yield_totals"]
        yt_plot = yt[(yt["yield"] != "Total") & (yt["run_total"] > 0)]
        yield_chart.options.clear()
        yield_chart.options.update(
            stacked_bar_option(
                labels=yt_plot["yield"].tolist(),
                covered=yt_plot["covered"].astype(int).tolist(),
                partial=yt_plot["partial"].astype(int).tolist(),
                none_cnt=yt_plot["none"].astype(int).tolist(),
                horizontal=False,
                dark=is_dark,
            )
        )
        yield_chart.update()

        yield_grid.options["rowData"] = yt.where(pd.notna(yt), None).to_dict(orient="records")
        yield_grid.update()

        cat_df = _filter_df(cs["category"], q, ["category"])
        cat_top = cat_df.head(12).iloc[::-1] if not cat_df.empty else cat_df
        cat_chart.options.clear()
        cat_chart.options.update(
            stacked_bar_option(
                labels=[clean_label(x) for x in cat_top["category"]] if not cat_top.empty else [],
                covered=cat_top["covered"].astype(int).tolist() if not cat_top.empty else [],
                partial=cat_top["partial"].astype(int).tolist() if not cat_top.empty else [],
                none_cnt=cat_top["none"].astype(int).tolist() if not cat_top.empty else [],
                horizontal=True,
                dark=is_dark,
            )
        )
        cat_chart.update()
        cat_grid.options["rowData"] = cat_df.fillna("").to_dict(orient="records") if not cat_df.empty else []
        cat_grid.update()

        sys_df = _filter_df(cs["block"], q, ["block"])
        if not sys_df.empty:
            sys_df = (
                sys_df.assign(_sort_key=sys_df["block"].map(system_sort_key))
                .sort_values("_sort_key")
                .drop(columns=["_sort_key"])
            )
        # Reverse order so 01 appears at the top of the horizontal ECharts bar chart
        sys_plot = sys_df.iloc[::-1] if not sys_df.empty else sys_df
        sys_chart.options.clear()
        sys_chart.options.update(
            stacked_bar_option(
                labels=[clean_label(x) for x in sys_plot["block"]] if not sys_plot.empty else [],
                covered=sys_plot["covered"].astype(int).tolist() if not sys_plot.empty else [],
                partial=sys_plot["partial"].astype(int).tolist() if not sys_plot.empty else [],
                none_cnt=sys_plot["none"].astype(int).tolist() if not sys_plot.empty else [],
                horizontal=True,
                dark=is_dark,
            )
        )
        sys_chart.update()
        sys_grid.options["rowData"] = sys_df.fillna("").to_dict(orient="records") if not sys_df.empty else []
        sys_grid.update()

        sys_yield_df = _filter_df(cs["block_yield"], q, ["block", "yield"])
        sys_yield_grid.options["rowData"] = (
            sys_yield_df.fillna("").to_dict(orient="records") if not sys_yield_df.empty else []
        )
        sys_yield_grid.update()

        subj_yield_df = _filter_df(cs["subject_yield"], q, ["block", "subject", "yield"])
        subj_yield_grid.options["rowData"] = (
            subj_yield_df.fillna("").to_dict(orient="records") if not subj_yield_df.empty else []
        )
        subj_yield_grid.update()

        subj_df = _filter_df(cs["subject"], q, ["block", "subject"])
        subj_grid.options["rowData"] = subj_df.fillna("").to_dict(orient="records") if not subj_df.empty else []
        subj_grid.update()

        lec_df = _filter_df(
            lec_sum.set_index("lecture_name") if not lec_sum.empty else lec_sum,
            q,
            ["lecture_name", "top_system", "top_subject", "top_3_subjects"],
        )
        if not lec_df.empty:
            lec_df["lecture_short"] = lec_df["lecture_name"].map(clean_lecture_name)
        lec_top = lec_df.head(15).iloc[::-1] if not lec_df.empty else lec_df
        lecture_chart.options.clear()
        lecture_chart.options.update(
            stacked_bar_option(
                labels=[x.split("::")[-1] for x in lec_top["lecture_short"]] if not lec_top.empty else [],
                covered=lec_top["covered_anking"].astype(int).tolist() if not lec_top.empty else [],
                partial=lec_top["partial_anking"].astype(int).tolist() if not lec_top.empty else [],
                none_cnt=[0] * len(lec_top) if not lec_top.empty else [],
                horizontal=True,
                dark=is_dark,
            )
        )
        lecture_chart.update()
        lecture_grid.options["rowData"] = lec_df.fillna("").to_dict(orient="records") if not lec_df.empty else []
        lecture_grid.update()

        ld = res["lec_detail"]
        ld_df = _filter_df(
            ld.set_index("lecture_name") if not ld.empty else ld,
            q,
            ["lecture_name", "block", "subject"],
        )
        if not ld_df.empty:
            ld_df["lecture_short"] = ld_df["lecture_name"].map(clean_lecture_name)
        lecture_detail_grid.options["rowData"] = (
            ld_df.fillna("").to_dict(orient="records") if not ld_df.empty else []
        )
        lecture_detail_grid.update()

        dir_lbl = "IH → AK" if is_ih2ak else "AK → IH"
        analytics_status.set_text(f"{rname} · {dir_lbl} · {res['src_name']}")
        session.schedule_once(0.08, _resize_analytics_charts)

    def _clear_analytics_view(message: str) -> None:
        """Clear KPIs, charts, and tables so stale data from a previous run never lingers."""
        analytics_kpis.clear()
        coverage_bar_container.clear()
        for chart in (yield_chart, cat_chart, sys_chart, lecture_chart):
            chart.options.clear()
            chart.update()
        for grid in (
            yield_grid,
            cat_grid,
            sys_grid,
            sys_yield_grid,
            subj_yield_grid,
            subj_grid,
            lecture_grid,
            lecture_detail_grid,
            remaining_grid,
        ):
            grid.options["rowData"] = []
            grid.update()
        remaining_grid_wrap.classes(add="hidden")
        export_lecture_status.set_text("")
        analytics_status.set_text(message)
        load_state["rendered_run"] = None

    async def load_analytics(force_recompute: bool = False, run_override: str | None = None) -> None:
        rname = run_override if run_override is not None else analytics_run.value
        if not rname:
            session.safe_ui(_clear_analytics_view, "Select a run.")
            return
        load_state["seq"] = int(load_state["seq"] or 0) + 1
        seq = load_state["seq"]
        if load_state["rendered_run"] != rname:
            session.safe_ui(remaining_grid_wrap.classes, add="hidden")
            session.safe_ui(export_lecture_status.set_text, "")
            session.safe_ui(setattr, remaining_grid, "options", {**remaining_grid.options, "rowData": []})
            session.safe_ui(remaining_grid.update)

        buckets = ("covered",) if analytics_buckets.value == "covered" else ("covered", "partial")
        cache_key = (rname, buckets)
        if not force_recompute and cache_key in session.analytics_cache:
            load_state["rendered_run"] = rname
            session.analytics_loaded_once = True
            session.safe_ui(_render_analytics_data, rname, buckets, session.analytics_cache[cache_key])
            return

        session.safe_ui(analytics_status.set_text, f"Computing {rname}...")
        try:
            res = await asyncio.to_thread(_compute_all, rname, buckets)
        except Exception as e:
            if seq != load_state["seq"]:
                return
            session.safe_ui(_clear_analytics_view, f"Error ({rname}): {e}")
            session.safe_ui(ui.notify, f"Analytics failed for {rname}: {e}", type="negative")
            return

        if seq != load_state["seq"]:
            return
        session.analytics_cache[cache_key] = res
        session.analytics_loaded_once = True
        load_state["rendered_run"] = rname
        session.safe_ui(_render_analytics_data, rname, buckets, res)

    def rerender_from_cache() -> None:
        if not session.analytics_loaded_once or not analytics_run.value:
            return
        buckets = ("covered",) if analytics_buckets.value == "covered" else ("covered", "partial")
        cache_key = (analytics_run.value, buckets)
        if cache_key in session.analytics_cache:
            load_state["rendered_run"] = analytics_run.value
            session.safe_ui(_render_analytics_data, analytics_run.value, buckets, session.analytics_cache[cache_key])

    def _debounced_filter(_e) -> None:
        if not session.analytics_loaded_once:
            return
        if filter_timer["t"] is not None:
            session.cancel_timer(filter_timer["t"])
        filter_timer["t"] = session.schedule_once(0.25, rerender_from_cache)

    def _on_analytics_run_change(e) -> None:
        triggered_by_sync = session.syncing_run
        session.sync_run_selectors("analytics", e.value)
        if not triggered_by_sync or session.analytics_loaded_once:
            asyncio.create_task(load_analytics(run_override=e.value))

    analytics_run.on_value_change(_on_analytics_run_change)
    analytics_buckets.on_value_change(
        lambda _: asyncio.create_task(load_analytics())
    )
    analytics_filter.on_value_change(_debounced_filter)
    a_tabs.on_value_change(lambda _: session.schedule_once(0.08, _resize_analytics_charts))
    session.on_analytics_rerender = rerender_from_cache

    return {
        "load_analytics": load_analytics,
        "resize_charts": _resize_analytics_charts,
    }
