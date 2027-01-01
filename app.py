"""NiceGUI web dashboard for running pipeline stages, exploring matches, and syncing with AnkiConnect."""

from __future__ import annotations

import asyncio

from nicegui import ui

from dashboard.components import THEME_CSS, set_status_dot, status_dot
from dashboard.state import (
    ANKI_URL,
    COLOR_COVERED,
    COLOR_DANGER,
    COLOR_INFO,
    COLOR_INK,
    COLOR_PARTIAL,
    COLOR_PRIMARY,
    COLOR_SECONDARY,
    OLLAMA_URL,
    ClientSession,
    check_url_async,
)
from dashboard.tabs.analytics import build_analytics_tab
from dashboard.tabs.ankiconnect import build_ankiconnect_tab
from dashboard.tabs.explorer import build_explorer_tab
from dashboard.tabs.pipeline import build_pipeline_tab
from dashboard.tabs.progress import build_progress_tab


@ui.page("/")
def index() -> None:
    """Render the main four-tab NiceGUI control panel."""
    ui.page_title("Anki Match")
    ui.colors(
        primary=COLOR_PRIMARY,
        secondary=COLOR_SECONDARY,
        positive=COLOR_COVERED,
        warning=COLOR_PARTIAL,
        negative=COLOR_DANGER,
        info=COLOR_INFO,
        dark=COLOR_INK,
    )
    ui.add_head_html(THEME_CSS)

    session = ClientSession()
    session.attach_disconnect()
    session.dark_mode = ui.dark_mode(value=True)

    # --- Header & Service Status ---
    with ui.header().classes(
        "items-center justify-between bg-zinc-900 text-zinc-100 px-4 sm:px-6 h-12 border-b border-zinc-800"
    ):
        with ui.row().classes("items-center gap-2.5 min-w-0"):
            ui.icon("layers", size="20px").classes("text-teal-400 shrink-0")
            ui.label("Anki Match").classes("text-sm sm:text-base font-semibold truncate")

        with ui.row().classes("items-center gap-2 flex-nowrap"):
            job_pill = ui.element("div").classes(
                "hidden items-center gap-1.5 px-2.5 py-0.5 rounded bg-teal-900 border border-teal-700 text-xs text-teal-100 max-w-60"
            )
            with job_pill:
                ui.spinner("dots", size="14px", color="white").classes("shrink-0")
                job_pill_label = ui.label("Running...").classes("text-xs truncate")
                header_stop_btn = ui.button(icon="stop", on_click=session.stop_cmd).props(
                    "flat dense round size=xs color=white"
                ).tooltip("Stop running job")

            _, ollama_dot, ollama_txt = status_dot("Ollama", "checking", f"Ollama API ({OLLAMA_URL})")
            _, anki_dot, anki_txt = status_dot("Anki", "checking", f"AnkiConnect ({ANKI_URL})")

            async def refresh_status() -> None:
                ok_ollama, ok_anki = await asyncio.gather(
                    check_url_async(OLLAMA_URL),
                    check_url_async(ANKI_URL),
                )
                session.safe_ui(set_status_dot, ollama_dot, ollama_txt, "Ollama", ok_ollama)
                session.safe_ui(set_status_dot, anki_dot, anki_txt, "Anki", ok_anki)

            def _toggle_theme() -> None:
                is_dark = not bool(session.dark_mode.value)
                session.dark_mode.set_value(is_dark)
                theme_btn.props(f"icon={'light_mode' if is_dark else 'dark_mode'}")
                theme_btn.tooltip("Switch to light theme" if is_dark else "Switch to dark theme")
                if session.on_analytics_rerender:
                    session.on_analytics_rerender()

            theme_btn = ui.button(icon="light_mode", on_click=_toggle_theme).props(
                "flat round dense color=white size=sm"
            ).tooltip("Switch to light theme")

            ui.button(icon="refresh", on_click=refresh_status).props(
                "flat round dense color=white size=sm"
            ).tooltip("Check Ollama & AnkiConnect status")

    session.job_pill = job_pill
    session.job_pill_label = job_pill_label
    session.header_stop_btn = header_stop_btn

    # --- Main Navigation Tabs ---
    with ui.element("div").classes("w-full app-surface border-b border-zinc-200 px-2 sm:px-6"):
        with ui.tabs().classes("w-full max-w-screen-2xl mx-auto").props(
            "align=left active-color=primary indicator-color=primary dense no-caps"
        ) as tabs:
            tab_pipe = ui.tab("Pipeline", icon="play_arrow")
            tab_explore = ui.tab("Explorer", icon="table_chart")
            tab_analytics = ui.tab("Analytics", icon="analytics")
            tab_progress = ui.tab("Progress", icon="checklist")
            tab_anki = ui.tab("AnkiConnect", icon="sync")

    with ui.tab_panels(tabs, value=tab_pipe).classes(
        "w-full max-w-screen-2xl mx-auto bg-transparent p-0"
    ):
        with ui.tab_panel(tab_pipe).classes("p-0"):
            build_pipeline_tab(session)

        with ui.tab_panel(tab_explore).classes("p-0"):
            load_run_data = build_explorer_tab(session)

        with ui.tab_panel(tab_analytics).classes("p-0"):
            analytics_hooks = build_analytics_tab(session)

        with ui.tab_panel(tab_progress).classes("p-0"):
            build_progress_tab(session)

        with ui.tab_panel(tab_anki).classes("p-0"):
            build_ankiconnect_tab(session)

    # Lazy-load Analytics on first visit to prevent 0x0 ECharts inside hidden tab
    def _on_main_tab_change(e) -> None:
        if e.value in (tab_analytics, tab_analytics._props["name"]):
            if not session.analytics_loaded_once:
                asyncio.create_task(analytics_hooks["load_analytics"]())
            else:
                session.schedule_once(0.08, analytics_hooks["resize_charts"])

    tabs.on_value_change(_on_main_tab_change)

    # --- Shared Live Log Panel ---
    with ui.element("div").classes("w-full max-w-screen-2xl mx-auto px-4 sm:px-6 pb-4 pt-2"):
        with ui.expansion("Live Output", icon="terminal", value=False).classes(
            "w-full app-surface border border-zinc-200 rounded"
        ) as log_expansion:
            def clear_log() -> None:
                log_box.clear()
                progress_label.set_text("")
                progress_label.classes(add="hidden")

            with ui.row().classes("items-center justify-end w-full gap-2 mb-2"):
                stop_btn = ui.button("Stop", icon="stop", on_click=session.stop_cmd, color="negative").props(
                    "size=sm unelevated"
                ).tooltip("Terminate active process & cancel queue")
                stop_btn.disable()
                header_stop_btn.disable()
                ui.button("Clear", icon="delete_outline", on_click=clear_log, color="secondary").props(
                    "flat size=sm"
                ).tooltip("Clear console output")
            with ui.column().classes("w-full gap-0 bg-zinc-950 rounded overflow-hidden"):
                log_box = ui.log(max_lines=1000).classes(
                    "w-full h-56 font-mono text-xs bg-zinc-950 text-emerald-300"
                )
                progress_label = ui.label("").classes(
                    "w-full font-mono text-xs bg-zinc-950 text-emerald-300 px-3 py-1 border-t border-zinc-800 whitespace-pre hidden"
                )

    session.log_expansion = log_expansion
    session.log_box = log_box
    session.progress_label = progress_label
    session.stop_btn = stop_btn

    # Initial status check + load Explorer default run
    session.schedule_once(0.2, lambda: asyncio.create_task(refresh_status()))
    session.schedule_once(0.3, load_run_data)


if __name__ in {"__main__", "__mp_main__"}:
    ui.run(title="Anki Match", host="127.0.0.1", port=8080, reload=False)
