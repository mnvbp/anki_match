"""NiceGUI web dashboard for running pipeline stages, exploring matches, and syncing with AnkiConnect."""

import asyncio
import json
import sys
import urllib.request
from collections import Counter
from pathlib import Path

import pandas as pd
from nicegui import ui

ROOT = Path(__file__).resolve().parent
CONFIGS_DIR = ROOT / "configs"
RUNS_DIR = ROOT / "data" / "runs"
OLLAMA_URL = "http://localhost:11434/api/tags"
ANKI_URL = "http://localhost:8765"

# Shared state for the active subprocess
active_proc: asyncio.subprocess.Process | None = None


def list_configs() -> list[str]:
    """Return sorted relative paths to YAML configs under configs/."""
    if not CONFIGS_DIR.exists():
        return []
    return sorted(str(p.relative_to(ROOT)) for p in CONFIGS_DIR.glob("*.yaml"))


def list_runs() -> list[str]:
    """Return sorted run directory names under data/runs/."""
    if not RUNS_DIR.exists():
        return []
    return sorted(p.name for p in RUNS_DIR.iterdir() if p.is_dir())


def check_url(url: str, timeout: float = 1.5) -> bool:
    """Return True if a GET request to url succeeds within timeout."""
    try:
        with urllib.request.urlopen(url, timeout=timeout):
            return True
    except Exception:
        return False


def anki_request(action: str, **params):
    """Send a JSON-RPC request to AnkiConnect and return its result."""
    payload = json.dumps({"action": action, "version": 6, "params": params}).encode()
    req = urllib.request.Request(
        ANKI_URL, data=payload, headers={"Content-Type": "application/json"}
    )
    with urllib.request.urlopen(req, timeout=5) as resp:
        res = json.loads(resp.read().decode())
    if res.get("error"):
        raise RuntimeError(res["error"])
    return res["result"]


@ui.page("/")
def index():
    """Render the main three-tab NiceGUI control panel."""
    ui.page_title("Anki Match Control Panel")

    # --- Header & Service Status ---
    with ui.header().classes("items-center justify-between bg-slate-900 text-white px-6"):
        ui.label("Anki Match Control Panel").classes("text-lg font-bold")
        with ui.row().classes("items-center gap-3"):
            ollama_badge = ui.badge("Ollama: checking...", color="grey")
            anki_badge = ui.badge("AnkiConnect: checking...", color="grey")

            async def refresh_status():
                ok_ollama = await asyncio.to_thread(check_url, OLLAMA_URL)
                ollama_badge.set_text("Ollama: ON" if ok_ollama else "Ollama: OFF")
                ollama_badge.props(f'color={"green" if ok_ollama else "red"}')

                ok_anki = await asyncio.to_thread(check_url, ANKI_URL)
                anki_badge.set_text("AnkiConnect: ON" if ok_anki else "AnkiConnect: OFF")
                anki_badge.props(f'color={"green" if ok_anki else "red"}')

            ui.button(icon="refresh", on_click=refresh_status).props("flat round color=white size=sm")

    # --- Shared Subprocess Runner ---
    def _safe_ui(fn, *args, **kwargs):
        """Invoke a NiceGUI element method, ignoring RuntimeError if the client disconnected."""
        try:
            fn(*args, **kwargs)
        except RuntimeError:
            pass

    async def run_cmd(cmd: list[str], on_done=None):
        """Stream a subprocess to the live log box and run an optional callback on success."""
        global active_proc
        if active_proc is not None and active_proc.returncode is None:
            ui.notify("A job is already running. Stop it first.", type="warning")
            return

        _safe_ui(log_box.push, f"\n$ {' '.join(cmd)}")
        _safe_ui(stop_btn.enable)
        try:
            active_proc = await asyncio.create_subprocess_exec(
                *cmd,
                cwd=str(ROOT),
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.STDOUT,
            )
            assert active_proc.stdout is not None
            while True:
                line = await active_proc.stdout.readline()
                if not line:
                    break
                _safe_ui(log_box.push, line.decode(errors="replace").rstrip())
            code = await active_proc.wait()
            _safe_ui(log_box.push, f"--- Finished (exit code {code}) ---")
            _safe_ui(
                ui.notify,
                "Job completed" if code == 0 else f"Job exited with code {code}",
                type="positive" if code == 0 else "negative",
            )
            if code == 0 and on_done:
                _safe_ui(on_done)
        except Exception as e:
            _safe_ui(log_box.push, f"[ERROR] {e}")
            _safe_ui(ui.notify, f"Error: {e}", type="negative")
        finally:
            active_proc = None
            _safe_ui(stop_btn.disable)

    def stop_cmd():
        """Terminate the currently running subprocess, if any."""
        global active_proc
        if active_proc is not None and active_proc.returncode is None:
            active_proc.terminate()
            log_box.push("--- Terminated by user ---")
            ui.notify("Process stopped", type="warning")

    # --- Main Tabs ---
    with ui.tabs().classes("w-full") as tabs:
        tab_pipe = ui.tab("Pipeline", icon="play_arrow")
        tab_explore = ui.tab("Explorer", icon="table_chart")
        tab_anki = ui.tab("AnkiConnect", icon="sync")

    with ui.tab_panels(tabs, value=tab_pipe).classes("w-full p-4"):
        # ==================== TAB 1: PIPELINE ====================
        with ui.tab_panel(tab_pipe):
            configs = list_configs()
            with ui.row().classes("items-center gap-4 w-full"):
                cfg_select = ui.select(
                    options=configs,
                    value=configs[0] if configs else None,
                    label="Config YAML",
                ).classes("w-80")
                force_cb = ui.checkbox("--force")

            def step_cmd(step: str | None = None):
                if not cfg_select.value:
                    ui.notify("Select a config YAML first.", type="warning")
                    return
                cmd = [sys.executable, "run.py", "--config", cfg_select.value]
                if step:
                    cmd += ["--step", step]
                if force_cb.value:
                    cmd.append("--force")
                asyncio.create_task(run_cmd(cmd))

            with ui.row().classes("gap-3 mt-4 flex-wrap"):
                ui.button("1. Embed", on_click=lambda: step_cmd("embed"), color="primary")
                ui.button("2. Match", on_click=lambda: step_cmd("match"), color="primary")
                ui.button("3. Rerank", on_click=lambda: step_cmd("rerank"), color="primary")
                ui.button("4. Judge (Ollama)", on_click=lambda: step_cmd("judge"), color="indigo")
                ui.button("5. Export", on_click=lambda: step_cmd("export"), color="teal")
                ui.button("Run Full Pipeline", on_click=lambda: step_cmd(None), color="dark")

        # ==================== TAB 2: EXPLORER ====================
        with ui.tab_panel(tab_explore):
            runs = list_runs()
            default_run = runs[0] if runs else None

            with ui.row().classes("items-center gap-4 w-full"):
                run_select = ui.select(
                    options=runs, value=default_run, label="Run Directory"
                ).classes("w-56")
                bucket_filter = ui.select(
                    options=["all", "covered", "partial", "none"],
                    value="all",
                    label="Bucket",
                ).classes("w-36")
                min_rerank = ui.number(
                    label="Min Rerank", value=0.0, min=0.0, max=1.0, step=0.05
                ).classes("w-32")
                search_input = ui.input(
                    label="Search text / tags (e.g. 06_Metabolism)"
                ).classes("w-72")
                ui.button("Load / Filter", on_click=lambda: load_run_data(), color="primary")
                def analyze_blocks():
                    if not run_select.value:
                        ui.notify("Select a run directory first.", type="negative")
                        return
                    asyncio.create_task(
                        run_cmd(
                            [sys.executable, "scripts/analyze_blocks.py", "--run", run_select.value],
                            on_done=load_run_data,
                        )
                    )

                ui.button("Analyze Blocks", on_click=analyze_blocks, color="secondary")

            row_count_label = ui.label("").classes("text-sm text-gray-600 mt-2")

            ui.label("Block & Subject Breakdown").classes("text-md font-semibold mt-4")
            block_grid = ui.aggrid(
                {
                    "defaultColDef": {"sortable": True, "filter": True, "resizable": True},
                    "columnDefs": [
                        {"field": "block", "width": 220},
                        {"field": "subject", "width": 220},
                        {"field": "covered", "width": 100},
                        {"field": "partial", "width": 100},
                        {"field": "none", "width": 100},
                        {"field": "total_hy", "width": 100},
                        {"field": "pct_covered", "width": 120},
                    ],
                    "rowData": [],
                }
            ).classes("w-full h-64")

            ui.label("Judged Matches (top 500 matching filters)").classes(
                "text-md font-semibold mt-4"
            )
            matches_grid = ui.aggrid(
                {
                    "defaultColDef": {"sortable": True, "filter": True, "resizable": True},
                    "columnDefs": [
                        {"field": "rerank_score", "width": 115},
                        {"field": "bucket", "width": 95},
                        {"field": "anking", "width": 340, "wrapText": True, "autoHeight": True},
                        {"field": "inhouse", "width": 340, "wrapText": True, "autoHeight": True},
                        {"field": "judge_reason", "width": 360, "wrapText": True, "autoHeight": True},
                    ],
                    "rowData": [],
                }
            ).classes("w-full h-96")

            def load_run_data():
                """Load block breakdown and filtered judged matches for the selected run."""
                rname = run_select.value
                if not rname:
                    return
                rdir = RUNS_DIR / rname

                # Load block breakdown
                bpath = rdir / "block_subject_breakdown.csv"
                if bpath.exists():
                    bdf = pd.read_csv(bpath)
                    block_grid.options["rowData"] = bdf.to_dict(orient="records")
                else:
                    block_grid.options["rowData"] = []
                block_grid.update()

                # Load judged CSV
                jpath = rdir / "coverage_judged.csv"
                if not jpath.exists():
                    row_count_label.set_text(f"Missing {jpath.name} in {rname}")
                    matches_grid.options["rowData"] = []
                    matches_grid.update()
                    return

                df = pd.read_csv(jpath)
                if bucket_filter.value != "all" and "bucket" in df.columns:
                    df = df[df["bucket"] == bucket_filter.value]
                if min_rerank.value and "rerank_score" in df.columns:
                    df = df[df["rerank_score"] >= float(min_rerank.value)]
                q = (search_input.value or "").strip()
                if q:
                    mask = (
                        df["anking"].astype(str).str.contains(q, case=False, na=False)
                        | df["inhouse"].astype(str).str.contains(q, case=False, na=False)
                        | df["anking_tags"].astype(str).str.contains(q, case=False, na=False)
                    )
                    df = df[mask]

                total = len(df)
                df = df.sort_values("rerank_score", ascending=False).head(500)
                if "rerank_score" in df.columns:
                    df["rerank_score"] = df["rerank_score"].round(4)

                cols = [c for c in ["rerank_score", "bucket", "anking", "inhouse", "judge_reason"] if c in df.columns]
                matches_grid.options["rowData"] = df[cols].fillna("").to_dict(orient="records")
                matches_grid.update()
                row_count_label.set_text(f"Showing {len(df)} of {total} matching rows")

        # ==================== TAB 3: ANKICONNECT ====================
        with ui.tab_panel(tab_anki):
            with ui.row().classes("items-center gap-4"):
                anki_run_input = ui.input(label="Run tag name", value=default_run or "").classes("w-48")

                def run_anki_script(script: str):
                    rtag = (anki_run_input.value or "").strip()
                    if not rtag:
                        ui.notify("Enter a run tag name first.", type="negative")
                        return
                    asyncio.create_task(run_cmd([sys.executable, script, "--run", rtag]))

                ui.button(
                    "Refresh Live Stats",
                    on_click=lambda: asyncio.create_task(load_anki_stats()),
                    color="primary",
                )
                ui.button(
                    "Push to Lecture Notes",
                    on_click=lambda: run_anki_script("scripts/push_inhouse_to_anking.py"),
                    color="indigo",
                )
                ui.button(
                    "Export Study Feedback",
                    on_click=lambda: run_anki_script("scripts/export_study_feedback.py"),
                    color="teal",
                )

            stats_row = ui.row().classes("gap-4 mt-6 flex-wrap")

            def stat_card(title: str, value: str, color: str = "slate"):
                with ui.card().classes("w-40 text-center"):
                    ui.label(title).classes("text-xs text-gray-500 uppercase")
                    ui.label(value).classes(f"text-2xl font-bold text-{color}-700")

            async def load_anki_stats():
                """Query AnkiConnect for card study status and flags for the run tag."""
                stats_row.clear()
                rtag = (anki_run_input.value or "").strip()
                if not rtag:
                    ui.notify("Enter a run tag name first.", type="negative")
                    return
                try:
                    cids = await asyncio.to_thread(
                        anki_request, "findCards", query=f"tag:inhouse_match::{rtag}::*"
                    )
                    if not cids:
                        with stats_row:
                            ui.label(f"No cards found for tag:inhouse_match::{rtag}::*").classes(
                                "text-amber-700"
                            )
                        return
                    cards = await asyncio.to_thread(anki_request, "cardsInfo", cards=cids)
                    counts = Counter()
                    red_flags = 0
                    for c in cards:
                        if c["flags"] == 1:
                            red_flags += 1
                        if c["queue"] == -1:
                            counts["suspended"] += 1
                        elif c["reps"] > 0:
                            counts["started"] += 1
                        else:
                            counts["unseen"] += 1
                    with stats_row:
                        stat_card("Total Cards", str(len(cards)), "slate")
                        stat_card("Started", str(counts["started"]), "green")
                        stat_card("Unseen (New)", str(counts["unseen"]), "blue")
                        stat_card("Suspended", str(counts["suspended"]), "amber")
                        stat_card("Red Flagged", str(red_flags), "red")
                except Exception as e:
                    ui.notify(f"AnkiConnect error: {e}", type="negative")

    # --- Shared Live Log Panel ---
    with ui.card().classes("w-full mx-4 mb-4"):
        with ui.row().classes("items-center justify-between w-full"):
            ui.label("Live Output").classes("text-sm font-semibold")
            with ui.row().classes("gap-2"):
                stop_btn = ui.button("Stop", on_click=stop_cmd, color="red").props("size=sm")
                stop_btn.disable()
                ui.button("Clear", on_click=lambda: log_box.clear()).props("flat size=sm")
        log_box = ui.log(max_lines=1000).classes("w-full h-56 font-mono text-xs bg-slate-950 text-green-300")

    # Initial status check + load default run
    ui.timer(0.2, refresh_status, once=True)
    ui.timer(0.3, load_run_data, once=True)


ui.run(title="Anki Match", host="127.0.0.1", port=8080, reload=False)