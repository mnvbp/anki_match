"""Tab 1: Pipeline execution, batch queue, and threshold tuning/visualization."""

from __future__ import annotations

import asyncio
import re
import sys
from pathlib import Path

import yaml
from nicegui import ui

from dashboard import state
from dashboard.state import (
    CONFIGS_DIR,
    ROOT,
    ClientSession,
    list_configs,
    list_inhouse_tag_prefixes,
    list_labeled_csvs,
    load_cache_status,
    load_config_summary,
)


def build_pipeline_tab(session: ClientSession) -> None:
    """Populate the Pipeline tab panel."""
    configs = list_configs()

    # --- New Config Dialog ---
    inhouse_tag_options = list_inhouse_tag_prefixes()
    new_cfg_dialog = ui.dialog()
    with new_cfg_dialog:
        with ui.card().classes("w-full max-w-lg p-5 rounded app-surface border border-zinc-200"):
            ui.label("Create Match Config").classes("text-sm font-semibold text-zinc-900 mb-3")
            new_cfg_dir = ui.toggle(
                {
                    "inhouse_to_anking": "In-House → AnKing",
                    "anking_to_inhouse": "AnKing → In-House",
                },
                value="inhouse_to_anking",
            ).props("dense no-caps unelevated size=sm toggle-color=primary").classes("mb-3")
            new_cfg_name = ui.input(
                label="Config / Run Name",
                placeholder="e.g. cvs_to_anking_y12",
            ).props("dense outlined").classes("w-full mb-2")
            new_cfg_ih_tags = ui.select(
                options=inhouse_tag_options,
                value=[],
                label="In-House Tag(s) (blank = all in-house)",
                multiple=True,
                with_input=True,
                new_value_mode="add-unique",
            ).props("dense outlined use-chips").classes("w-full mb-2")
            new_cfg_ak_preset = ui.select(
                options={
                    "y12_step1": "All Step 1 · Yield 1 + 2",
                    "y1_step1": "All Step 1 · Yield 1 only",
                    "y2_step1": "All Step 1 · Yield 2 only",
                    "all_step1": "All Step 1 (all yields)",
                    "all_anking": "All AnKing (no filter)",
                },
                value="y12_step1",
                label="AnKing Filter Preset",
            ).props("dense outlined").classes("w-full mb-2")
            new_cfg_ak_sys = ui.input(
                label="Optional AnKing System Tag (e.g. ^Systems::Cardio)",
                placeholder="leave blank for cross-system matching",
            ).props("dense outlined clearable").classes("w-full mb-2")
            new_cfg_topk = ui.number(
                label="Top-K Candidates", value=5, min=1, max=20, step=1
            ).props("dense outlined").classes("w-36 mb-3")

            def _save_new_config() -> None:
                raw_name = (new_cfg_name.value or "").strip()
                slug = re.sub(r"[^a-zA-Z0-9_-]+", "_", raw_name).strip("_")
                if not slug:
                    ui.notify("Enter a valid config/run name.", type="warning")
                    return
                base_cfgs = list_configs()
                if not base_cfgs:
                    ui.notify("No existing config found to use as template.", type="negative")
                    return
                template_path = ROOT / base_cfgs[0]
                with open(template_path, "r", encoding="utf-8") as f:
                    cfg = yaml.safe_load(f)

                direction = str(new_cfg_dir.value)
                preset = str(new_cfg_ak_preset.value)
                ak_tags: list[str] = []
                max_yield = None
                include_no_yield = False
                if preset in ("y12_step1", "y1_step1", "y2_step1", "all_step1"):
                    ak_tags.append("#AK_Step1_v12")
                if preset == "y1_step1":
                    ak_tags.append("#AK_Step1_v12::#Low/HighYield::1-HighYield")
                elif preset == "y2_step1":
                    ak_tags.append("#AK_Step1_v12::#Low/HighYield::2-RelativelyHighYield")
                elif preset == "y12_step1":
                    max_yield = 2
                    include_no_yield = False

                sys_tag = (new_cfg_ak_sys.value or "").strip()
                if sys_tag:
                    if sys_tag.startswith("^Systems::"):
                        sys_tag = f"#AK_Step1_v12::{sys_tag}"
                    if sys_tag not in ak_tags:
                        ak_tags.append(sys_tag)

                cfg["run_name"] = slug
                cfg["match"]["direction"] = direction
                cfg["match"]["anking_tags_all"] = ak_tags
                cfg["match"]["inhouse_tags_any"] = list(new_cfg_ih_tags.value or [])
                cfg["match"]["max_yield"] = max_yield
                cfg["match"]["include_no_yield"] = include_no_yield
                cfg["match"]["top_k"] = int(new_cfg_topk.value or 5)

                if direction == "inhouse_to_anking":
                    cfg.setdefault("rerank", {}).setdefault("prompts", {})[
                        "inhouse_to_anking"
                    ] = (
                        "Given an in-house medical school flashcard, determine whether the candidate AnKing Step 1 flashcard "
                        "teaches the same core fact, mechanism, or anatomical/embryological concept—or provides direct scaffolding "
                        "on the exact same specific disease, drug, structure, or pathway (including paired/opposite states). "
                        "Treat medical synonyms, eponyms, abbreviations, paraphrasing, and terse/list-style wording as equivalent. "
                        "Answer No if they cover different diseases, drugs, structures, or receptors that only share keywords or organ system."
                    )
                    cfg["rerank"]["default_prompt_name"] = "inhouse_to_anking"

                out_path = CONFIGS_DIR / f"{slug}.yaml"
                if out_path.exists():
                    ui.notify(f"Config already exists: {out_path.name}", type="warning")
                    return
                out_path.write_text(
                    yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True),
                    encoding="utf-8",
                )
                rel = str(out_path.relative_to(ROOT))
                refresh_batch_list()
                cfg_select.value = [rel]
                cfg_select.update()
                new_cfg_dialog.close()
                ui.notify(f"Created {rel}", type="positive")

            with ui.row().classes("justify-end gap-2 w-full"):
                ui.button("Cancel", on_click=new_cfg_dialog.close, color="secondary").props("flat size=sm")
                ui.button("Save Config", icon="save", on_click=_save_new_config, color="primary").props("unelevated size=sm")

    # --- Band 1: Run Config(s) ---
    with ui.element("section").classes("w-full app-surface border-b border-zinc-200 px-4 sm:px-6 py-4"):
        with ui.row().classes("items-center justify-between w-full gap-2 flex-wrap mb-3"):
            with ui.row().classes("items-center gap-2"):
                ui.label("Run Config(s)").classes("text-sm font-semibold text-zinc-900")
                ui.button("New Config", icon="add", on_click=new_cfg_dialog.open, color="primary").props("outline size=xs")
            cache_status_row = ui.row().classes("items-center gap-1.5 flex-wrap")

        def refresh_cache_status() -> None:
            cache_status_row.clear()
            with cache_status_row:
                ui.label("Cache:").classes("text-[11px] font-medium text-zinc-500 uppercase mr-1")
                for item in load_cache_status():
                    color = "positive" if item["exists"] else "grey-6"
                    badge = ui.badge(f"{item['label']}: {item['status']}", color=color).props("outline")
                    if item["exists"] and item["model"] != "—":
                        badge.tooltip(item["model"])

        session.on_runs_changed.append(refresh_cache_status)

        with ui.row().classes("items-center gap-3 w-full flex-wrap"):
            cfg_select = ui.select(
                options=configs,
                value=[configs[0]] if configs else [],
                label="Config YAML(s)",
                multiple=True,
            ).props("dense outlined use-chips").classes("w-full sm:flex-1 sm:min-w-72 max-w-2xl")
            force_cb = ui.checkbox("Force rebuild").tooltip(
                "Passes --force: ignore cached embeddings (embed) and delete judge_cache.jsonl (judge)"
            )
            keep_inter_cb = ui.checkbox("Keep intermediates").tooltip(
                "Passes --keep-intermediates on export"
            )

        async def _run_selected_configs(selected: list[str], step: str | None = None) -> None:
            if state.batch_running or (state.active_proc is not None and state.active_proc.returncode is None):
                ui.notify("A job is already running. Stop it first.", type="warning")
                return
            step_name = step or "full pipeline"
            if len(selected) == 1:
                cmd = [sys.executable, "run.py", "--config", selected[0]]
                if step:
                    cmd += ["--step", step]
                if force_cb.value:
                    cmd.append("--force")
                if keep_inter_cb.value and step in (None, "export"):
                    cmd.append("--keep-intermediates")
                await session.run_cmd(cmd, job_label=f"{Path(selected[0]).stem}: {step_name}")
                return

            state.batch_running = True
            state.batch_cancel = False
            session.set_job_ui(True, f"Batch: {step_name} ({len(selected)})")
            session.safe_ui(setattr, session.log_expansion, "value", True)
            done_count = 0
            failed_count = 0
            try:
                for i, rel in enumerate(selected, 1):
                    if state.batch_cancel:
                        break
                    session.safe_ui(
                        session.log_box.push,
                        f"\n################ BATCH {i}/{len(selected)}: {rel} ################",
                    )
                    lbl = f"[{i}/{len(selected)}] {Path(rel).stem}: {step_name}"
                    session.set_job_ui(True, lbl)
                    cmd = [sys.executable, "run.py", "--config", rel]
                    if step:
                        cmd += ["--step", step]
                    if force_cb.value:
                        cmd.append("--force")
                    if keep_inter_cb.value and step in (None, "export"):
                        cmd.append("--keep-intermediates")
                    code = await session.run_cmd(cmd, allow_during_batch=True, job_label=lbl)
                    if code == 0:
                        done_count += 1
                    else:
                        failed_count += 1
                summary = f"Batch finished: {done_count} done, {failed_count} failed"
                if state.batch_cancel:
                    summary += " (cancelled)"
                session.safe_ui(
                    ui.notify,
                    summary,
                    type="positive" if failed_count == 0 and not state.batch_cancel else "warning",
                )
            finally:
                state.batch_running = False
                state.batch_cancel = False
                session.set_job_ui(False)

        def step_cmd(step: str | None = None) -> None:
            selected = list(cfg_select.value or [])
            if not selected:
                ui.notify("Select at least one config YAML first.", type="warning")
                return
            asyncio.create_task(_run_selected_configs(selected, step))

        with ui.row().classes("gap-2 mt-3 flex-wrap"):
            ui.button("1. Embed", icon="memory", on_click=lambda: step_cmd("embed"), color="primary").props("outline size=sm").tooltip("Embed decks with Qwen3-Embedding")
            ui.button("2. Match", icon="join_inner", on_click=lambda: step_cmd("match"), color="primary").props("outline size=sm").tooltip("Retrieve top-k candidate pairs")
            ui.button("3. Rerank", icon="sort", on_click=lambda: step_cmd("rerank"), color="primary").props("outline size=sm").tooltip("Score candidate pairs with reranker")
            ui.button("4. Judge", icon="gavel", on_click=lambda: step_cmd("judge"), color="primary").props("outline size=sm").tooltip("Verify borderline pairs via Ollama")
            ui.button("5. Export", icon="file_download", on_click=lambda: step_cmd("export"), color="primary").props("outline size=sm").tooltip("Write bucketed CSVs & Anki queries")
            ui.button("6. By Lecture", icon="folder_copy", on_click=lambda: step_cmd("export_by_lecture"), color="secondary").props("outline size=sm").tooltip("Export matched cards grouped by lecture")
            ui.button("Tune", icon="tune", on_click=lambda: step_cmd("tune"), color="secondary").props("outline size=sm").tooltip("Run threshold tuning from config")
            ui.button("Run Full Pipeline", icon="play_arrow", on_click=lambda: step_cmd(None), color="dark").props("unelevated size=sm")

        refresh_cache_status()

    # --- Band 2: Batch Queue ---
    with ui.element("section").classes("w-full app-surface border-b border-zinc-200 px-4 sm:px-6 py-4 mt-3 border-t"):
        with ui.row().classes("items-center justify-between w-full flex-wrap gap-2"):
            ui.label("Batch Queue").classes("text-sm font-semibold text-zinc-900")
            batch_overall_label = ui.label("").classes("text-xs font-medium text-zinc-600 tabular-nums")

        with ui.row().classes("items-center gap-3 mt-3 flex-wrap"):
            batch_mode = ui.select(
                options={
                    "all": "Full (embed → match → rerank → judge → export)",
                    "match_to_export": "Skip embed (match → rerank → judge → export)",
                    "judge": "Judge only",
                    "export": "Export only",
                    "export_by_lecture": "Export by lecture only",
                },
                value="match_to_export",
                label="Batch Steps",
            ).props("dense outlined").classes("w-full sm:w-96 max-w-full")
            batch_skip_done = ui.checkbox("Skip completed", value=True)
            batch_analyze = ui.checkbox("Analyze after each", value=True).tooltip(
                "Runs scripts/analyze_blocks.py after each block finishes"
            )

        batch_rows_container = ui.column().classes("w-full gap-1 mt-3")
        batch_state: dict[str, dict] = {}

        def _select_batch(mode: str) -> None:
            for rel, st in batch_state.items():
                if mode == "all":
                    st["cb"].value = True
                elif mode == "pending":
                    st["cb"].value = (not st["info"]["is_done"]) and ("smoke" not in rel.lower())
                else:
                    st["cb"].value = False

        def refresh_batch_list() -> None:
            batch_rows_container.clear()
            batch_state.clear()
            cfgs = list_configs()
            cfg_select.options = cfgs
            cfg_select.update()
            with batch_rows_container:
                for rel in cfgs:
                    info = load_config_summary(rel)
                    is_smoke = "smoke" in rel.lower()
                    default_checked = (not info["is_done"]) and (not is_smoke)
                    with ui.row().classes(
                        "items-center justify-between w-full px-3 py-1.5 rounded border border-zinc-200 bg-zinc-50 gap-2 flex-wrap"
                    ):
                        with ui.row().classes("items-center gap-2.5 flex-wrap min-w-0"):
                            cb = ui.checkbox(value=default_checked).props("dense")
                            ui.label(rel).classes("font-mono text-xs text-zinc-900 truncate")
                            ui.badge(info["run_name"], color="grey-8").props("outline")
                            is_ih2ak = info["direction"] == "inhouse_to_anking"
                            ui.badge(
                                "IH → AK" if is_ih2ak else "AK → IH",
                                color="info" if is_ih2ak else "grey-6",
                            ).props("outline")
                            if info["inhouse_label"]:
                                ui.badge(info["inhouse_label"], color="teal").props("outline")
                            if info["system_tag"]:
                                ui.badge(info["system_tag"], color="primary").props("outline")
                        with ui.row().classes("items-center gap-2 shrink-0"):
                            ui.badge(
                                "DONE" if info["is_done"] else "PENDING",
                                color="positive" if info["is_done"] else "grey-6",
                            )
                            status_badge = ui.badge("idle", color="grey-6").props("outline")
                    batch_state[rel] = {
                        "cb": cb,
                        "info": info,
                        "badge": status_badge,
                    }

        def _set_badge(badge, text: str, color: str) -> None:
            session.safe_ui(badge.set_text, text)
            session.safe_ui(badge.props, f"color={color} outline")

        async def run_batch_queue() -> None:
            if state.batch_running or (state.active_proc is not None and state.active_proc.returncode is None):
                ui.notify("A job is already running. Stop it first.", type="warning")
                return

            queued = [(rel, st) for rel, st in batch_state.items() if st["cb"].value]
            if not queued:
                ui.notify("Check at least one config to queue.", type="warning")
                return

            state.batch_running = True
            state.batch_cancel = False
            session.set_job_ui(True, f"Batch: {len(queued)} queued")
            session.safe_ui(setattr, session.log_expansion, "value", True)

            mode = batch_mode.value
            steps_for_mode = {
                "all": [None],
                "match_to_export": ["match", "rerank", "judge", "export"],
                "judge": ["judge"],
                "export": ["export"],
                "export_by_lecture": ["export_by_lecture"],
            }[mode]

            for _, st in queued:
                _set_badge(st["badge"], "queued", "primary")

            total = len(queued)
            done_count = 0
            failed_count = 0
            try:
                for i, (rel, st) in enumerate(queued, 1):
                    info = st["info"]
                    if state.batch_cancel:
                        _set_badge(st["badge"], "cancelled", "warning")
                        continue
                    if batch_skip_done.value and info["is_done"] and mode in ("all", "match_to_export"):
                        _set_badge(st["badge"], "skipped", "grey-6")
                        session.safe_ui(session.log_box.push, f"\n=== Skipping {rel} ({info['run_name']}) — already done ===")
                        continue

                    session.safe_ui(batch_overall_label.set_text, f"{i}/{total}: {info['run_name']}")
                    _set_badge(st["badge"], "running", "primary")
                    session.safe_ui(
                        session.log_box.push,
                        f"\n################ BATCH {i}/{total}: {rel} ({info['run_name']}) ################",
                    )

                    ok = True
                    for step in steps_for_mode:
                        if state.batch_cancel:
                            ok = False
                            break
                        cmd = [sys.executable, "run.py", "--config", rel]
                        if step:
                            cmd += ["--step", step]
                        if force_cb.value:
                            cmd.append("--force")
                        if keep_inter_cb.value and step in (None, "export"):
                            cmd.append("--keep-intermediates")
                        code = await session.run_cmd(
                            cmd,
                            allow_during_batch=True,
                            job_label=f"[{i}/{total}] {info['run_name']}: {step or 'all'}",
                        )
                        if code != 0:
                            ok = False
                            break

                    if ok and batch_analyze.value and mode in ("all", "match_to_export", "judge", "export"):
                        acode = await session.run_cmd(
                            [sys.executable, "scripts/analyze_blocks.py", "--run", info["run_name"]],
                            allow_during_batch=True,
                            job_label=f"[{i}/{total}] {info['run_name']}: analyze",
                        )
                        if acode != 0:
                            ok = False

                    if state.batch_cancel:
                        _set_badge(st["badge"], "cancelled", "warning")
                    elif ok:
                        _set_badge(st["badge"], "done", "positive")
                        done_count += 1
                        info["is_done"] = True
                        session.refresh_run_dropdowns()
                    else:
                        _set_badge(st["badge"], "failed", "negative")
                        failed_count += 1

                summary = f"{done_count} done, {failed_count} failed"
                if state.batch_cancel:
                    summary += " (cancelled)"
                session.safe_ui(batch_overall_label.set_text, summary)
                session.safe_ui(
                    ui.notify,
                    f"Batch finished: {summary}",
                    type="positive" if failed_count == 0 and not state.batch_cancel else "warning",
                )
            finally:
                state.batch_running = False
                state.batch_cancel = False
                session.set_job_ui(False)

        with ui.row().classes("items-center justify-between gap-2 mt-3 flex-wrap"):
            with ui.row().classes("gap-2 flex-wrap"):
                ui.button(
                    "Run Queue",
                    icon="playlist_play",
                    on_click=lambda: asyncio.create_task(run_batch_queue()),
                    color="dark",
                ).props("unelevated size=sm")
                ui.button("Refresh", icon="refresh", on_click=refresh_batch_list, color="primary").props(
                    "outline size=sm"
                )
            with ui.row().classes("gap-1"):
                ui.button(icon="select_all", on_click=lambda: _select_batch("all")).props(
                    "flat dense round size=sm color=secondary"
                ).tooltip("Select all")
                ui.button(icon="pending_actions", on_click=lambda: _select_batch("pending")).props(
                    "flat dense round size=sm color=secondary"
                ).tooltip("Select pending (skip smoke)")
                ui.button(icon="deselect", on_click=lambda: _select_batch("none")).props(
                    "flat dense round size=sm color=secondary"
                ).tooltip("Clear selection")

        refresh_batch_list()

    # --- Band 3: Tune & Visualize ---
    with ui.element("section").classes("w-full app-surface border-b border-zinc-200 px-4 sm:px-6 py-4 mt-3 border-t"):
        ui.label("Tune & Visualize").classes("text-sm font-semibold text-zinc-900")
        labeled_csvs = list_labeled_csvs()

        with ui.row().classes("items-center gap-3 mt-3 flex-wrap w-full"):
            tune_csv_input = ui.select(
                options=labeled_csvs,
                value=labeled_csvs[0] if labeled_csvs else None,
                label="Labeled CSV",
                with_input=True,
                new_value_mode="add-unique",
            ).props("dense outlined").classes("w-full sm:w-96 max-w-full")

            def _use_config_tune_csv() -> None:
                selected = list(cfg_select.value or [])
                if not selected:
                    return
                info = load_config_summary(selected[0])
                csv_val = info["tune_csv"]
                if csv_val not in tune_csv_input.options:
                    tune_csv_input.options = [*tune_csv_input.options, csv_val]
                tune_csv_input.value = csv_val
                tune_csv_input.update()

            ui.button(
                icon="settings_suggest",
                on_click=_use_config_tune_csv,
            ).props("outline dense size=sm color=secondary").tooltip("Load labeled CSV path from selected config")
            tune_score_col = ui.select(
                options={"auto": "Auto", "rerank_score": "rerank_score", "score": "score"},
                value="auto",
                label="Score Column",
            ).props("dense outlined").classes("w-full sm:w-40")
            tune_min_prec = ui.number(
                label="Min Precision", value=0.90, min=0.0, max=1.0, step=0.01
            ).props("dense outlined").classes("w-28 sm:w-32")

        with ui.row().classes("items-center gap-3 mt-2 flex-wrap"):
            viz_judge_cut = ui.number(
                label="Judge Cutoff", value=0.70, min=0.0, max=1.0, step=0.01
            ).props("dense outlined").classes("w-28 sm:w-32")
            viz_partial_cut = ui.number(
                label="Partial Cutoff", value=0.85, min=0.0, max=1.0, step=0.01
            ).props("dense outlined").classes("w-28 sm:w-32")
            viz_covered_cut = ui.number(
                label="Covered Cutoff", value=0.93, min=0.0, max=1.0, step=0.01
            ).props("dense outlined").classes("w-28 sm:w-32")

        viz_status = ui.label("").classes("text-xs text-zinc-600 mt-2")
        viz_image = ui.image("").classes("w-full max-w-3xl mt-2 rounded border border-zinc-200 hidden")

        async def run_tune_tool() -> None:
            csv_path = (tune_csv_input.value or "").strip()
            if not csv_path:
                ui.notify("Enter a labeled CSV path first.", type="warning")
                return
            cmd = [sys.executable, "stages/tune.py", csv_path]
            selected = list(cfg_select.value or [])
            if selected:
                cmd += ["--config", selected[0]]
            if tune_score_col.value and tune_score_col.value != "auto":
                cmd += ["--score-col", tune_score_col.value]
            if tune_min_prec.value is not None:
                cmd += ["--min-precision", str(tune_min_prec.value)]
            code = await session.run_cmd(cmd, job_label="Tune thresholds")
            session.safe_ui(
                viz_status.set_text,
                "Tune finished — see Live Output for threshold table." if code == 0 else f"Tune failed (exit {code}).",
            )

        async def run_visualize_tool() -> None:
            csv_path = (tune_csv_input.value or "").strip()
            if not csv_path:
                ui.notify("Enter a labeled CSV path first.", type="warning")
                return
            out_png = Path(csv_path).with_name("score_density_by_label.png")
            cmd = [
                sys.executable,
                "scripts/visualize.py",
                "--csv",
                csv_path,
                "--out",
                str(out_png),
                "--judge-cutoff",
                str(viz_judge_cut.value or 0.70),
                "--partial-cutoff",
                str(viz_partial_cut.value or 0.85),
                "--covered-cutoff",
                str(viz_covered_cut.value or 0.93),
                "--no-show",
            ]
            code = await session.run_cmd(cmd, job_label="Plot score density")
            if code == 0 and (ROOT / out_png).exists():
                session.safe_ui(viz_status.set_text, f"Saved → {out_png}")
                session.safe_ui(viz_image.set_source, str(ROOT / out_png))
                session.safe_ui(viz_image.force_reload)
                session.safe_ui(viz_image.classes, remove="hidden")
            else:
                session.safe_ui(viz_status.set_text, f"Visualize failed (exit {code}) — check Live Output.")

        with ui.row().classes("gap-2 mt-3 flex-wrap"):
            ui.button(
                "Run Tune",
                icon="tune",
                on_click=lambda: asyncio.create_task(run_tune_tool()),
                color="secondary",
            ).props("unelevated size=sm").tooltip("stages/tune.py")
            ui.button(
                "Plot Density",
                icon="show_chart",
                on_click=lambda: asyncio.create_task(run_visualize_tool()),
                color="primary",
            ).props("unelevated size=sm").tooltip("scripts/visualize.py")
