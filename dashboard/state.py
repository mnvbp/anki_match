"""Shared paths, theme tokens, async httpx helpers, and per-client subprocess state."""

from __future__ import annotations

import asyncio
import json
import os
import sys
from pathlib import Path
from typing import Any, Callable

import httpx
import yaml
from nicegui import ui

ROOT = Path(__file__).resolve().parent.parent
CONFIGS_DIR = ROOT / "configs"
RUNS_DIR = ROOT / "data" / "runs"
CACHE_DIR = ROOT / "data" / "cache"
OLLAMA_URL = "http://localhost:11434/api/tags"
ANKI_URL = "http://localhost:8765"

# Neutral-teal utilitarian theme tokens
COLOR_COVERED = "#15803d"
COLOR_PARTIAL = "#d97706"
COLOR_NONE = "#d4d4d8"
COLOR_PRIMARY = "#0f766e"
COLOR_SECONDARY = "#52525b"
COLOR_DANGER = "#dc2626"
COLOR_INFO = "#0284c7"
COLOR_INK = "#18181b"
COLOR_MUTED = "#71717a"
COLOR_BORDER = "#e4e4e7"

# Process-wide runner state
active_proc: asyncio.subprocess.Process | None = None
active_job_label: str = ""
batch_running: bool = False
batch_cancel: bool = False


def list_configs() -> list[str]:
    """Return sorted relative paths to YAML configs under configs/."""
    if not CONFIGS_DIR.exists():
        return []
    return sorted(str(p.relative_to(ROOT)) for p in CONFIGS_DIR.glob("*.yaml"))


def load_config_summary(rel_path: str) -> dict[str, Any]:
    """Parse a config YAML and return summary info + completion status."""
    full = ROOT / rel_path
    with open(full, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    run_name = str(cfg["run_name"])
    data_dir = ROOT / str(cfg["data_dir"])
    rdir = data_dir / "runs" / run_name
    is_done = (rdir / "coverage_judged.csv").exists() or (rdir / "covered.csv").exists()
    mc = cfg.get("match", {})
    tags = mc.get("anking_tags_all") or []
    inhouse_tags = mc.get("inhouse_tags_any") or []
    direction = str(mc.get("direction", "anking_to_inhouse"))
    system_tag = next((t.split("::")[-1] for t in tags if "^Systems::" in t), "")
    inhouse_label = inhouse_tags[0].split("::")[-1] if inhouse_tags else ""
    tune_csv = str(cfg["tune"]["labeled_csv"])
    return {
        "rel_path": rel_path,
        "run_name": run_name,
        "direction": direction,
        "system_tag": system_tag,
        "inhouse_tags_any": inhouse_tags,
        "inhouse_label": inhouse_label,
        "max_yield": mc.get("max_yield"),
        "is_done": is_done,
        "tune_csv": tune_csv,
    }


def get_run_direction(rname: str) -> str:
    """Return the match.direction configured for rname, defaulting to 'anking_to_inhouse'."""
    try:
        cfg = load_run_config(rname)
        return str(cfg.get("match", {}).get("direction", "anking_to_inhouse"))
    except Exception:
        return "anking_to_inhouse"


def list_inhouse_tag_prefixes(max_depth: int = 3) -> list[str]:
    """Return common in-house tag prefixes from data/cache/inhouse_notes.csv."""
    csv_path = CACHE_DIR / "inhouse_notes.csv"
    if not csv_path.exists():
        return []
    import csv as _csv
    _csv.field_size_limit(sys.maxsize)
    seen: set[str] = set()
    try:
        with open(csv_path, newline="", encoding="utf-8") as f:
            for row in _csv.DictReader(f):
                for t in (row.get("tags") or "").split():
                    if "::T1::" in t:
                        parts = t.split("::")
                        if len(parts) >= max_depth:
                            seen.add("::".join(parts[:max_depth]))
    except Exception:
        return []
    return sorted(seen)


def find_config_for_run(rname: str) -> str | None:
    """Return the relative path to the YAML config matching run_name, if any."""
    if not rname or not CONFIGS_DIR.exists():
        return None
    for p in sorted(CONFIGS_DIR.glob("*.yaml")):
        try:
            with open(p, "r", encoding="utf-8") as f:
                cfg = yaml.safe_load(f)
            if str(cfg.get("run_name")) == rname:
                return str(p.relative_to(ROOT))
        except Exception:
            continue
    return None


def list_runs() -> list[str]:
    """Return sorted run directory names under data/runs/."""
    if not RUNS_DIR.exists():
        return []
    return sorted(p.name for p in RUNS_DIR.iterdir() if p.is_dir())


def list_labeled_csvs() -> list[str]:
    """Return sorted relative paths to existing labeled CSV files for tuning/visualization."""
    found: list[str] = []
    eval_dir = ROOT / "data" / "eval"
    if eval_dir.exists():
        found.extend(str(p.relative_to(ROOT)) for p in sorted(eval_dir.glob("*.csv")))
    if RUNS_DIR.exists():
        for p in sorted(RUNS_DIR.glob("*/*labeled*.csv")):
            found.append(str(p.relative_to(ROOT)))
    return sorted(dict.fromkeys(found))


def load_run_config(rname: str) -> dict[str, Any]:
    """Return the parsed YAML config whose run_name matches rname."""
    if not rname:
        raise ValueError("run_name is required to load config")
    for p in sorted(CONFIGS_DIR.glob("*.yaml")):
        with open(p, "r", encoding="utf-8") as f:
            cfg = yaml.safe_load(f)
        if str(cfg["run_name"]) == rname:
            return cfg
    raise FileNotFoundError(f"No config YAML found in {CONFIGS_DIR} with run_name={rname!r}")


def load_cache_status() -> list[dict[str, Any]]:
    """Summarize embedding and lecture cache files in data/cache/."""
    items = [
        ("AnKing Emb", CACHE_DIR / "anking_meta.json", CACHE_DIR / "anking_emb.npy"),
        ("In-House Emb", CACHE_DIR / "inhouse_meta.json", CACHE_DIR / "inhouse_emb.npy"),
        ("Lectures", CACHE_DIR / "inhouse_lectures_meta.json", CACHE_DIR / "inhouse_lectures.csv"),
    ]
    rows = []
    for label, meta_path, data_path in items:
        exists = data_path.exists()
        model = "—"
        detail = "missing"
        if exists:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            model = str(meta["model"]) if "model" in meta else Path(meta["apkg"]).name
            detail = "cached"
        rows.append({"label": label, "exists": exists, "model": model, "status": detail})
    return rows


async def check_url_async(url: str, timeout: float = 1.5) -> bool:
    """Return True if an async GET request to url succeeds within timeout."""
    try:
        async with httpx.AsyncClient(timeout=timeout) as client:
            resp = await client.get(url)
            return resp.status_code < 500
    except Exception:
        return False


async def anki_request_async(action: str, timeout: float = 5.0, **params) -> Any:
    """Send an async JSON-RPC request to AnkiConnect and return its result."""
    payload = {"action": action, "version": 6, "params": params}
    async with httpx.AsyncClient(timeout=timeout) as client:
        resp = await client.post(ANKI_URL, json=payload)
        resp.raise_for_status()
        res = resp.json()
    if res.get("error"):
        raise RuntimeError(res["error"])
    return res["result"]


class ClientSession:
    """Per-browser-client UI references, disconnect tracking, and command runner."""

    def __init__(self) -> None:
        self.disconnected: bool = False
        self.client: Any = None
        self.analytics_cache: dict[tuple[str, tuple[str, ...]], dict[str, Any]] = {}
        self.analytics_loaded_once: bool = False
        self.syncing_run: bool = False
        self.pending_timers: set[Any] = set()

        # Wired by app.py after layout elements exist
        self.dark_mode: Any = None
        self.job_pill: Any = None
        self.job_pill_label: Any = None
        self.header_stop_btn: Any = None
        self.stop_btn: Any = None
        self.log_expansion: Any = None
        self.log_box: Any = None
        self.progress_label: Any = None

        # Run selectors & cross-tab callbacks
        self.run_selectors: dict[str, Any] = {}
        self.on_runs_changed: list[Callable[[], None]] = []
        self.on_analytics_rerender: Callable[[], None] | None = None
        self.on_explorer_reload: Callable[[], None] | None = None

    def attach_disconnect(self) -> None:
        """Register explicit cleanup when the NiceGUI client disconnects."""
        self.client = ui.context.client

        def _cleanup() -> None:
            self.disconnected = True
            for t in list(self.pending_timers):
                try:
                    t.cancel()
                except Exception:
                    pass
            self.pending_timers.clear()
            self.analytics_cache.clear()
            self.on_runs_changed.clear()

        self.client.on_disconnect(_cleanup)

    def safe_ui(self, fn: Callable, *args, **kwargs) -> None:
        """Invoke a UI update only if this client is still connected."""
        if self.disconnected:
            return
        try:
            if self.client is not None:
                with self.client:
                    fn(*args, **kwargs)
            else:
                fn(*args, **kwargs)
        except RuntimeError as e:
            # Only treat actual client deletion/disconnect as disconnected;
            # never brick the whole session on unrelated RuntimeErrors.
            msg = str(e).lower()
            if "client" in msg and ("deleted" in msg or "disconnected" in msg):
                self.disconnected = True
            else:
                raise

    def schedule_once(self, delay: float, callback: Callable) -> Any:
        """Create a tracked one-shot UI timer that auto-cleans on disconnect."""
        if self.disconnected:
            return None

        timer_ref: dict[str, Any] = {"t": None}

        def _wrapped() -> None:
            if timer_ref["t"] is not None:
                self.pending_timers.discard(timer_ref["t"])
            if not self.disconnected:
                callback()

        if self.client is not None:
            with self.client:
                t = ui.timer(delay, _wrapped, once=True)
        else:
            t = ui.timer(delay, _wrapped, once=True)
        timer_ref["t"] = t
        self.pending_timers.add(t)
        return t

    def cancel_timer(self, t: Any) -> None:
        if t is None:
            return
        self.pending_timers.discard(t)
        try:
            t.cancel()
        except Exception:
            pass

    def sync_run_selectors(self, source: str, new_val: str | None) -> None:
        if self.syncing_run or not new_val:
            return
        self.syncing_run = True
        try:
            for name, sel in self.run_selectors.items():
                if name != source and new_val in (sel.options or []):
                    sel.value = new_val
                    sel.update()
        finally:
            self.syncing_run = False

    def refresh_run_dropdowns(self) -> None:
        new_runs = list_runs()
        for sel in self.run_selectors.values():
            self.safe_ui(setattr, sel, "options", new_runs)
            self.safe_ui(sel.update)
        for cb in list(self.on_runs_changed):
            self.safe_ui(cb)

    def set_job_ui(self, running: bool, label: str = "") -> None:
        if self.disconnected:
            return
        if running:
            self.safe_ui(self.job_pill_label.set_text, label or "Running...")
            self.safe_ui(self.job_pill.classes, remove="hidden", add="flex")
            self.safe_ui(self.stop_btn.enable)
            self.safe_ui(self.header_stop_btn.enable)
        else:
            self.safe_ui(self.job_pill.classes, remove="flex", add="hidden")
            self.safe_ui(self.stop_btn.disable)
            self.safe_ui(self.header_stop_btn.disable)

    def stop_cmd(self) -> None:
        """Terminate the currently running subprocess and cancel any queued batch."""
        global active_proc, batch_cancel
        batch_cancel = True
        if active_proc is not None and active_proc.returncode is None:
            active_proc.terminate()
            self.safe_ui(self.log_box.push, "--- Terminated by user ---")
            self.safe_ui(ui.notify, "Stopping current job & cancelling queue...", type="warning")
        elif batch_running:
            self.safe_ui(ui.notify, "Cancelling remaining batch queue...", type="warning")

    async def run_cmd(
        self,
        cmd: list[str],
        on_done: Callable | None = None,
        allow_during_batch: bool = False,
        job_label: str = "",
    ) -> int:
        """Stream a subprocess to the live log box and run an optional callback on success."""
        global active_proc, active_job_label
        if not allow_during_batch and (
            batch_running or (active_proc is not None and active_proc.returncode is None)
        ):
            self.safe_ui(ui.notify, "A job is already running. Stop it first.", type="warning")
            return -1

        active_job_label = job_label or " ".join(cmd[1:4])
        cmd_line = f"$ {' '.join(cmd)}"
        print(f"\n{cmd_line}", flush=True)
        self.safe_ui(setattr, self.log_expansion, "value", True)
        self.safe_ui(self.log_box.push, f"\n{cmd_line}")
        self.set_job_ui(True, active_job_label)
        code = -1
        try:
            env = {**os.environ, "PYTHONUNBUFFERED": "1"}
            active_proc = await asyncio.create_subprocess_exec(
                *cmd,
                cwd=str(ROOT),
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.STDOUT,
                env=env,
            )
            assert active_proc.stdout is not None
            buf = ""
            cr_line = ""
            while True:
                chunk = await active_proc.stdout.read(4096)
                if not chunk:
                    break
                buf += chunk.decode(errors="replace")
                while True:
                    idx_r = buf.find("\r")
                    idx_n = buf.find("\n")
                    if idx_r == -1 and idx_n == -1:
                        break
                    if idx_r == -1:
                        cut = idx_n
                    elif idx_n == -1:
                        cut = idx_r
                    else:
                        cut = min(idx_r, idx_n)
                    delim = buf[cut]
                    line = buf[:cut].rstrip()
                    buf = buf[cut + 1 :]
                    if line:
                        if delim == "\r":
                            sys.stdout.write(f"\r{line}\x1b[K")
                            sys.stdout.flush()
                            cr_line = line
                            self.safe_ui(self.progress_label.set_text, line)
                            self.safe_ui(self.progress_label.classes, remove="hidden")
                        else:
                            if cr_line:
                                sys.stdout.write("\n")
                                self.safe_ui(self.log_box.push, cr_line)
                                self.safe_ui(self.progress_label.set_text, "")
                                self.safe_ui(self.progress_label.classes, add="hidden")
                                cr_line = ""
                            sys.stdout.write(f"{line}\n")
                            sys.stdout.flush()
                            self.safe_ui(self.log_box.push, line)
            if cr_line:
                sys.stdout.write("\n")
                sys.stdout.flush()
                self.safe_ui(self.log_box.push, cr_line)
                self.safe_ui(self.progress_label.set_text, "")
                self.safe_ui(self.progress_label.classes, add="hidden")
            tail = buf.strip()
            if tail:
                print(tail, flush=True)
                self.safe_ui(self.log_box.push, tail)
            code = await active_proc.wait()
            done_line = f"--- Finished (exit code {code}) ---"
            print(done_line, flush=True)
            self.safe_ui(self.log_box.push, done_line)
            if not allow_during_batch:
                self.safe_ui(
                    ui.notify,
                    "Job completed" if code == 0 else f"Job exited with code {code}",
                    type="positive" if code == 0 else "negative",
                )
            if code == 0 and on_done:
                self.safe_ui(on_done)
        except Exception as e:
            self.safe_ui(self.log_box.push, f"[ERROR] {e}")
            self.safe_ui(ui.notify, f"Error: {e}", type="negative")
        finally:
            active_proc = None
            if not batch_running:
                active_job_label = ""
                self.set_job_ui(False)
        return code
