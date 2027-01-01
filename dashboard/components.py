"""Reusable UI widgets, styling helpers, chart options, and Cloze HTML renderer."""

from __future__ import annotations

import html
import json
import re
from typing import Any

from nicegui import ui

from dashboard.state import (
    COLOR_BORDER,
    COLOR_COVERED,
    COLOR_MUTED,
    COLOR_NONE,
    COLOR_PARTIAL,
    COLOR_SECONDARY,
)

GRID_COMMON: dict[str, Any] = {
    "defaultColDef": {
        "sortable": True,
        "filter": True,
        "resizable": True,
        "minWidth": 80,
    },
    "animateRows": False,
    "suppressCellFocus": True,
    "rowHeight": 34,
    "headerHeight": 36,
}

THEME_CSS = """
<style>
  body {
    background-color: #fafafa;
    color: #18181b;
    margin: 0;
    letter-spacing: 0;
  }
  .app-surface {
    background-color: #ffffff;
  }
  .cloze-pill {
    display: inline-block;
    padding: 0 5px;
    border-radius: 4px;
    background-color: #ccfbf1;
    color: #0f766e;
    font-weight: 600;
  }
  .cloze-hint {
    color: #64748b;
    font-size: 0.9em;
    font-weight: 400;
  }
  html body.body--dark {
    background-color: #09090b !important;
    color: #f4f4f5 !important;
  }
  html body.body--dark .app-surface,
  html body.body--dark .bg-white {
    background: #18181b !important;
    background-color: #18181b !important;
  }
  html body.body--dark .bg-zinc-50 {
    background: #121215 !important;
    background-color: #121215 !important;
  }
  html body.body--dark .bg-zinc-100,
  html body.body--dark .bg-zinc-200 {
    background: #27272a !important;
    background-color: #27272a !important;
  }
  html body.body--dark .border-zinc-200 {
    border-color: #27272a !important;
  }
  html body.body--dark .text-zinc-900 {
    color: #f4f4f5 !important;
  }
  html body.body--dark .text-zinc-800 {
    color: #e4e4e7 !important;
  }
  html body.body--dark .text-zinc-600,
  html body.body--dark .text-zinc-500 {
    color: #a1a1aa !important;
  }
  html body.body--dark .bg-amber-50 {
    background-color: #271f0e !important;
  }
  html body.body--dark .border-amber-200 {
    border-color: #78350f !important;
  }
  html body.body--dark .text-amber-900 {
    color: #fde68a !important;
  }
  html body.body--dark .cloze-pill {
    background-color: #134e4a;
    color: #5eead4;
  }
  html body.body--dark .cloze-hint {
    color: #99f6e4;
  }
  html body.body--dark .q-tab--inactive {
    color: #a1a1aa !important;
  }
  html body.body--dark .q-tab--active {
    color: #2dd4bf !important;
  }
  html body.body--dark .q-tabs__content .q-tab__indicator {
    background-color: #2dd4bf !important;
  }
  html body.body--dark .q-field--outlined .q-field__control:before {
    border-color: #3f3f46 !important;
  }
  html body.body--dark .q-field__native,
  html body.body--dark .q-field__label,
  html body.body--dark .q-field__marginal {
    color: #d4d4d8 !important;
  }
  html body.body--dark .q-expansion-item {
    background-color: #18181b !important;
  }
  html body.body--dark .q-menu {
    background-color: #18181b !important;
    color: #f4f4f5 !important;
    border: 1px solid #27272a;
  }
  .ag-theme-balham, .ag-theme-quartz {
    --ag-border-color: #e4e4e7;
    --ag-header-background-color: #f4f4f5;
    --ag-header-foreground-color: #3f3f46;
    --ag-odd-row-background-color: #fafafa;
    --ag-font-size: 12px;
  }
  html body.body--dark .ag-theme-balham,
  html body.body--dark .ag-theme-quartz {
    --ag-background-color: #18181b;
    --ag-foreground-color: #e4e4e7;
    --ag-border-color: #27272a;
    --ag-header-background-color: #09090b;
    --ag-header-foreground-color: #a1a1aa;
    --ag-odd-row-background-color: #141417;
    --ag-row-hover-color: #27272a;
    --ag-selected-row-background-color: #134e4a;
    --ag-control-panel-background-color: #18181b;
    --ag-input-border-color: #3f3f46;
    --ag-secondary-foreground-color: #a1a1aa;
    --ag-data-color: #e4e4e7;
  }
  .tabular-nums { font-variant-numeric: tabular-nums; }
</style>
"""

_CLOZE_RE = re.compile(r"\{\{c\d+::(.*?)(?:::(.*?))?\}\}", re.DOTALL)
_SAFE_TAG_RE = re.compile(r"&lt;(/?)(b|i|u|strong|em|sub|sup|br\s*/?|ul|ol|li)&gt;", re.IGNORECASE)


def render_cloze_html(text: str) -> str:
    """Safely format Anki card text with highlighted cloze deletions and basic inline tags."""
    if not text:
        return "—"
    escaped = html.escape(str(text))
    # Restore a small allowlist of safe formatting tags if present in the source note
    escaped = _SAFE_TAG_RE.sub(lambda m: f"<{m.group(1)}{m.group(2).lower()}>", escaped)
    # Highlight {{c1::answer::hint}} cloze markers
    def _cloze_sub(m: re.Match[str]) -> str:
        ans = m.group(1)
        hint = m.group(2)
        if hint:
            return f'<span class="cloze-pill">{ans} <span class="cloze-hint">({hint})</span></span>'
        return f'<span class="cloze-pill">{ans}</span>'

    formatted = _CLOZE_RE.sub(_cloze_sub, escaped)
    return formatted.replace("\n", "<br>")


def clean_lecture_name(name: str) -> str:
    """Shorten repetitive top-level deck prefixes for compact table/chart display."""
    s = str(name or "").strip()
    if "::" in s:
        parts = s.split("::")
        if len(parts) > 1:
            return "::".join(parts[1:])
    return s


def clean_label(name: str) -> str:
    """Make tag-derived labels like '07_Cardiovascular' easier to scan."""
    return str(name or "").replace("_", " ").strip()


def system_sort_key(name: str) -> tuple[int, str]:
    """Sort First Aid system labels by their leading number (e.g. 01, 02, ..., 16)."""
    s = clean_label(name)
    m = re.match(r"^(\d+)", s)
    return (int(m.group(1)), s) if m else (999, s)


def stacked_bar_option(
    labels: list[str],
    covered: list[int],
    partial: list[int],
    none_cnt: list[int],
    horizontal: bool = False,
    dark: bool = False,
) -> dict[str, Any]:
    """Build a responsive ECharts stacked bar configuration for covered/partial/none counts."""
    label_color = "#a1a1aa" if dark else COLOR_SECONDARY
    muted_color = "#71717a" if dark else COLOR_MUTED
    axis_color = "#3f3f46" if dark else COLOR_BORDER
    split_color = "#27272a" if dark else "#f4f4f5"
    none_color = "#3f3f46" if dark else COLOR_NONE
    covered_color = "#22c55e" if dark else COLOR_COVERED
    partial_color = "#f59e0b" if dark else COLOR_PARTIAL

    cat_axis = {
        "type": "category",
        "data": labels,
        "axisLabel": {
            "color": label_color,
            "fontSize": 11,
            "interval": 0,
            "width": 135 if horizontal else 84,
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
            "name": "Covered",
            "type": "bar",
            "stack": "total",
            "data": covered,
            "itemStyle": {"color": covered_color},
            "barMaxWidth": 26,
        },
        {
            "name": "Partial",
            "type": "bar",
            "stack": "total",
            "data": partial,
            "itemStyle": {"color": partial_color},
            "barMaxWidth": 26,
        },
    ]
    if any(none_cnt):
        series.append(
            {
                "name": "Not Covered",
                "type": "bar",
                "stack": "total",
                "data": none_cnt,
                "itemStyle": {"color": none_color},
                "barMaxWidth": 26,
            }
        )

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
            "bottom": 12 if horizontal else 24,
            "containLabel": True,
        },
        "xAxis": val_axis if horizontal else cat_axis,
        "yAxis": cat_axis if horizontal else val_axis,
        "series": series,
    }


def kpi_card(title: str, value: str, sub: str = "", accent: str = COLOR_SECONDARY) -> None:
    """Render a compact, consistent KPI tile with a thin colored top accent."""
    with ui.element("div").classes(
        "app-surface border border-zinc-200 rounded px-3.5 py-2.5 flex flex-col gap-0.5 min-w-0"
    ).style(f"border-top: 2px solid {accent};"):
        ui.label(title).classes("text-[11px] font-medium text-zinc-500 uppercase truncate")
        ui.label(value).classes("text-2xl font-semibold text-zinc-900 leading-tight tabular-nums")
        if sub:
            ui.label(sub).classes("text-xs text-zinc-500 truncate")


def status_dot(label: str, state: str, tooltip_text: str):
    """Build a compact header status pill with dot indicator and tooltip."""
    color_map = {"on": "#22c55e", "off": "#ef4444", "checking": "#a1a1aa"}
    pill = ui.element("div").classes(
        "flex items-center gap-1.5 px-2.5 py-1 rounded bg-zinc-800 border border-zinc-700 text-xs text-zinc-200 whitespace-nowrap"
    )
    with pill:
        dot = ui.element("span").classes("inline-block w-2 h-2 rounded-full shrink-0").style(
            f"background-color: {color_map[state]};"
        )
        txt = ui.label(label).classes("text-xs font-medium")
    pill.tooltip(tooltip_text)
    return pill, dot, txt


def set_status_dot(dot: Any, txt: Any, label: str, ok: bool) -> None:
    """Update a header status pill to ON or OFF."""
    dot.style(f"background-color: {'#22c55e' if ok else '#ef4444'};")
    txt.set_text(f"{label}: {'ON' if ok else 'OFF'}")


def copy_to_clipboard(text: str, label: str = "Copied to clipboard") -> None:
    """Copy text to the user's browser clipboard and notify."""
    if not text:
        ui.notify("Nothing to copy.", type="warning")
        return
    js_text = json.dumps(text)
    ui.run_javascript(f"navigator.clipboard.writeText({js_text});")
    ui.notify(label, type="positive")
