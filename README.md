# anki_match

Maps in-house medical school Anki cards to AnKing Step 1 notes (and vice versa) so you can unsuspend what you've already learned, inspect coverage by system/lecture/yield, track live Anki study progress, and push matched in-house context into AnKing's `Lecture Notes` field.

## Pipeline

Run via `run.py --config <yaml> [--step <stage>] [--force] [--keep-intermediates]`.

1. **Embed (`stages/embed.py`):** Extracts notes from both `.apkg` decks, cleans HTML/cloze syntax, embeds with `Qwen/Qwen3-Embedding-4B`, and caches notes and vectors globally in `data/cache/` (`anking_*`, `inhouse_*`).
2. **Match (`stages/match.py`):** Filters by AnKing tags, yield rating, and optional in-house tags, then retrieves top-k candidate pairs via cosine similarity (with optional TF-IDF `keyword_weight` blending) and computes `term_overlap`. Supports bidirectional matching via `match.direction`: `anking_to_inhouse` (default) or `inhouse_to_anking`. Writes `matches_long.csv`.
3. **Rerank (`stages/rerank.py`):** Scores candidate pairs with `Qwen/Qwen3-Reranker-8B` (MPS-accelerated on Apple Silicon) using configurable direction-specific prompts. Writes `reranked_long.csv`, `coverage_reranked.csv`, and a stratified sample (`review_pairs_reranked.csv`) for hand-labeling.
4. **Judge (`stages/judge.py`):** Auto-accepts high-confidence pairs (`auto_accept_score`, `auto_accept_min_overlap`) and sends borderline pairs (up to `max_candidates` per note) to a local Ollama model (`medgemma2:26b`) for 3-way fact-level verification (`covered` / `partial` / `none`). Results are checkpointed in `judge_cache.jsonl`.
5. **Export (`stages/export.py`, `stages/export_by_lecture.py`):** Writes `covered.csv`, `partial.csv`, `not_covered.csv`, `tag_summary.csv`, and batched `unsuspend_covered.txt`, `unsuspend_partial.txt`, and `unsuspend_none.txt` search strings for Anki. When `export.by_lecture_enabled` is true (default), also exports per-lecture groupings under `by_lecture/` (`lecture_cards.csv`, `lecture_summary.csv`, `lecture_anking_tags.csv`, `unsuspend_by_lecture.txt`).
6. **Tune (`stages/tune.py`, on-demand):** Grid-searches score and `term_overlap` thresholds against a hand-labeled CSV to hit a target minimum precision.

## Web Dashboard (`app.py`)

A local **NiceGUI** control panel served at `http://127.0.0.1:8080`:

```bash
uv run python app.py
```

The header shows live Ollama and AnkiConnect status dots, a running-job indicator with Stop control, and a dark/light theme toggle. A shared collapsible **Live Output** terminal sits at the bottom of the page.

Five tabs cover the full workflow:
* **Pipeline (`dashboard/tabs/pipeline.py`):** Create new match configs (direction toggle, in-house tags, AnKing yield/system presets), run individual stages or a batch queue, and tune/visualize thresholds.
* **Explorer (`dashboard/tabs/explorer.py`):** Browse run CSVs, filter rows, copy Anki Browse `nid:` queries, export filtered CSVs, and inspect individual matches in a side-by-side Preview (rendered cloze HTML) / Raw dialog.
* **Analytics (`dashboard/tabs/analytics.py`):** Sub-tabs **Overview**, **Systems & Subjects**, and **Lectures** with KPI cards, stacked coverage bars, debounced filtering, ECharts breakdowns, and on-demand per-lecture exports (including remaining unmatched cards by lecture).
* **Progress (`dashboard/tabs/progress.py`):** Sub-tabs **Checklist & Sweep**, **Cross-Yield Matrix**, and **Resource Triage** for live Anki study-stage tracking (`suspended` / `unseen` / `young` / `mature`), bulk unsuspend previews/actions, a persistent checklist (`data/study_checklist.json`), progress snapshots (`data/progress_history.csv`), cross-run yield × system matrices, and third-party resource ranking (`B&B`, `Bootcamp`, `Sketchy`, `FirstAid`).
* **AnkiConnect (`dashboard/tabs/ankiconnect.py`):** Check live Anki stats (across all run notes or `inhouse_match` tag only), push matched notes to `Lecture Notes`, and trigger feedback/progress exports.

## Project Layout

```text
├── app.py                          # NiceGUI web dashboard (http://127.0.0.1:8080)
├── run.py                          # Pipeline CLI entrypoint
├── requirements.txt                # Python dependencies
├── configs/                        # Per-system / per-yield / directional YAML configs
│   ├── cardio_yield1.yaml / cardio_yield2.yaml
│   ├── pulm_yield1.yaml   / pulm_yield2.yaml
│   ├── gi_yield1.yaml     / gi_yield2.yaml
│   ├── msk_yield1.yaml    / msk_yield2.yaml
│   ├── biochem_yield1.yaml / biochem_yield2.yaml
│   ├── inhouse_to_anking_yield1.yaml / inhouse_to_anking_yield2.yaml
│   ├── block_cvs_vs_yield12.yaml
│   └── smoke.yaml
├── dashboard/
│   ├── state.py                    # Shared paths, theme tokens, async httpx helpers, session state
│   ├── components.py               # Reusable UI components, cloze renderer, chart options
│   └── tabs/
│       ├── pipeline.py             # Config builder, pipeline runner, batch queue, tuning
│       ├── explorer.py             # Match browser, Browse queries, detail dialog
│       ├── analytics.py            # Overview, Systems & Subjects, Lectures analytics
│       ├── progress.py             # Study checklist, cross-yield matrix, resource triage
│       └── ankiconnect.py          # Live Anki stats & script triggers
├── stages/
│   ├── embed.py                    # .apkg extraction, text cleaning, Qwen3 embeddings
│   ├── match.py                    # Bidirectional filtering, top-k search, TF-IDF & overlap
│   ├── rerank.py                   # Qwen3 cross-encoder reranking & stratified sample export
│   ├── judge.py                    # Local Ollama 3-way multi-candidate verification
│   ├── export.py                   # Bucket CSVs, tag summary, batched nid: queries
│   ├── export_by_lecture.py        # Per-lecture matched & remaining card exports
│   ├── tune.py                     # Threshold grid search on hand-labeled CSVs
│   ├── analytics.py                # First Aid system, subject, yield, and lecture stats
│   ├── anki_actions.py             # Async AnkiConnect bulk actions & checklist persistence
│   ├── study_progress.py           # Live study-stage classification, rollups & snapshots
│   └── resource_triage.py          # Third-party resource ranking (B&B, Bootcamp, Sketchy, FirstAid)
├── scripts/
│   ├── push_inhouse_to_anking.py   # Injects matched in-house HTML + reasoning into Lecture Notes
│   ├── export_study_feedback.py    # Pulls live study progress/flags from Anki to CSV/JSONL
│   ├── analyze_blocks.py           # Writes yield, First Aid system, and subject breakdown CSVs
│   └── visualize.py                # Plots KDE score separation by hand-labeled match class
└── data/                           # Gitignored
    ├── cache/                      # Shared embeddings, parsed notes, and lecture metadata
    ├── decks/                      # Source .apkg files
    ├── runs/<run_name>/            # Outputs, checkpoints, by_lecture/, and progress CSVs per run
    ├── study_checklist.json        # Persistent checklist state (Progress tab)
    └── progress_history.csv        # Append-only timestamped progress snapshots
```

## Setup

```bash
uv venv && source .venv/bin/activate
uv pip install -r requirements.txt
```

* Place your `.apkg` exports in `data/decks/`.
* Start Ollama locally with `medgemma2:26b` pulled for Stage 4 (`judge`).
* Install **AnkiConnect** (`2055492159`) in Anki Desktop for live progress, syncing, and `Lecture Notes` injection.

## CLI Usage

Run the full pipeline (`embed` → `match` → `rerank` → `judge` → `export`):

```bash
uv run python run.py --config configs/cardio_yield1.yaml
```

Run a single stage (`all`, `embed`, `match`, `rerank`, `judge`, `export`, `export_by_lecture`, `tune`), force recomputation, or keep intermediates:

```bash
uv run python run.py --config configs/cardio_yield1.yaml --step judge
uv run python run.py --config configs/cardio_yield1.yaml --step export --keep-intermediates
uv run python run.py --config configs/cardio_yield1.yaml --step export_by_lecture
uv run python run.py --config configs/smoke.yaml --force
```

Standalone threshold tuning and score-separation plotting:

```bash
uv run python stages/tune.py data/runs/yield1/review_pairs_reranked_labeled.csv --min-precision 0.90
uv run python scripts/visualize.py --csv data/runs/yield1/review_pairs_reranked_labeled.csv --no-show
```

Coverage breakdown by yield and `#AK_Step1_v12::#FirstAid::` system/subject (writes `yield_coverage.csv`, `block_coverage.csv`, `block_subject_breakdown.csv`, `block_yield_breakdown.csv`, and `block_subject_yield_breakdown.csv` into `data/runs/<run_name>/`):

```bash
uv run python scripts/analyze_blocks.py --run cardio_yield2
```

## AnkiConnect Workflow

1. **Unsuspend:** Copy queries from `data/runs/<run_name>/unsuspend_covered.txt` (and `unsuspend_partial.txt` or `by_lecture/unsuspend_by_lecture.txt`) into Anki's Browse bar, or use the **Progress** tab to preview and unsuspend directly via AnkiConnect.
2. **Inject In-House Context:** With Anki open, push matched in-house cards, bucket status, and judge reasoning into the AnkiHub-protected `Lecture Notes` field and tag notes with `inhouse_match::<run>::<bucket>`:
   ```bash
   uv run python scripts/push_inhouse_to_anking.py --run cardio_yield2
   ```
3. **Sync Study Progress & Feedback:** Pull live study stages (`suspended` / `unseen` / `young` / `mature`), reps, intervals, lapses, and flags back into `coverage_judged_feedback.csv`, `progress_by_category.csv`, `data/progress_history.csv`, and `judge_cache.jsonl`:
   ```bash
   uv run python scripts/export_study_feedback.py --run cardio_yield2
   uv run python scripts/export_study_feedback.py --all-runs
   ```
   Pass `--no-by-note-id` to query only cards tagged `inhouse_match::<run>::*`, or `--history-path <path>` to override the history CSV location.
