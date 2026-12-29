# anki_match

Maps in-house medical school Anki cards to High-Yield AnKing Step 1 notes so you can unsuspend what you've already learned—and see the matched in-house card inside AnKing's `Lecture Notes` field while reviewing.

## Pipeline

1. **Embed & Match (`stages/embed.py`, `stages/match.py`):** Embeds both decks with `Qwen/Qwen3-Embedding-4B` (cached in `data/cache/`) and retrieves top-k candidate pairs.
2. **Rerank (`stages/rerank.py`):** Scores candidate pairs with `Qwen/Qwen3-Reranker-8B` (MPS-accelerated on Apple Silicon).
3. **Judge (`stages/judge.py`):** Auto-accepts high-confidence pairs and sends borderline pairs to a local Ollama model (`medgemma2:26b`) for fact-level verification. Results are checkpointed in `judge_cache.jsonl`.
4. **Export (`stages/export.py`):** Writes bucketed CSVs (`covered.csv`, `partial.csv`, `not_covered.csv`), `tag_summary.csv`, and batched `unsuspend_*.txt` search strings for Anki.

## Project Layout

```text
├── configs/
│   ├── config.yaml             # Single source of truth for paths, models, and thresholds
│   └── smoke.yaml              # Fast subset config for testing
├── run.py                      # Pipeline CLI entrypoint
├── stages/                     # Core pipeline stages (embed, match, rerank, tune, judge, export)
├── scripts/
│   ├── push_inhouse_to_anking.py   # Injects matched in-house HTML + reasoning into AnKing Lecture Notes
│   ├── export_study_feedback.py    # Pulls suspend/keep/flag outcomes from Anki back to CSV/JSONL
│   ├── analyze_blocks.py           # Block & subject coverage breakdown (#FirstAid tags)
│   └── export_by_lecture.py        # Per-lecture match breakdown
└── data/                       # Gitignored
    ├── cache/                  # Shared embeddings & parsed note CSVs (anking_*, inhouse_*)
    ├── decks/                  # Source .apkg files
    ├── eval/                   # Labeled eval sets & study feedback
    └── runs/<run_name>/        # Outputs and checkpoints per run
```

## Setup

```bash
uv venv && source .venv/bin/activate
uv pip install -r requirements.txt
```

* Place your `.apkg` exports in `data/decks/`.
* Start Ollama locally with `medgemma2:26b` pulled for Stage 3.
* Install **AnkiConnect** (`2055492159`) in Anki Desktop for the review-side scripts.

## Usage

Run the full pipeline:
```bash
uv run python run.py --config configs/config.yaml
```

Run a single stage or smoke test:
```bash
uv run python run.py --config configs/config.yaml --step judge
uv run python run.py --config configs/smoke.yaml
```

## AnkiConnect Workflow

1. **Unsuspend:** Copy queries from `data/runs/<run_name>/unsuspend_covered.txt` (and `unsuspend_partial.txt`) into Anki's Browse bar.
2. **Inject In-House Context:** With Anki open, push matched in-house cards, bucket status, and judge reasoning into the AnkiHub-protected `Lecture Notes` field (and tag notes with `inhouse_match::<run>::<bucket>`):
   ```bash
   uv run python scripts/push_inhouse_to_anking.py
   ```
3. **Sync Study Feedback:** While reviewing, suspend bad matches (`@`) and optionally Red-flag (`Cmd+1`) false positives. Pull your decisions back into `coverage_judged.csv` and `judge_cache.jsonl`:
   ```bash
   uv run python scripts/export_study_feedback.py
   ```