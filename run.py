"""
Pipeline entry point. Chains embed -> match -> rerank -> judge -> export, plus on-demand tune.

Examples:
  python run.py
  python run.py --step judge
  python run.py --step export --keep-intermediates
  python run.py --config configs/yield2.yaml --force
"""

import argparse
from pathlib import Path

import yaml

from stages import embed, export, export_by_lecture, judge, match, rerank, tune


def load_config(path):
    """Load and parse a YAML configuration file."""
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def main():
    """Parse CLI arguments and execute the requested pipeline stage(s)."""
    ap = argparse.ArgumentParser(description="AnKing vs in-house Anki matcher")
    ap.add_argument("--config", required=True, help="Path to YAML config (e.g. configs/cardio_yield1.yaml)")
    ap.add_argument(
        "--step",
        choices=["all", "embed", "match", "rerank", "judge", "export", "export_by_lecture", "tune"],
        default="all",
        help="Stage to run (default: all = embed -> match -> rerank -> judge -> export)",
    )
    ap.add_argument("--force", action="store_true", help="Recompute caches/judgments even if outputs exist")
    ap.add_argument("--keep-intermediates", action="store_true", help="Skip intermediate file cleanup in export")
    args = ap.parse_args()

    cfg = load_config(args.config)
    data_dir = Path(cfg["data_dir"])
    cache_dir = Path(cfg["cache_dir"])
    run_dir = data_dir / "runs" / cfg["run_name"]

    for d in (cache_dir, run_dir):
        d.mkdir(parents=True, exist_ok=True)

    print(f"Run: {cfg['run_name']} | Cache: {cache_dir.resolve()} | Output: {run_dir.resolve()}\n")

    steps = ["embed", "match", "rerank", "judge", "export"] if args.step == "all" else [args.step]
    for step in steps:
        print(f"==================== {step.upper()} ====================")
        if step == "embed":
            embed.run(cfg, cache_dir, force=args.force)
        elif step == "match":
            match.run(cfg, cache_dir, run_dir)
        elif step == "rerank":
            rerank.run(cfg, run_dir)
        elif step == "judge":
            judge.run(cfg, run_dir, force=args.force)
        elif step == "export":
            export.run(cfg, run_dir, keep_intermediates=args.keep_intermediates)
        elif step == "export_by_lecture":
            export_by_lecture.run(cfg, run_dir)
        elif step == "tune":
            tune.run(cfg, run_dir)
        print()


if __name__ == "__main__":
    main()