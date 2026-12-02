"""
Pipeline entry point. Chains embed -> match -> rerank, plus on-demand tune.

Examples:
  python run.py
  python run.py --step match
  python run.py --config configs/gi.yaml --force
"""

import argparse
from pathlib import Path

import yaml

from stages import embed, match, rerank, tune


def load_config(path):
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def main():
    ap = argparse.ArgumentParser(description="AnKing vs in-house Anki matcher")
    ap.add_argument("--config", default="config.yaml", help="Path to YAML config")
    ap.add_argument(
        "--step",
        choices=["all", "embed", "match", "rerank", "tune"],
        default="all",
        help="Stage to run (default: all = embed -> match -> rerank)",
    )
    ap.add_argument("--force", action="store_true", help="Recompute even if outputs exist")
    args = ap.parse_args()

    cfg = load_config(args.config)
    data_dir = Path(cfg["data_dir"])
    anking_dir = data_dir / "anking_cache"
    run_dir = data_dir / "runs" / cfg["run_name"]
    anking_dir.mkdir(parents=True, exist_ok=True)
    run_dir.mkdir(parents=True, exist_ok=True)

    print(f"Run: {cfg['run_name']} | Output dir: {run_dir.resolve()}\n")

    steps = ["embed", "match", "rerank"] if args.step == "all" else [args.step]
    for step in steps:
        print(f"==================== {step.upper()} ====================")
        if step == "embed":
            embed.run(cfg, anking_dir, run_dir, force=args.force)
        elif step == "match":
            match.run(cfg, anking_dir, run_dir)
        elif step == "rerank":
            rerank.run(cfg, run_dir)
        elif step == "tune":
            tune.run(cfg, run_dir)
        print()


if __name__ == "__main__":
    main()
