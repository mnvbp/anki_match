"""Stage 3: Local Ollama LLM-as-a-Judge (multi-candidate, study-ready 3-way)."""

import argparse
import json
import re
from pathlib import Path

import httpx
import pandas as pd
import yaml
from tqdm import tqdm

SYSTEM_PROMPT = """You are evaluating whether a medical student's existing in-house flashcards make them ready to study a target AnKing Step 1 card.

You will be given:
1. A target AnKing flashcard
2. Up to 5 top-ranked in-house flashcards (ranks 1–5)

Classify the combined coverage across ALL provided in-house candidates using one label:
- "covered": The in-house card(s) teach the core fact tested by the AnKing note (paraphrasing allowed), OR teach the underlying anatomy/physiology/biochemistry such that any extra detail in the AnKing note is just a minor clinical tie-in, corollary, mnemonic, or Extra-field detail.
- "partial": The in-house card(s) give direct scaffolding for the AnKing card, including:
  * Opposite or paired conditions on the exact same concept/axis (e.g., neutropenia vs. neutrophilia, hyperkalemia vs. hypokalemia, sympathetic vs. parasympathetic).
  * The same specific disease, drug, or pathway, where AnKing tests a different detail (e.g., treatment vs. mechanism, diagnostic pitfall vs. MOA, missing numeric cutoff).
- "none": The in-house card(s) describe a DIFFERENT disease, drug, structure, or receptor that only shares keywords or organ location (e.g., Turner mosaicism vs. Down mosaicism; vomiting center vs. central chemoreceptors), or are too vague to help learn the card.

Ignore generic Extra-field fluff (mnemonics, image credits, rare associations) when deciding if the core fact is covered.

Return strict JSON only:
{"label": "covered" | "partial" | "none", "supporting_ranks": [1], "reason": "one short sentence"}"""

VALID_LABELS = {"covered", "partial", "none"}


def build_user_prompt(anking_text: str, candidates: list[dict]) -> str:
    blocks = []
    for c in candidates:
        tags_line = f"\nTags: {c['tags']}" if c["tags"] else ""
        blocks.append(
            f"[Rank {c['rank']} | score={c['score']:.3f}]\n{c['text']}{tags_line}"
        )
    cand_text = "\n\n".join(blocks)
    return (
        f"Target AnKing card:\n{anking_text}\n\n"
        f"In-house candidate cards:\n{cand_text}\n\n"
        f"Classify combined coverage across ALL listed candidates as covered, partial, or none."
    )


def _parse_json_response(content: str) -> dict:
    text = content.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text, flags=re.DOTALL).strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        m = re.search(r"\{.*\}", text, flags=re.DOTALL)
        if m:
            return json.loads(m.group(0))
        raise


def call_ollama(
    client: httpx.Client,
    anking_text: str,
    candidates: list[dict],
    model: str,
    url: str,
    num_predict: int = 512,
    think: bool | str = False,
    retries: int = 1,
) -> dict:
    payload = {
        "model": model,
        "stream": False,
        "think": think,
        "keep_alive": "15m",
        "format": "json",
        "options": {
            "temperature": 0.0,
            "num_ctx": 4096,
            "num_predict": num_predict,
            "repeat_penalty": 1.1,
        },
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": build_user_prompt(anking_text, candidates)},
        ],
    }
    last_err: Exception | None = None
    for _ in range(retries + 1):
        try:
            resp = client.post(url, json=payload)
            resp.raise_for_status()
            data = resp.json()
            return _parse_json_response(data["message"]["content"])
        except Exception as e:
            last_err = e
    assert last_err is not None
    raise last_err


def load_cache(cache_path: Path, expected_key: str) -> dict[int, dict]:
    cache = {}
    if not cache_path.exists():
        return cache
    with open(cache_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            if rec.get("cache_key") == expected_key and rec.get("label") in VALID_LABELS:
                cache[int(rec["anking_note_id"])] = rec
    return cache


def build_candidate_map(
    long_path: Path,
    judge_ids: set[int],
    max_candidates: int,
    cand_min_score: float,
) -> dict[int, list[dict]]:
    ldf = pd.read_csv(long_path)
    inhouse_col = "inhouse_text" if "inhouse_text" in ldf.columns else "inhouse"
    tags_col = "inhouse_tags" if "inhouse_tags" in ldf.columns else None

    sub = (
        ldf[
            ldf["anking_note_id"].astype(int).isin(judge_ids)
            & (ldf["rerank_rank"] <= max_candidates)
            & (ldf["rerank_score"] > cand_min_score)
        ]
        .sort_values(["anking_note_id", "rerank_rank"])
    )

    cand_map: dict[int, list[dict]] = {}
    for row in sub.itertuples(index=False):
        nid = int(row.anking_note_id)
        tag_val = getattr(row, tags_col) if tags_col else None
        cand_map.setdefault(nid, []).append(
            {
                "rank": int(row.rerank_rank),
                "score": float(row.rerank_score),
                "overlap": float(row.term_overlap),
                "text": str(getattr(row, inhouse_col)),
                "tags": str(tag_val).strip() if tag_val is not None and pd.notna(tag_val) else "",
            }
        )
    return cand_map


def run(cfg: dict, run_dir: Path, force: bool = False):
    jc = cfg["judge"]
    if not jc["enabled"]:
        print("Stage 3 judge disabled in config. Skipping.")
        return

    run_dir = Path(run_dir)
    src = run_dir / "coverage_reranked.csv"
    long_src = run_dir / "reranked_long.csv"
    if not src.exists():
        raise FileNotFoundError(f"Missing {src}")

    model = jc["model"]
    ollama_url = jc["ollama_url"]
    prompt_ver = jc["prompt_version"]
    cache_key = f"{model}:{prompt_ver}"
    timeout = float(jc["timeout"])
    num_predict = int(jc["num_predict"])
    think = jc["think"]

    min_score = float(jc["min_judge_score"])
    auto_accept = float(jc["auto_accept_score"])
    auto_overlap = float(jc["auto_accept_min_overlap"])
    guard_below = float(jc["low_score_guard_below"])
    guard_overlap = float(jc["low_score_min_overlap"])
    max_candidates = int(jc["max_candidates"])
    cand_min_score = float(jc["cand_min_score"])

    df = pd.read_csv(src)
    anking_col = "anking_text" if "anking_text" in df.columns else "anking"
    inhouse_col = "inhouse_text" if "inhouse_text" in df.columns else "inhouse"
    tags_col = "inhouse_tags" if "inhouse_tags" in df.columns else None

    cache_path = run_dir / "judge_cache.jsonl"
    if force and cache_path.exists():
        cache_path.unlink()
    cache = load_cache(cache_path, cache_key)

    is_auto = (df["rerank_score"] >= auto_accept) & (df["term_overlap"] >= auto_overlap)
    needs_judge = (df["rerank_score"] >= min_score) & (~is_auto)
    to_judge = df[needs_judge].copy()
    pending = to_judge[~to_judge["anking_note_id"].astype(int).isin(cache)]

    judge_ids = set(pending["anking_note_id"].astype(int).tolist())
    if judge_ids:
        if not long_src.exists():
            raise FileNotFoundError(f"Missing {long_src}; re-run rerank stage to generate candidate list.")
        cand_map = build_candidate_map(long_src, judge_ids, max_candidates, cand_min_score)
    else:
        cand_map = {}

    print(
        f"Total notes: {len(df)} | Auto-accepted (>={auto_accept}): {int(is_auto.sum())} | "
        f"In judge window: {len(to_judge)} | Cached ({cache_key}): {len(to_judge) - len(pending)} | "
        f"Pending: {len(pending)}"
    )

    if len(pending) > 0:
        with (
            httpx.Client(timeout=timeout) as client,
            open(cache_path, "a", encoding="utf-8") as cf,
        ):
            for _, row in tqdm(pending.iterrows(), total=len(pending), desc=f"Judging ({model})"):
                nid = int(row["anking_note_id"])
                candidates = cand_map.get(nid)
                if not candidates:
                    # Fallback to rank #1 row from coverage_reranked.csv
                    tags = str(row[tags_col]).strip() if tags_col and pd.notna(row[tags_col]) else ""
                    candidates = [
                        {
                            "rank": 1,
                            "score": float(row["rerank_score"]),
                            "overlap": float(row["term_overlap"]),
                            "text": str(row[inhouse_col]),
                            "tags": tags,
                        }
                    ]

                try:
                    res = call_ollama(
                        client,
                        str(row[anking_col]),
                        candidates,
                        model,
                        ollama_url,
                        num_predict=num_predict,
                        think=think,
                    )
                    label = str(res.get("label", "")).strip().lower()
                    if label not in VALID_LABELS:
                        print(f"\n[WARN] nid={nid} invalid label: {label}")
                        continue

                    sup_ranks = res.get("supporting_ranks", [1])
                    if not isinstance(sup_ranks, list):
                        sup_ranks = [1]
                    sup_overlaps = [c["overlap"] for c in candidates if c["rank"] in sup_ranks]
                    max_sup_overlap = max(sup_overlaps) if sup_overlaps else float(row["term_overlap"])

                    rec = {
                        "anking_note_id": nid,
                        "cache_key": cache_key,
                        "label": label,
                        "supporting_ranks": sup_ranks,
                        "max_support_overlap": max_sup_overlap,
                        "n_candidates": len(candidates),
                        "reason": res.get("reason", ""),
                    }
                    cache[nid] = rec
                    cf.write(json.dumps(rec) + "\n")
                    cf.flush()
                except Exception as e:
                    print(f"\n[WARN] nid={nid} failed: {e}")

    old_buckets = df["bucket"].copy()
    verdicts, reasons, new_buckets, sup_col = [], [], [], []
    guarded = 0

    for idx, row in df.iterrows():
        nid = int(row["anking_note_id"])
        if is_auto.loc[idx]:
            verdicts.append("auto_accepted")
            reasons.append(f"rerank_score >= {auto_accept}")
            new_buckets.append("covered")
            sup_col.append("1")
        elif nid in cache:
            rec = cache[nid]
            lbl = rec["label"]
            r = rec["reason"]
            ranks_str = ",".join(str(x) for x in rec.get("supporting_ranks", [1]))
            sup_overlap = float(rec.get("max_support_overlap", row["term_overlap"]))

            if lbl == "covered":
                if row["rerank_score"] < guard_below and sup_overlap < guard_overlap:
                    verdicts.append("downgraded_low_overlap")
                    reasons.append(f"[overlap<{guard_overlap}] {r}")
                    new_buckets.append("partial")
                    guarded += 1
                else:
                    verdicts.append(lbl)
                    reasons.append(r)
                    new_buckets.append("covered")
            elif lbl == "partial":
                verdicts.append(lbl)
                reasons.append(r)
                new_buckets.append("partial")
            else:
                verdicts.append(lbl)
                reasons.append(r)
                new_buckets.append("none")
            sup_col.append(ranks_str)
        else:
            verdicts.append("skipped")
            reasons.append("")
            new_buckets.append("none")
            sup_col.append("")

    df["bucket_before_judge"] = old_buckets
    df["judge_verdict"] = verdicts
    df["judge_supporting_ranks"] = sup_col
    df["judge_reason"] = reasons
    df["bucket"] = new_buckets

    out_path = run_dir / "coverage_judged.csv"
    df.to_csv(out_path, index=False)

    purged = int(((old_buckets == "covered") & (df["bucket"] != "covered")).sum())
    rescued = int(((old_buckets != "covered") & (df["bucket"] == "covered")).sum())
    print(f"\nWrote {out_path}")
    print(f"Purged covered FPs: {purged} | Rescued FNs: {rescued} | Downgraded by overlap guard: {guarded}")
    print("\nFinal bucket counts:")
    print(df["bucket"].value_counts())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run Stage 3 LLM judge standalone.")
    parser.add_argument("--config", required=True, help="Path to YAML config (e.g. configs/yield1.yaml)")
    parser.add_argument("--run-dir", default=None, help="Optional override for run directory")
    parser.add_argument("--force", action="store_true", help="Ignore existing judge_cache.jsonl")
    args = parser.parse_args()

    cfg = yaml.safe_load(open(args.config, "r", encoding="utf-8"))
    target_dir = Path(args.run_dir) if args.run_dir else Path(cfg["data_dir"]) / "runs" / cfg["run_name"]
    run(cfg, target_dir, force=args.force)