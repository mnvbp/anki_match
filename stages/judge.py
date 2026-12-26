"""Stage 3: Local Ollama LLM-as-a-Judge to purge covered false positives and rescue false negatives."""

import json
import sys
import urllib.request
from pathlib import Path

import pandas as pd
import yaml
from tqdm import tqdm

SYSTEM_PROMPT = """You are a strict medical school flashcard matcher for USMLE Step 1.
You will be given:
1. An AnKing flashcard (the candidate card to unsuspend)
2. An in-house medical school flashcard (what the student already studied)

Decide if the in-house card teaches the EXACT same specific fact, mechanism, or answer tested by the AnKing card.

STRICT CLOSED-WORLD RULE:
Judge ONLY the literal text of both cards. Do NOT use outside medical knowledge to bridge unmentioned drugs, diseases, receptors, enzymes, or organs.
- Example: If the in-house card discusses general beta-1 effects and the AnKing card asks specifically about Dobutamine, they are NOT "same_fact".
- Example: If the in-house card discusses GI SGLT1 and the AnKing card asks about renal PCT reabsorption, they are NOT "same_fact".

Verdicts:
- "same_fact": A student who mastered ONLY the literal in-house card can answer the AnKing card without learning new material.
- "partial_overlap": They share the same specific disease, drug, or pathway and overlap meaningfully, but the AnKing card tests an extra or narrower detail not explicitly stated in the in-house card.
- "different_fact": They test different aspects (e.g., treatment vs. mechanism, inheritance vs. presentation), opposite conditions (e.g., neutropenia vs. neutrophilia), or different organs/drugs.

Respond ONLY with valid JSON in this exact format:
{"verdict": "same_fact" | "partial_overlap" | "different_fact", "reason": "one-sentence explanation"}"""

VALID_VERDICTS = {"same_fact", "partial_overlap", "different_fact"}


def build_user_prompt(anking_text: str, inhouse_text: str) -> str:
    return (
        f"AnKing card:\n{anking_text}\n\n"
        f"In-house card:\n{inhouse_text}\n\n"
        f"Does the literal text of the in-house card teach the exact same specific fact tested by the AnKing card?"
    )


def call_ollama(anking_text: str, inhouse_text: str, model: str, url: str) -> dict:
    payload = {
        "model": model,
        "stream": False,
        "think": False,
        "keep_alive": "15m",
        "format": "json",
        "options": {
            "temperature": 0.0,
            "num_ctx": 4096,
            "num_predict": 256,
            "repeat_penalty": 1.1,
        },
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": build_user_prompt(anking_text, inhouse_text)},
        ],
    }
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=30) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    return json.loads(data["message"]["content"])


def load_cache(cache_path: Path, expected_key: str) -> dict[int, dict]:
    cache = {}
    if not cache_path.exists():
        return cache
    with open(cache_path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rec = json.loads(line)
                if rec.get("cache_key") == expected_key and rec.get("verdict") in VALID_VERDICTS:
                    cache[int(rec["anking_note_id"])] = rec
    return cache


def run(cfg: dict, run_dir: Path, force: bool = False):
    jc = cfg.get("judge", {})
    if not jc.get("enabled", True):
        print("Stage 3 judge disabled in config. Skipping.")
        return

    run_dir = Path(run_dir)
    src = run_dir / "coverage_reranked.csv"
    if not src.exists():
        raise FileNotFoundError(f"Missing {src}")

    model = jc.get("model", "medgemma2:26b")
    ollama_url = jc.get("ollama_url", "http://localhost:11434/api/chat")
    prompt_ver = jc.get("prompt_version", "v2_closed_world_3way")
    cache_key = f"{model}:{prompt_ver}"

    min_score = float(jc.get("min_judge_score", 0.70))
    auto_accept = float(jc.get("auto_accept_score", 0.995))
    auto_overlap = float(jc.get("auto_accept_min_overlap", 0.18))
    guard_below = float(jc.get("low_score_guard_below", 0.80))
    guard_overlap = float(jc.get("low_score_min_overlap", 0.10))

    df = pd.read_csv(src)
    anking_col = "anking_text" if "anking_text" in df.columns else "anking"
    inhouse_col = "inhouse_text" if "inhouse_text" in df.columns else "inhouse"

    cache_path = run_dir / "judge_cache.jsonl"
    if force and cache_path.exists():
        cache_path.unlink()
    cache = load_cache(cache_path, cache_key)

    is_auto = (df["rerank_score"] >= auto_accept) & (df["term_overlap"] >= auto_overlap)
    needs_judge = (df["rerank_score"] >= min_score) & (~is_auto)
    to_judge = df[needs_judge].copy()
    pending = to_judge[~to_judge["anking_note_id"].astype(int).isin(cache)]

    print(
        f"Total notes: {len(df)} | Auto-accepted (>={auto_accept}): {int(is_auto.sum())} | "
        f"In judge window: {len(to_judge)} | Cached ({cache_key}): {len(to_judge) - len(pending)} | "
        f"Pending: {len(pending)}"
    )

    if len(pending) > 0:
        with open(cache_path, "a", encoding="utf-8") as cf:
            for _, row in tqdm(pending.iterrows(), total=len(pending), desc=f"Judging ({model})"):
                nid = int(row["anking_note_id"])
                try:
                    res = call_ollama(str(row[anking_col]), str(row[inhouse_col]), model, ollama_url)
                    verdict = str(res.get("verdict", "")).strip()
                    if verdict not in VALID_VERDICTS:
                        print(f"\n[WARN] nid={nid} invalid verdict: {verdict}")
                        continue
                    rec = {
                        "anking_note_id": nid,
                        "cache_key": cache_key,
                        "verdict": verdict,
                        "reason": res.get("reason", ""),
                    }
                    cache[nid] = rec
                    cf.write(json.dumps(rec) + "\n")
                    cf.flush()
                except Exception as e:
                    print(f"\n[WARN] nid={nid} failed: {e}")

    old_buckets = df["bucket"].copy()
    verdicts, reasons, new_buckets = [], [], []
    guarded = 0

    for idx, row in df.iterrows():
        nid = int(row["anking_note_id"])
        if is_auto.loc[idx]:
            verdicts.append("auto_accepted")
            reasons.append(f"rerank_score >= {auto_accept}")
            new_buckets.append("covered")
        elif nid in cache:
            v = cache[nid]["verdict"]
            r = cache[nid]["reason"]
            if v == "same_fact":
                if row["rerank_score"] < guard_below and row["term_overlap"] < guard_overlap:
                    verdicts.append("downgraded_low_overlap")
                    reasons.append(f"[overlap<{guard_overlap}] {r}")
                    new_buckets.append("partial")
                    guarded += 1
                else:
                    verdicts.append(v)
                    reasons.append(r)
                    new_buckets.append("covered")
            elif v == "partial_overlap":
                verdicts.append(v)
                reasons.append(r)
                new_buckets.append("partial")
            else:
                verdicts.append(v)
                reasons.append(r)
                new_buckets.append("none")
        else:
            verdicts.append("skipped")
            reasons.append("")
            new_buckets.append("none")

    df["bucket_before_judge"] = old_buckets
    df["judge_verdict"] = verdicts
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
    cfg = yaml.safe_load(open("config.yaml", "r", encoding="utf-8"))
    target_dir = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(cfg["data_dir"]) / "runs" / cfg["run_name"]
    run(cfg, target_dir)