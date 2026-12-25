"""Stage 3: LLM-as-a-Judge to purge covered false positives and rescue partial false negatives."""

import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
import urllib.request

import pandas as pd
import yaml
from tqdm import tqdm

SYSTEM_PROMPT = """You are a strict medical school flashcard matcher for USMLE Step 1.
You will be given:
1. An AnKing flashcard (the candidate card to unsuspend)
2. An in-house medical school flashcard (what the student already studied)

Decide if the in-house card teaches the EXACT same specific fact, mechanism, or answer tested by the AnKing card.

Return "same_fact" ONLY if a student who mastered the in-house card can answer the AnKing card without learning new material.
Return "different_fact" if:
- They share the same disease, drug, organ, or pathway, but test different details (e.g., treatment vs. mechanism, inheritance vs. presentation, diagnosis vs. definition).
- They test opposite conditions (e.g., neutropenia vs. neutrophilia).
- The in-house card is too vague to answer the specific AnKing question.

Respond ONLY with valid JSON in this exact format:
{"verdict": "same_fact" or "different_fact", "reason": "one-sentence explanation"}"""

RESPONSE_SCHEMA = {
    "type": "object",
    "properties": {
        "verdict": {"type": "string", "enum": ["same_fact", "different_fact"]},
        "reason": {"type": "string"},
    },
    "required": ["verdict", "reason"],
}


def build_user_prompt(anking_text: str, inhouse_text: str) -> str:
    return (
        f"AnKing card:\n{anking_text}\n\n"
        f"In-house card:\n{inhouse_text}\n\n"
        f"Does the in-house card teach the exact same specific fact tested by the AnKing card?"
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


def call_gemini(anking_text: str, inhouse_text: str, model: str, client) -> dict:
    from google.genai import types

    resp = client.models.generate_content(
        model=model,
        contents=build_user_prompt(anking_text, inhouse_text),
        config=types.GenerateContentConfig(
            system_instruction=SYSTEM_PROMPT,
            temperature=0.0,
            response_mime_type="application/json",
            response_schema=RESPONSE_SCHEMA,
        ),
    )
    return json.loads(resp.text)


def load_cache(cache_path: Path) -> dict[int, dict]:
    cache = {}
    if cache_path.exists():
        with open(cache_path, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    rec = json.loads(line)
                    cache[int(rec["anking_note_id"])] = rec
    return cache


def run(run_dir: Path, config_path: Path = Path("config.yaml")):
    run_dir = Path(run_dir)
    src = run_dir / "coverage_reranked.csv"
    if not src.exists():
        raise FileNotFoundError(f"Missing {src}")

    cfg = yaml.safe_load(open(config_path, "r", encoding="utf-8")).get("judge", {})
    backend = cfg.get("backend", "ollama")
    model = cfg.get("model", "gemma4:26b-mlx")
    ollama_url = cfg.get("ollama_url", "http://localhost:11434/api/chat")
    min_score = float(cfg.get("min_judge_score", 0.70))
    auto_accept = float(cfg.get("auto_accept_score", 0.995))
    auto_overlap = float(cfg.get("auto_accept_min_overlap", 0.18))
    rejected_bucket = cfg.get("rejected_bucket", "none")
    max_workers = int(cfg.get("max_workers", 1))

    df = pd.read_csv(src)
    anking_col = "anking_text" if "anking_text" in df.columns else "anking"
    inhouse_col = "inhouse_text" if "inhouse_text" in df.columns else "inhouse"

    cache_path = run_dir / "judge_cache.jsonl"
    cache = load_cache(cache_path)

    # Identify rows to judge
    is_auto = (df["rerank_score"] >= auto_accept) & (df["term_overlap"] >= auto_overlap)
    needs_judge = (df["rerank_score"] >= min_score) & (~is_auto)
    to_judge = df[needs_judge].copy()
    pending = to_judge[~to_judge["anking_note_id"].astype(int).isin(cache)]

    print(
        f"Total notes: {len(df)} | Auto-accepted (>={auto_accept}): {int(is_auto.sum())} | "
        f"In judge window: {len(to_judge)} | Cached: {len(to_judge) - len(pending)} | "
        f"Pending: {len(pending)}"
    )

    gemini_client = None
    if backend == "gemini" and len(pending) > 0:
        from google import genai
        gemini_client = genai.Client(api_key=os.environ.get("GEMINI_API_KEY"))

    def _judge_row(row):
        nid = int(row["anking_note_id"])
        try:
            if backend == "ollama":
                res = call_ollama(str(row[anking_col]), str(row[inhouse_col]), model, ollama_url)
            elif backend == "gemini":
                res = call_gemini(str(row[anking_col]), str(row[inhouse_col]), model, gemini_client)
            else:
                raise ValueError(f"Unknown backend: {backend}")
            return {
                "anking_note_id": nid,
                "verdict": res["verdict"],
                "reason": res.get("reason", ""),
            }
        except Exception as e:
            return {"anking_note_id": nid, "verdict": "error", "reason": str(e)}

    if len(pending) > 0:
        rows = [row for _, row in pending.iterrows()]
        with open(cache_path, "a", encoding="utf-8") as cf:
            with ThreadPoolExecutor(max_workers=max_workers) as ex:
                futures = [ex.submit(_judge_row, r) for r in rows]
                for fut in tqdm(as_completed(futures), total=len(futures), desc=f"Judging ({backend}:{model})"):
                    rec = fut.result()
                    if rec["verdict"] != "error":
                        cache[rec["anking_note_id"]] = rec
                        cf.write(json.dumps(rec) + "\n")
                        cf.flush()
                    else:
                        print(f"\n[WARN] nid={rec['anking_note_id']} failed: {rec['reason']}")

    # Apply verdicts and compute diff
    old_buckets = df["bucket"].copy()
    verdicts, reasons, new_buckets = [], [], []

    for idx, row in df.iterrows():
        nid = int(row["anking_note_id"])
        if is_auto.loc[idx]:
            verdicts.append("auto_accepted")
            reasons.append(f"rerank_score >= {auto_accept}")
            new_buckets.append("covered")
        elif nid in cache:
            v = cache[nid]["verdict"]
            verdicts.append(v)
            reasons.append(cache[nid]["reason"])
            new_buckets.append("covered" if v == "same_fact" else rejected_bucket)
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
    print(f"Purged covered FPs: {purged} | Rescued partial/none FNs: {rescued}")
    print("\nFinal bucket counts:")
    print(df["bucket"].value_counts())


if __name__ == "__main__":
    target_dir = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("data/runs/yield1")
    run(target_dir)