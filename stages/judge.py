"""Judge stage: verify borderline matches with a local Ollama LLM (multi-candidate, 3-way)."""

import json
import re
from pathlib import Path

import httpx
import pandas as pd
from tqdm import tqdm

#SYSTEM_PROMPT = """You are evaluating whether a medical student's existing in-house flashcards make them ready to study a target AnKing Step 1 card.
#
#You will be given:
#1. A target AnKing flashcard
#2. Up to 5 top-ranked in-house flashcards (ranks 1–5)
#
#Classify the combined coverage across ALL provided in-house candidates using one label:
#- "covered": The in-house card(s) teach the core fact tested by the AnKing note (paraphrasing allowed), OR teach the underlying anatomy/physiology/biochemistry such that any extra detail in the AnKing note is just a minor clinical tie-in, corollary, mnemonic, or Extra-field detail.
#- "partial": The in-house card(s) give direct scaffolding for the AnKing card, including:
#  * Opposite or paired conditions on the exact same concept/axis (e.g., neutropenia vs. neutrophilia, hyperkalemia vs. hypokalemia, sympathetic vs. parasympathetic).
#  * The same specific disease, drug, or pathway, where AnKing tests a different detail (e.g., treatment vs. mechanism, diagnostic pitfall vs. MOA, missing numeric cutoff).
#- "none": The in-house card(s) describe a DIFFERENT disease, drug, structure, or receptor that only shares keywords or organ location (e.g., Turner mosaicism vs. Down mosaicism; vomiting center vs. central chemoreceptors), or are too vague to help learn the card.
#
#Ignore generic Extra-field fluff (mnemonics, image credits, rare associations) when deciding if the core fact is covered.
#
#Return strict JSON only:
#{"label": "covered" | "partial" | "none", "supporting_ranks": [1], "reason": "one short sentence"}"""
#SYSTEM_PROMPT = """You are a strict medical school flashcard matcher for USMLE Step 1.
#You will be given:
#1. An AnKing flashcard (the candidate card to unsuspend)
#2. An in-house medical school flashcard (what the student already studied)

#Decide if the in-house card teaches the EXACT same specific fact, mechanism, or answer tested by the AnKing card.

#Return "same_fact" ONLY if a student who mastered the in-house card can answer the AnKing card without learning new material.
#Return "different_fact" if:
#- They share the same disease, drug, organ, or pathway, but test different details (e.g., treatment vs. mechanism, inheritance vs. presentation, diagnosis vs. definition).
#- They test opposite conditions (e.g., neutropenia vs. neutrophilia).
#- The in-house card is too vague to answer the specific AnKing question.

#Respond ONLY with valid JSON in this exact format:
#{"verdict": "same_fact" or "different_fact", "reason": "one-sentence explanation"}"""

SYSTEM_PROMPT = """You are evaluating whether a medical student's existing in-house flashcards cover the core fact tested by a target AnKing Step 1 card.

You will be given:
1. A target AnKing flashcard (the candidate card to unsuspend)
2. Up to 5 top-ranked in-house flashcards (ranks 1–5) the student already studied

TERMINOLOGY EQUIVALENCE:
In-house lectures often use different wording than AnKing. Treat medical synonyms, anatomical/biochemical aliases, eponyms vs. descriptive names, and standard abbreviations as IDENTICAL concepts (e.g., LAD = anterior interventricular artery; pectinate line = dentate line; type II pneumocyte = great alveolar cell; vitamin B3 = niacin; beta-blocker = beta-adrenergic antagonist). Do NOT downgrade to "partial" or "none" just because terminology or phrasing differs, as long as both cards refer to the exact same underlying entity or concept.

Classify combined coverage across ALL provided in-house candidates using one label:

- "covered": The in-house card(s) teach the core fact tested by the AnKing card (synonyms, paraphrasing, reverse Q&A direction, or combining multiple ranks allowed).
  * Mark "covered" even if the in-house card is much shorter/terser (e.g., list or image-label style) than AnKing.
  * Mark "covered" if AnKing wraps an already-taught anatomy, embryology, or physiology fact in a standard clinical cue or Extra-field pearl (e.g., testing the nerve/vessel/derivative itself).
  * Do NOT downgrade to "partial" for terminology differences, mnemonics, image credits, or Extra-field context.

- "partial": The in-house card(s) explicitly teach the SAME specific disease, drug, structure, or pathway, OR cover part of a multi-part AnKing card, but AnKing's core tested answer requires a specific unlearned detail (e.g., drug treatment when only mechanism was taught, a specific diagnostic cutoff, an unmentioned pathology/side effect, or an opposite/paired state on the exact same axis like neutropenia vs. neutrophilia).

- "none": The in-house card(s) teach a DIFFERENT disease, drug, receptor, or anatomical structure—even if the names sound similar or share an organ system (e.g., type I vs. type II pneumocytes; muscarinic vs. nicotinic)—OR require outside clinical leaps from normal physiology to an unmentioned disease/drug.

Calibration examples:
1. AnKing tests "Serratus anterior is innervated by the long thoracic nerve (C5-C7); injury causes winged scapula." In-house says "Serratus anterior: long thoracic n. (C5-C7)." -> "covered" (core anatomy fact is taught; do not hedge to partial).
2. AnKing tests "The pectinate line separates visceral (endoderm) from somatic (ectoderm) anal canal." In-house says "Dentate line divides upper endodermal anal canal from lower ectodermal portion." -> "covered" (synonymous terminology for the exact same anatomical landmark).
3. AnKing tests "First-line treatment for acute gout is NSAIDs/colchicine." In-house says "Gout is caused by monosodium urate crystal deposition." -> "partial" (same disease, different tested detail: treatment vs. pathophysiology).
4. AnKing tests "Hypokalemia causes flattened T waves and U waves." In-house says "Hyperkalemia causes peaked T waves." -> "partial" (paired opposite on exact same axis).
5. AnKing tests "Beta-blockers decrease mortality in HFrEF." In-house says "Beta-1 receptors on the SA node increase heart rate." -> "none" (normal physiology does not cover an unmentioned drug/disease indication).

Return strict JSON only:
{"label": "covered" | "partial" | "none", "supporting_ranks": [1], "reason": "one short sentence"}"""

SYSTEM_PROMPT_INHOUSE_TO_ANKING = """You are evaluating whether up to 5 candidate AnKing Step 1 flashcards cover the core fact tested by a target in-house medical school flashcard.

You will be given:
1. A target in-house medical school flashcard (from a block/lecture the student is studying)
2. Up to 5 top-ranked AnKing Step 1 candidate flashcards (ranks 1–5) across all systems

TERMINOLOGY EQUIVALENCE:
In-house lectures often use different wording than AnKing. Treat medical synonyms, anatomical/biochemical aliases, eponyms vs. descriptive names, and standard abbreviations as IDENTICAL concepts (e.g., LAD = anterior interventricular artery; pectinate line = dentate line; type II pneumocyte = great alveolar cell; vitamin B3 = niacin; beta-blocker = beta-adrenergic antagonist). Do NOT downgrade to "partial" or "none" just because terminology or phrasing differs, as long as both cards refer to the exact same underlying entity or concept.

Classify combined coverage across ALL provided AnKing candidates using one label:

- "covered": The AnKing card(s) teach the core fact tested by the in-house card (synonyms, paraphrasing, reverse Q&A direction, or combining multiple ranks allowed).
  * Mark "covered" even if the wording or format differs from the in-house card.
  * Do NOT downgrade to "partial" for terminology differences, mnemonics, image credits, or Extra-field context.

- "partial": The AnKing card(s) explicitly teach the SAME specific disease, drug, structure, or pathway, OR cover part of a multi-part in-house card, but the in-house card's core tested answer requires a specific detail not tested in those AnKing cards (e.g., treatment vs. mechanism, missing numeric cutoff, or an opposite/paired state on the exact same axis like neutropenia vs. neutrophilia).

- "none": The AnKing card(s) teach a DIFFERENT disease, drug, receptor, or anatomical structure—even if the names sound similar or share an organ system—OR only overlap superficially on generic keywords.

Return strict JSON only:
{"label": "covered" | "partial" | "none", "supporting_ranks": [1], "reason": "one short sentence"}"""

VALID_LABELS = {"covered", "partial", "none"}


def build_user_prompt(
    target_text: str,
    candidates: list[dict],
    direction: str = "anking_to_inhouse",
) -> str:
    """Format a target note and its ranked candidate notes into a judge prompt."""
    blocks = []
    for c in candidates:
        tags_line = f"\nTags: {c['tags']}" if c["tags"] else ""
        blocks.append(
            f"[Rank {c['rank']} | score={c['score']:.3f}]\n{c['text']}{tags_line}"
        )
    cand_text = "\n\n".join(blocks)
    if direction == "inhouse_to_anking":
        return (
            f"Target in-house card:\n{target_text}\n\n"
            f"AnKing candidate cards:\n{cand_text}\n\n"
            f"Classify combined coverage across ALL listed candidates as covered, partial, or none."
        )
    return (
        f"Target AnKing card:\n{target_text}\n\n"
        f"In-house candidate cards:\n{cand_text}\n\n"
        f"Classify combined coverage across ALL listed candidates as covered, partial, or none."
    )


def _parse_json_response(content: str) -> dict:
    """Extract and parse a JSON object from an LLM response, stripping code fences if present."""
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
    target_text: str,
    candidates: list[dict],
    model: str,
    url: str,
    num_predict: int = 512,
    think: bool | str = False,
    retries: int = 1,
    direction: str = "anking_to_inhouse",
) -> dict:
    """Query the local Ollama chat endpoint with retries and return the parsed JSON verdict."""
    system_prompt = (
        SYSTEM_PROMPT_INHOUSE_TO_ANKING
        if direction == "inhouse_to_anking"
        else SYSTEM_PROMPT
    )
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
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": build_user_prompt(target_text, candidates, direction=direction)},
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


def load_cache(
    cache_path: Path,
    expected_key: str,
    id_col: str = "anking_note_id",
) -> dict[int, dict]:
    """Load cached judge verdicts matching expected_key from a JSONL file."""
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
            if rec.get("cache_key") == expected_key and rec.get("label") in VALID_LABELS and id_col in rec:
                cache[int(rec[id_col])] = rec
    return cache


def build_candidate_map(
    long_path: Path,
    judge_ids: set[int],
    max_candidates: int,
    cand_min_score: float,
    direction: str = "anking_to_inhouse",
) -> dict[int, list[dict]]:
    """Load up to max_candidates reranked pairs per query note ID above cand_min_score."""
    ldf = pd.read_csv(long_path)
    is_flipped = direction == "inhouse_to_anking"
    q_col = "inhouse_note_id" if is_flipped else "anking_note_id"
    c_col = "anking_note_id" if is_flipped else "inhouse_note_id"
    if is_flipped:
        cand_text_col = "anking_text" if "anking_text" in ldf.columns else "anking"
        tags_col = "anking_tags" if "anking_tags" in ldf.columns else None
    else:
        cand_text_col = "inhouse_text" if "inhouse_text" in ldf.columns else "inhouse"
        tags_col = "inhouse_tags" if "inhouse_tags" in ldf.columns else None

    sub = (
        ldf[
            ldf[q_col].astype(int).isin(judge_ids)
            & (ldf["rerank_rank"] <= max_candidates)
            & (ldf["rerank_score"] > cand_min_score)
        ]
        .sort_values([q_col, "rerank_rank"])
    )

    has_guid = "anking_guid" in sub.columns
    has_yield = "yield" in sub.columns
    cand_map: dict[int, list[dict]] = {}
    for row in sub.itertuples(index=False):
        qid = int(getattr(row, q_col))
        tag_val = getattr(row, tags_col) if tags_col else None
        entry = {
            "rank": int(row.rerank_rank),
            c_col: int(getattr(row, c_col)),
            "score": float(row.rerank_score),
            "stage1_score": float(row.score),
            "overlap": float(row.term_overlap),
            "text": str(getattr(row, cand_text_col)),
            "tags": str(tag_val).strip() if tag_val is not None and pd.notna(tag_val) else "",
        }
        if is_flipped:
            if has_guid:
                entry["anking_guid"] = getattr(row, "anking_guid")
            if has_yield:
                entry["yield"] = getattr(row, "yield")
        cand_map.setdefault(qid, []).append(entry)
    return cand_map


def run(cfg: dict, run_dir: Path, force: bool = False):
    """Auto-accept high-confidence matches, judge borderline notes via Ollama, and write coverage_judged.csv."""
    jc = cfg["judge"]
    if not jc["enabled"]:
        print("Stage 3 judge disabled in config. Skipping.")
        return

    direction = cfg.get("match", {}).get("direction", "anking_to_inhouse")
    is_flipped = direction == "inhouse_to_anking"
    q_col = "inhouse_note_id" if is_flipped else "anking_note_id"
    c_col = "anking_note_id" if is_flipped else "inhouse_note_id"

    run_dir = Path(run_dir)
    src = run_dir / "coverage_reranked.csv"
    long_src = run_dir / "reranked_long.csv"
    if not src.exists():
        raise FileNotFoundError(f"Missing {src}")

    model = jc["model"]
    ollama_url = jc["ollama_url"]
    prompt_ver = jc["prompt_version"]
    cache_key = f"{model}:{prompt_ver}" if not is_flipped else f"{model}:{prompt_ver}:ih2ak"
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
    target_col = inhouse_col if is_flipped else anking_col
    cand_col = anking_col if is_flipped else inhouse_col
    cand_tags_col = ("anking_tags" if "anking_tags" in df.columns else None) if is_flipped else ("inhouse_tags" if "inhouse_tags" in df.columns else None)

    cache_path = run_dir / "judge_cache.jsonl"
    if force and cache_path.exists():
        cache_path.unlink()
    cache = load_cache(cache_path, cache_key, id_col=q_col)

    is_auto = (df["rerank_score"] >= auto_accept) & (df["term_overlap"] >= auto_overlap)
    needs_judge = (df["rerank_score"] >= min_score) & (~is_auto)
    to_judge = df[needs_judge].copy()
    pending = to_judge[~to_judge[q_col].astype(int).isin(cache)]

    judge_ids = set(pending[q_col].astype(int).tolist())
    to_judge_ids = set(to_judge[q_col].astype(int).tolist())
    if judge_ids and not long_src.exists():
        raise FileNotFoundError(f"Missing {long_src}; re-run rerank stage to generate candidate list.")
    if to_judge_ids and long_src.exists():
        cand_map = build_candidate_map(
            long_src, to_judge_ids, max_candidates, cand_min_score, direction=direction
        )
    else:
        cand_map = {}

    print(
        f"Direction: {direction} | Total notes: {len(df)} | Auto-accepted (>={auto_accept}): {int(is_auto.sum())} | "
        f"In judge window: {len(to_judge)} | Cached ({cache_key}): {len(to_judge) - len(pending)} | "
        f"Pending: {len(pending)}"
    )

    failed_ids: list[int] = []

    if len(pending) > 0:
        with (
            httpx.Client(timeout=timeout) as client,
            open(cache_path, "a", encoding="utf-8") as cf,
        ):
            for _, row in tqdm(pending.iterrows(), total=len(pending), desc=f"Judging ({model})"):
                qid = int(row[q_col])
                candidates = cand_map.get(qid)
                if not candidates:
                    # Fallback to rank #1 row from coverage_reranked.csv (e.g. score == cand_min_score)
                    print(
                        f"\n[WARN] {q_col}={qid} had no candidates above cand_min_score={cand_min_score}; "
                        "falling back to rank #1 from coverage_reranked.csv"
                    )
                    tags = str(row[cand_tags_col]).strip() if cand_tags_col and pd.notna(row[cand_tags_col]) else ""
                    candidates = [
                        {
                            "rank": 1,
                            "score": float(row["rerank_score"]),
                            "overlap": float(row["term_overlap"]),
                            "text": str(row[cand_col]),
                            "tags": tags,
                        }
                    ]

                try:
                    res = call_ollama(
                        client,
                        str(row[target_col]),
                        candidates,
                        model,
                        ollama_url,
                        num_predict=num_predict,
                        think=think,
                        direction=direction,
                    )
                    label = str(res.get("label", "")).strip().lower()
                    if label not in VALID_LABELS:
                        print(f"\n[WARN] {q_col}={qid} invalid label: {label!r}")
                        failed_ids.append(qid)
                        continue

                    raw_ranks = res.get("supporting_ranks")
                    if not isinstance(raw_ranks, list):
                        print(f"\n[WARN] {q_col}={qid} missing/non-list supporting_ranks: {raw_ranks!r}")
                        failed_ids.append(qid)
                        continue
                    sup_ranks = [int(r) for r in raw_ranks if str(r).strip().isdigit()]
                    if not sup_ranks and label != "none":
                        print(f"\n[WARN] {q_col}={qid} empty/invalid supporting_ranks for label={label!r}: {raw_ranks!r}")
                        failed_ids.append(qid)
                        continue
                    sup_overlaps = [c["overlap"] for c in candidates if c["rank"] in sup_ranks]
                    max_sup_overlap = max(sup_overlaps) if sup_overlaps else float(row["term_overlap"])

                    rec = {
                        q_col: qid,
                        "cache_key": cache_key,
                        "label": label,
                        "supporting_ranks": sup_ranks,
                        "max_support_overlap": max_sup_overlap,
                        "n_candidates": len(candidates),
                        "reason": res.get("reason", ""),
                    }
                    cache[qid] = rec
                    cf.write(json.dumps(rec) + "\n")
                    cf.flush()
                except Exception as e:
                    print(f"\n[WARN] {q_col}={qid} failed: {e}")
                    failed_ids.append(qid)

    if failed_ids:
        sample = ", ".join(str(x) for x in failed_ids[:10])
        suffix = f" (+{len(failed_ids) - 10} more)" if len(failed_ids) > 10 else ""
        raise RuntimeError(
            f"Judge failed for {len(failed_ids)} note(s): {sample}{suffix}. "
            f"Successful verdicts were saved to {cache_path}; coverage_judged.csv was NOT written "
            "to avoid silently marking failed notes as 'none'. Re-run --step judge to retry."
        )

    old_buckets = df["bucket"].copy()
    verdicts, reasons, new_buckets, sup_col = [], [], [], []
    guarded = 0

    for idx, row in df.iterrows():
        qid = int(row[q_col])
        if is_auto.loc[idx]:
            verdicts.append("auto_accepted")
            reasons.append(f"rerank_score >= {auto_accept}")
            new_buckets.append("covered")
            sup_col.append("1")
        elif qid in cache:
            rec = cache[qid]
            lbl = rec["label"]
            r = rec["reason"]
            raw_ranks = rec.get("supporting_ranks")
            if not isinstance(raw_ranks, list):
                raise ValueError(f"Cached judge record for {q_col}={qid} has invalid supporting_ranks: {raw_ranks!r}")
            sup_ranks = [int(x) for x in raw_ranks if str(x).strip().isdigit()]
            if not sup_ranks and lbl != "none":
                raise ValueError(f"Cached judge record for {q_col}={qid} has empty/invalid supporting_ranks for label={lbl!r}: {raw_ranks!r}")
            ranks_str = ",".join(str(x) for x in sup_ranks)
            sup_overlap = float(rec.get("max_support_overlap", row["term_overlap"]))

            if lbl in ("covered", "partial") and min(sup_ranks) != 1:
                primary_rank = min(sup_ranks)
                match_cand = next((c for c in cand_map.get(qid, []) if c["rank"] == primary_rank), None)
                if match_cand:
                    df.at[idx, c_col] = match_cand[c_col]
                    df.at[idx, cand_col] = match_cand["text"]
                    df.at[idx, "rerank_score"] = match_cand["score"]
                    df.at[idx, "term_overlap"] = match_cand["overlap"]
                    df.at[idx, "score"] = match_cand["stage1_score"]
                    if cand_tags_col:
                        df.at[idx, cand_tags_col] = match_cand["tags"]
                    if is_flipped:
                        if "anking_guid" in df.columns and "anking_guid" in match_cand:
                            df.at[idx, "anking_guid"] = match_cand["anking_guid"]
                        if "yield" in df.columns and "yield" in match_cand:
                            df.at[idx, "yield"] = match_cand["yield"]

            if lbl == "covered":
                if df.at[idx, "rerank_score"] < guard_below and sup_overlap < guard_overlap:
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