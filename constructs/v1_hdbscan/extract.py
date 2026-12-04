"""Stage 1: extract constructs and measurement structure from paper abstracts.

Reads the corpus JSONL, keeps filter_result == "pass", calls the LLM (cached), drops every item
whose evidence span does not fuzzy-match the title+abstract (rapidfuzz partial_ratio > threshold),
drops relations that point at missing/dropped items, and writes:
  <out>/extractions.jsonl        one record per paper (kept items + dropped items with reasons)
  <out>/csv/<entity>.csv         flattened, one row per kept item
  <out>/csv/dropped_items.csv    every dropped item, for auditing the span filter
  <out>/failures.jsonl           papers whose LLM call failed
  <out>/extract.log
"""

import argparse
import asyncio
import csv
import json
import logging
import re
import time
import unicodedata
from pathlib import Path

from rapidfuzz import fuzz

from llm import JsonCache, NonRetryable, StructuredLLM
from schema import ENTITY_TYPES, EXTRACTION_SCHEMA, EXTRACTION_SYSTEM, EXTRACTION_USER, ID_PREFIX

log = logging.getLogger("constructs.extract")

MAX_ABSTRACT_CHARS = 8000  # keeps prompt + 4096 output tokens inside max_model_len 8192

_TRANS = str.maketrans({"‘": "'", "’": "'", "“": '"', "”": '"', "–": "-", "—": "-",
                        "‐": "-", "‑": "-", " ": " "})


def normalize(s: str) -> str:
    s = unicodedata.normalize("NFKC", s or "").translate(_TRANS).lower()
    return re.sub(r"\s+", " ", s).strip()


def span_score(span: str, source_norm: str) -> float:
    span_n = normalize(span)
    if len(span_n) < 3:
        return 0.0
    return fuzz.partial_ratio(span_n, source_norm)


def filter_extraction(raw: dict, source: str, threshold: float):
    """Return (kept, dropped). Every kept item gets evidence_match_score."""
    source_norm = normalize(source)
    kept = {k: [] for k in ENTITY_TYPES}
    dropped = []
    kept_ids = set()
    for etype in ENTITY_TYPES:
        if etype == "relations":
            continue
        seen_ids = set()
        for item in raw.get(etype, []):
            score = span_score(item.get("evidence_span", ""), source_norm)
            reason = None
            if score <= threshold:
                reason = f"span_mismatch ({score:.1f})"
            elif etype in ID_PREFIX:
                iid = item.get("id", "")
                if not iid.startswith(ID_PREFIX[etype]) or iid in seen_ids:
                    reason = f"bad_or_duplicate_id ({iid!r})"
            if reason:
                dropped.append({"entity_type": etype, "reason": reason, "evidence_match_score": round(score, 1), **item})
                continue
            item = {**item, "evidence_match_score": round(score, 1)}
            kept[etype].append(item)
            if etype in ID_PREFIX:
                seen_ids.add(item["id"])
                kept_ids.add(item["id"])
    for rel in raw.get("relations", []):
        score = span_score(rel.get("evidence_span", ""), source_norm)
        if score <= threshold:
            reason = f"span_mismatch ({score:.1f})"
        elif rel.get("source_id") not in kept_ids or rel.get("target_id") not in kept_ids:
            reason = "dangling_endpoint"
        else:
            reason = None
        if reason:
            dropped.append({"entity_type": "relations", "reason": reason, "evidence_match_score": round(score, 1), **rel})
        else:
            kept["relations"].append({**rel, "evidence_match_score": round(score, 1)})
    return kept, dropped


def load_records(path: Path, limit: int | None):
    n_total = n_skip = 0
    out = []
    with open(path) as f:
        for line in f:
            if not line.strip():
                continue
            rec = json.loads(line)
            n_total += 1
            if rec.get("filter_result") != "pass":
                n_skip += 1
                continue
            out.append(rec)
            if limit and len(out) >= limit:
                break
    log.info("read %d records, skipped %d with filter_result != 'pass', processing %d", n_total, n_skip, len(out))
    return out


def build_user(rec: dict) -> tuple[str, str]:
    title = (rec.get("title") or "").strip()
    abstract = (rec.get("abstract") or "").strip()
    if len(abstract) > MAX_ABSTRACT_CHARS:
        abstract = abstract[:MAX_ABSTRACT_CHARS]
    return EXTRACTION_USER.format(title=title, abstract=abstract), f"{title}\n{abstract}"


async def process(rec, llm: StructuredLLM, cache: JsonCache, prompt_hash: str, threshold: float, fail_f):
    cid = rec["corpus_id"]
    base = {k: rec.get(k) for k in ("corpus_id", "s2_paper_id", "title", "venue", "year")}
    if not (rec.get("abstract") or "").strip():
        fail_f.write(json.dumps({**base, "error": "empty abstract", "time": time.time()}) + "\n")
        return None
    user, source = build_user(rec)
    cached = cache.get(cid)
    if cached is None:
        try:
            raw, meta = await llm.complete_json(EXTRACTION_SYSTEM, user, EXTRACTION_SCHEMA, "construct_extraction")
        except (NonRetryable, RuntimeError) as e:
            log.error("FAILED %s: %s", cid, e)
            fail_f.write(json.dumps({**base, "error": str(e)[:2000], "time": time.time()}) + "\n")
            fail_f.flush()
            return None
        cached = {"corpus_id": cid, "prompt_hash": prompt_hash, "raw": raw, "meta": meta}
        cache.put(cid, cached)
        from_cache = False
    else:
        from_cache = True
    kept, dropped = filter_extraction(cached["raw"], source, threshold)
    n_raw = sum(len(cached["raw"].get(k, [])) for k in ENTITY_TYPES)
    return {**base, "prompt_hash": prompt_hash, "model": llm.model, "from_cache": from_cache,
            "llm_meta": cached.get("meta"),
            "stats": {"n_raw_items": n_raw, "n_kept": n_raw - len(dropped), "n_dropped": len(dropped)},
            "extraction": kept, "dropped": dropped}


def write_csvs(results: list[dict], csv_dir: Path):
    csv_dir.mkdir(parents=True, exist_ok=True)
    meta_cols = ["corpus_id", "s2_paper_id", "venue", "year"]
    for etype in ENTITY_TYPES:
        rows = []
        for r in results:
            for i, item in enumerate(r["extraction"][etype]):
                local = item.get("id") or f"{etype[:3]}{i + 1}"
                rows.append({"global_id": f"{r['corpus_id']}::{local}", **{c: r[c] for c in meta_cols}, **item})
        _write_csv(csv_dir / f"{etype}.csv", rows, ["global_id", *meta_cols, *EXTRACTION_SCHEMA["properties"][etype]
                                                     ["items"]["properties"].keys(), "evidence_match_score"])
    dropped = [{**{c: r[c] for c in meta_cols}, **{k: (json.dumps(v) if isinstance(v, (dict, list)) else v)
                                                    for k, v in d.items()}}
               for r in results for d in r["dropped"]]
    _write_csv(csv_dir / "dropped_items.csv", dropped, None)


def _write_csv(path: Path, rows: list[dict], cols):
    if cols is None:
        cols = []
        for row in rows:
            cols += [k for k in row if k not in cols]
        cols = cols or ["corpus_id"]
    else:
        cols = list(dict.fromkeys(cols))
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


async def main_async(args):
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    records = load_records(Path(args.input), args.limit)
    llm = StructuredLLM(args.base_url, args.model, temperature=args.temperature, max_tokens=args.max_tokens,
                        enable_thinking=False, concurrency=args.concurrency, rate=args.rate,
                        max_retries=args.max_retries)
    prompt_hash = llm.prompt_hash(EXTRACTION_SYSTEM, EXTRACTION_USER, EXTRACTION_SCHEMA)
    cache = JsonCache(Path(args.cache_dir) / "extract", prompt_hash)
    log.info("prompt_hash=%s cache=%s", prompt_hash, cache.dir)

    t0 = time.time()
    with open(out / "failures.jsonl", "w") as fail_f:
        tasks = [process(r, llm, cache, prompt_hash, args.span_threshold, fail_f) for r in records]
        results = []
        for i, coro in enumerate(asyncio.as_completed(tasks), 1):
            res = await coro
            if res is not None:
                results.append(res)
            if i % 50 == 0 or i == len(tasks):
                log.info("progress %d/%d (ok=%d) %.0fs", i, len(tasks), len(results), time.time() - t0)

    order = {r["corpus_id"]: i for i, r in enumerate(records)}
    results.sort(key=lambda r: order[r["corpus_id"]])
    with open(out / "extractions.jsonl", "w") as f:
        for r in results:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    write_csvs(results, out / "csv")

    n_raw = sum(r["stats"]["n_raw_items"] for r in results)
    n_drop = sum(r["stats"]["n_dropped"] for r in results)
    counts = {e: sum(len(r["extraction"][e]) for r in results) for e in ENTITY_TYPES}
    log.info("done: %d ok, %d failed, %.0fs; items raw=%d dropped=%d (%.1f%%); kept per type=%s",
             len(results), len(records) - len(results), time.time() - t0, n_raw, n_drop,
             100 * n_drop / max(n_raw, 1), counts)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--input", required=True)
    p.add_argument("--out-dir", required=True)
    p.add_argument("--cache-dir", required=True)
    p.add_argument("--base-url", default="http://127.0.0.1:8000/v1")
    p.add_argument("--model", default="Qwen/Qwen3.5-9B")
    p.add_argument("--limit", type=int, default=None, help="process only the first N 'pass' records")
    p.add_argument("--temperature", type=float, default=0.0)
    p.add_argument("--max-tokens", type=int, default=4096)
    p.add_argument("--concurrency", type=int, default=64)
    p.add_argument("--rate", type=float, default=20.0, help="max request starts per second")
    p.add_argument("--max-retries", type=int, default=4)
    p.add_argument("--span-threshold", type=float, default=90.0, help="keep items with partial_ratio > this")
    args = p.parse_args()
    Path(args.out_dir).mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s",
                        handlers=[logging.StreamHandler(), logging.FileHandler(Path(args.out_dir) / "extract.log")])
    logging.getLogger("httpx").setLevel(logging.WARNING)
    asyncio.run(main_async(args))


if __name__ == "__main__":
    main()
