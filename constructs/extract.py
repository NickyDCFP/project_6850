"""Stage 1: two-pass extraction per paper, as in AI Construct Lexis.

Pass 1 extracts constructs / measurements / behaviors with verbatim source snippets. Snippets are
fuzzy-matched against title+abstract (rapidfuzz partial_ratio > threshold); unmatched snippets are
dropped and entities left without snippets are dropped. Pass 2 extracts relationships among the
surviving entities (names constrained by the schema); relationships whose evidence doesn't match,
or whose measured_by target is not a measurement instrument, are dropped (reversed measured_by edges are flipped).

Outputs in --out-dir:
  extractions.jsonl              one record per paper (kept entities/relationships + dropped items)
  csv/{constructs,measurements,behaviors,relationships}.csv   flattened, one row per kept item
  csv/dropped_items.csv          everything the filters removed, with the reason
  failures.jsonl, extract.log
"""

import argparse
import asyncio
import csv
import hashlib
import json
import logging
import re
import time
import unicodedata
from pathlib import Path

from rapidfuzz import fuzz

import lexis_prompts as P
from llm import JsonCache, NonRetryable, StructuredLLM

log = logging.getLogger("lexis.extract")
MAX_ABSTRACT_CHARS = 6000
_TRANS = str.maketrans({"‘": "'", "’": "'", "“": '"', "”": '"', "–": "-", "—": "-",
                        "‐": "-", "‑": "-", " ": " "})
TYPE_PRIORITY = ["constructs", "behaviors", "measurements"]


def normalize(s: str) -> str:
    s = unicodedata.normalize("NFKC", s or "").translate(_TRANS).lower()
    return re.sub(r"\s+", " ", s).strip()


def clean_snippet(s: str) -> str:
    """Strip wrapping quotes and a trailing location reference like '(Sec. 3)' / '(Abstract)'."""
    s = (s or "").strip()
    s = re.sub(r"\s*\((?:sec\.?|section|abstract|title|table|fig\.?|p\.)[^)]*\)\s*$", "", s, flags=re.I)
    return s.strip().strip('"“”\'').strip()


def span_score(span: str, source_norm: str) -> float:
    span_n = normalize(clean_snippet(span))
    return 0.0 if len(span_n) < 3 else fuzz.partial_ratio(span_n, source_norm)


def filter_entities(raw: dict, source_norm: str, thr: float):
    net = raw.get("Nomological Network", {})
    kept, dropped = {t: [] for t in P.ENTITY_TYPES}, []
    for etype in P.ENTITY_TYPES:
        seen = set()
        for ent in net.get(etype, []):
            good, bad = [], []
            for s in ent.get("source_snippets", []):
                sc = span_score(s, source_norm)
                (good if sc > thr else bad).append({"text": clean_snippet(s), "score": round(sc, 1)})
            for b in bad:
                dropped.append({"item": "snippet", "entity_type": etype, "name": ent.get("name"),
                                "reason": f"span_mismatch ({b['score']})", "text": b["text"]})
            key = normalize(ent.get("name", ""))
            if not good:
                dropped.append({"item": "entity", "entity_type": etype, "name": ent.get("name"),
                                "reason": "no_matching_snippet", "text": ent.get("description", "")})
            elif not key or key in seen:
                dropped.append({"item": "entity", "entity_type": etype, "name": ent.get("name"),
                                "reason": "empty_or_duplicate_name", "text": ent.get("description", "")})
            else:
                seen.add(key)
                kept[etype].append({"name": ent["name"].strip(), "description": ent.get("description", ""),
                                    "source_snippets": good})
    return kept, dropped


def name_types(entities: dict) -> dict:
    """entity name -> type (first by TYPE_PRIORITY when a name appears under several types)."""
    out = {}
    for t in reversed(TYPE_PRIORITY):
        for e in entities[t]:
            out[e["name"]] = t
    return out


def filter_relationships(raw: dict, entities: dict, source_norm: str, thr: float):
    types = name_types(entities)
    kept, dropped, seen = [], [], set()
    for r in raw.get("relationships", []):
        sc = span_score(r.get("evidence", ""), source_norm)
        s, t = r.get("source"), r.get("target")
        if (r.get("type") == "measured_by" and s in types and t in types
                and types[s] == "measurements" and types[t] != "measurements"):
            s, t = t, s  # reversed direction ("instrument measured_by construct"): flip instead of dropping
        reason = None
        if sc <= thr:
            reason = f"span_mismatch ({sc:.1f})"
        elif s not in types or t not in types:
            reason = "unknown_endpoint"
        elif s == t:
            reason = "self_loop"
        elif r["type"] == "measured_by" and types[t] != "measurements":
            reason = "measured_by_target_not_instrument"
        elif (s, t, r["type"]) in seen:
            reason = "duplicate"
        if reason:
            dropped.append({"item": "relationship", "reason": reason, "name": f"{s} -[{r.get('type')}]-> {t}",
                            "text": r.get("evidence", "")})
            continue
        seen.add((s, t, r["type"]))
        kept.append({"source": s, "source_type": types[s], "target": t, "target_type": types[t],
                     "type": r["type"], "evidence": clean_snippet(r["evidence"]), "evidence_score": round(sc, 1)})
    return kept, dropped


def load_records(path: Path, limit):
    out, n, skip = [], 0, 0
    with open(path) as f:
        for line in f:
            if not line.strip():
                continue
            rec = json.loads(line)
            n += 1
            if rec.get("filter_result") != "pass":
                skip += 1
                continue
            out.append(rec)
            if limit and len(out) >= limit:
                break
    log.info("read %d records, skipped %d with filter_result != 'pass', processing %d", n, skip, len(out))
    return out


async def process(rec, llm, caches, hashes, thr, fail_f):
    cid = rec["corpus_id"]
    base = {k: rec.get(k) for k in ("corpus_id", "s2_paper_id", "title", "venue", "year")}
    title = (rec.get("title") or "").strip()
    abstract = (rec.get("abstract") or "").strip()[:MAX_ABSTRACT_CHARS]

    def fail(msg):
        log.error("FAILED %s: %s", cid, msg)
        fail_f.write(json.dumps({**base, "error": msg[:2000], "time": time.time()}) + "\n")
        fail_f.flush()

    if not abstract:
        fail("empty abstract")
        return None
    source_norm = normalize(f"{title}\n{abstract}")
    paper_user = P.PAPER_USER.format(title=title, abstract=abstract)

    # pass 1
    c1 = caches["entities"].get(cid)
    if c1 is None:
        try:
            raw1, meta1 = await llm.complete_json(P.ENTITY_SYSTEM, paper_user, P.ENTITY_SCHEMA, "entities")
        except (NonRetryable, RuntimeError) as e:
            fail(f"pass1: {e}")
            return None
        c1 = {"corpus_id": cid, "raw": raw1, "meta": meta1}
        caches["entities"].put(cid, c1)
    entities, dropped = filter_entities(c1["raw"], source_norm, thr)

    # pass 2 (cache key includes the surviving entities, so it re-runs if the snippet filter changes)
    names = [e["name"] for t in P.ENTITY_TYPES for e in entities[t]]
    rels, rel_meta = [], None
    if len(names) >= 2:
        ents_json = json.dumps({t: [{"name": e["name"], "description": e["description"]} for e in entities[t]]
                                for t in P.ENTITY_TYPES}, indent=1, ensure_ascii=False)
        key2 = cid + "::" + hashlib.sha256(ents_json.encode()).hexdigest()[:16]
        c2 = caches["relationships"].get(key2)
        if c2 is None:
            try:
                raw2, meta2 = await llm.complete_json(
                    P.REL_SYSTEM, P.REL_USER.format(title=title, abstract=abstract, entities_json=ents_json),
                    P.rel_schema(names), "relationships")
            except (NonRetryable, RuntimeError) as e:
                fail(f"pass2: {e}")
                return None
            c2 = {"corpus_id": cid, "raw": raw2, "meta": meta2}
            caches["relationships"].put(key2, c2)
        rels, rdrop = filter_relationships(c2["raw"], entities, source_norm, thr)
        dropped += rdrop
        rel_meta = c2.get("meta")

    raw = c1["raw"]
    return {**base, "model": llm.model, "prompt_hashes": hashes,
            "paper_summary": raw.get("Paper Summary", ""), "notes": raw.get("Notes", ""),
            "llm_meta": {"entities": c1.get("meta"), "relationships": rel_meta},
            "entities": entities, "relationships": rels, "dropped": dropped,
            "stats": {**{t: len(entities[t]) for t in P.ENTITY_TYPES}, "relationships": len(rels),
                      "dropped": len(dropped)}}


def write_csvs(results, d: Path):
    d.mkdir(parents=True, exist_ok=True)
    meta = ["corpus_id", "s2_paper_id", "venue", "year", "title"]
    for t in P.ENTITY_TYPES:
        rows = [{**{k: r[k] for k in meta}, "name": e["name"], "description": e["description"],
                 "n_snippets": len(e["source_snippets"]),
                 "source_snippets": " || ".join(s["text"] for s in e["source_snippets"]),
                 "min_snippet_score": min(s["score"] for s in e["source_snippets"])}
                for r in results for e in r["entities"][t]]
        _csv(d / f"{t}.csv", rows, [*meta, "name", "description", "n_snippets", "source_snippets", "min_snippet_score"])
    rows = [{**{k: r[k] for k in meta}, **rel} for r in results for rel in r["relationships"]]
    _csv(d / "relationships.csv", rows, [*meta, "source", "source_type", "type", "target", "target_type",
                                         "evidence", "evidence_score"])
    rows = [{**{k: r[k] for k in meta}, **x} for r in results for x in r["dropped"]]
    _csv(d / "dropped_items.csv", rows, [*meta, "item", "entity_type", "name", "reason", "text"])


def _csv(path, rows, cols):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


async def main_async(a):
    out = Path(a.out_dir)
    records = load_records(Path(a.input), a.limit)
    llm = StructuredLLM(a.base_url, a.model, temperature=a.temperature, max_tokens=a.max_tokens,
                        enable_thinking=False, concurrency=a.concurrency, rate=a.rate, max_retries=a.max_retries)
    hashes = {"entities": llm.prompt_hash(P.ENTITY_SYSTEM, P.PAPER_USER, P.ENTITY_SCHEMA),
              "relationships": llm.prompt_hash(P.REL_SYSTEM, P.REL_USER, P.REL_SCHEMA_TEMPLATE)}
    caches = {k: JsonCache(Path(a.cache_dir) / k, h) for k, h in hashes.items()}
    log.info("prompt hashes %s", hashes)
    t0 = time.time()
    results = []
    with open(out / "failures.jsonl", "w") as fail_f:
        tasks = [process(r, llm, caches, hashes, a.span_threshold, fail_f) for r in records]
        for i, coro in enumerate(asyncio.as_completed(tasks), 1):
            res = await coro
            if res is not None:
                results.append(res)
            if i % 250 == 0 or i == len(tasks):
                log.info("progress %d/%d (ok=%d) %.0fs", i, len(tasks), len(results), time.time() - t0)
    order = {r["corpus_id"]: i for i, r in enumerate(records)}
    results.sort(key=lambda r: order[r["corpus_id"]])
    with open(out / "extractions.jsonl", "w") as f:
        for r in results:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    write_csvs(results, out / "csv")
    tot = {k: sum(r["stats"][k] for r in results) for k in results[0]["stats"]} if results else {}
    log.info("done: %d ok, %d failed, %.0fs; kept totals %s", len(results), len(records) - len(results),
             time.time() - t0, tot)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--input", required=True)
    p.add_argument("--out-dir", required=True)
    p.add_argument("--cache-dir", required=True)
    p.add_argument("--base-url", default="http://127.0.0.1:8000/v1")
    p.add_argument("--model", default="Qwen/Qwen3.5-9B")
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--temperature", type=float, default=0.0)
    p.add_argument("--max-tokens", type=int, default=4096)
    p.add_argument("--concurrency", type=int, default=64)
    p.add_argument("--rate", type=float, default=20.0)
    p.add_argument("--max-retries", type=int, default=4)
    p.add_argument("--span-threshold", type=float, default=90.0)
    a = p.parse_args()
    Path(a.out_dir).mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s",
                        handlers=[logging.StreamHandler(), logging.FileHandler(Path(a.out_dir) / "extract.log")])
    for n in ("httpx", "httpx2"):
        logging.getLogger(n).setLevel(logging.WARNING)
    asyncio.run(main_async(a))


if __name__ == "__main__":
    main()
