"""Stage 3: characterize canonical entities (original prompt 08), one entity per LLM call.

Entities in >= --min-papers papers (original production setting: 3) get a 4-8 sentence "summary of use"
synthesized from their per-paper definitions, source snippets and relationships. Evidence is capped
(and trimmed to --char-budget) to fit max_model_len 8192.

Writes <harmonized-dir>/harmonized_network_characterized.json, csv/characterizations.csv, and fills the
characterization column of group_review.csv.
"""

import argparse
import asyncio
import csv
import json
import logging
from pathlib import Path

import lexis_prompts as P
from llm import JsonCache, NonRetryable, StructuredLLM

log = logging.getLogger("lexis.characterize")
TYPE_LABEL = {"constructs": "construct", "measurements": "measurement instrument", "behaviors": "behavior/task"}


def entity_context(etype, rec, rels, titles, budget, caps=(12, 12, 15)):
    name = rec["canonical_name"]
    mine = [r for r in rels if (r["source"], r["source_type"]) == (name, etype) or (r["target"], r["target_type"]) == (name, etype)]
    for nd, ns, nr in [caps, (8, 8, 10), (5, 5, 6), (3, 3, 3)]:
        defs = list({d["definition"]: {"paper": d["title"], "definition": d["definition"]}
                     for d in rec["definitions"]}.values())[:nd]
        snips = list({s["snippet"]: {"paper": titles.get(s["paper"], ""), "snippet": s["snippet"]}
                      for s in rec["source_snippets_evidence"]}.values())[:ns]
        rl = [{"source": r["source"], "type": r["type"], "target": r["target"], "paper_count": r["paper_count"],
               "evidence": r["evidence"][0]["text"]} for r in mine[:nr]]
        ctx = {"canonical_name": name, "type": TYPE_LABEL[etype], "paper_count": rec["paper_count"],
               "definitions": defs, "source_snippets": snips, "relationships": rl}
        s = json.dumps(ctx, ensure_ascii=False, indent=1)
        if len(s) <= budget:
            break
    return s[:budget * 2]


async def run(net, titles, a):
    llm = StructuredLLM(a.base_url, a.model, temperature=0.0, max_tokens=4096, enable_thinking=False,
                        concurrency=a.concurrency, rate=a.rate)
    cache = JsonCache(Path(a.cache_dir) / "characterize", llm.prompt_hash(P.CHAR_SYSTEM, P.CHAR_USER, P.CHAR_SCHEMA))
    todo = [(t, r) for t in P.ENTITY_TYPES for r in net[t] if r["paper_count"] >= a.min_papers]
    log.info("characterizing %d entities with paper_count >= %d", len(todo), a.min_papers)
    n_fail = 0

    async def one(t, r):
        nonlocal n_fail
        ctx = entity_context(t, r, net["relationships"], titles, a.char_budget)
        key = t + "::" + ctx
        hit = cache.get(key)
        if hit is None:
            try:
                hit, _ = await llm.complete_json(P.CHAR_SYSTEM, P.CHAR_USER.format(entity_json=ctx), P.CHAR_SCHEMA,
                                                 "characterization")
            except (NonRetryable, RuntimeError) as e:
                log.error("characterization failed for %s/%s: %s", t, r["canonical_name"], e)
                n_fail += 1
                return
            cache.put(key, hit)
        r["characterization"] = hit["characterization"]

    await asyncio.gather(*(one(t, r) for t, r in todo))
    return len(todo), n_fail


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--harmonized-dir", required=True)
    p.add_argument("--cache-dir", required=True)
    p.add_argument("--base-url", default="http://127.0.0.1:8000/v1")
    p.add_argument("--model", default="Qwen/Qwen3.5-9B")
    p.add_argument("--min-papers", type=int, default=3)
    p.add_argument("--char-budget", type=int, default=12000)
    p.add_argument("--concurrency", type=int, default=64)
    p.add_argument("--rate", type=float, default=20.0)
    a = p.parse_args()
    d = Path(a.harmonized_dir)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s",
                        handlers=[logging.StreamHandler(), logging.FileHandler(d / "characterize.log")])
    for n in ("httpx", "httpx2"):
        logging.getLogger(n).setLevel(logging.WARNING)

    net = json.load(open(d / "harmonized_network.json"))
    titles = {}
    for t in P.ENTITY_TYPES:
        for r in net[t]:
            for x in r["definitions"]:
                titles[x["paper"]] = x["title"]
    n, n_fail = asyncio.run(run(net, titles, a))
    with open(d / "harmonized_network_characterized.json", "w") as f:
        json.dump(net, f, ensure_ascii=False, indent=1)

    chars = {(t, r["canonical_name"]): r.get("characterization", "") for t in P.ENTITY_TYPES for r in net[t]}
    with open(d / "csv" / "characterizations.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["entity_type", "canonical_name", "paper_count", "characterization"])
        for t in P.ENTITY_TYPES:
            for r in net[t]:
                if r.get("characterization"):
                    w.writerow([t, r["canonical_name"], r["paper_count"], r["characterization"]])
    review_path = d / "group_review.csv"
    rows = list(csv.DictReader(open(review_path)))
    for row in rows:
        row["characterization"] = chars.get((row["entity_type"], row["canonical_name"]), "")
    with open(review_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    log.info("characterized %d/%d entities (%d failed)", n - n_fail, n, n_fail)


if __name__ == "__main__":
    main()
