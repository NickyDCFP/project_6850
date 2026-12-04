"""Stage 2: harmonize extracted entities into canonical groups, as in AI Construct Lexis (llm_aggregator.py).

Per entity type (constructs, measurements, behaviors):
  1. Collapse mentions with identical normalized names into "units" (deterministic).
  2. Batch units so semantic neighbours share a batch (embedding + recursive 2-means; the original's
     cluster_for_batching module is not in the repo, so the original fell back to alphabetical batches).
  3. LLM grouping per batch with the original grouping prompts (03/04/05): exact synonyms only.
  4. Cross-batch merge: exact-match merge (union-find on normalized names), then hierarchical LLM merge
     levels with the original merge prompt (06) over similarity-ordered windows, an exact-match pass and
     the original over-aggregation split heuristic after every level, until a level merges < 0.5% (max 2 levels).
  Every LLM-proposed group/merge passes a similarity gate: members whose name embedding is < --merge-sim
  cosine to the anchor (most-papers member) are split off. This curbs the 9B model's umbrella merges.
Relationships are mapped to canonical names and bucketed deterministically by
(source, source_type, target, target_type, type), unioning evidence and papers (as in the joint Lexis).

Outputs in --out-dir (default <extract-dir>/harmonized):
  harmonized_network.json
  csv/canonical_{constructs,measurements,behaviors}.csv, csv/canonical_relationships.csv,
  csv/name_mapping.csv, group_review.csv, harmonize.log
"""

import argparse
import asyncio
import csv
import json
import logging
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from sklearn.cluster import KMeans

import lexis_prompts as P
from llm import JsonCache, NonRetryable, StructuredLLM

log = logging.getLogger("lexis.harmonize")
FILLER = {"ability", "capability", "capacity", "skill", "performance"}
_HYPHENS = "‐‑‒–—―−"


def norm_name(name: str) -> str:
    """Original _normalize_name_for_exact_match: case, hyphen/underscore/slash, punctuation, whitespace."""
    s = (name or "").strip().lower()
    for h in _HYPHENS:
        s = s.replace(h, "-")
    for ch in "-_/":
        s = s.replace(ch, " ")
    s = "".join(c if (c.isalnum() or c.isspace()) else " " for c in s)
    return " ".join(s.split())


# --------------------------------------------------------------------------------------------- units
class Unit:
    __slots__ = ("key", "names", "defs", "papers", "snippets")

    def __init__(self, key):
        self.key, self.names, self.defs, self.papers, self.snippets = key, Counter(), [], set(), []

    @property
    def name(self):
        return self.names.most_common(1)[0][0]

    @property
    def definition(self):
        return Counter(d for _, _, d in self.defs).most_common(1)[0][0] if self.defs else ""


def build_units(papers, etype):
    units = {}
    for p in papers:
        for e in p["entities"][etype]:
            k = norm_name(e["name"])
            if not k:
                continue
            u = units.setdefault(k, Unit(k))
            u.names[e["name"]] += 1
            u.defs.append((p["corpus_id"], e["name"], e["description"]))
            u.papers.add(p["corpus_id"])
            u.snippets += [(p["corpus_id"], e["name"], s["text"]) for s in e["source_snippets"]]
    out = sorted(units.values(), key=lambda u: (-len(u.papers), u.key))
    return out


# --------------------------------------------------------------------------------------------- batching
def bisect_batches(emb: np.ndarray, idx: np.ndarray, max_size: int, depth=0) -> list:
    """Recursive 2-means split until every leaf has <= max_size items; leaves are similarity-ordered."""
    if len(idx) <= max_size:
        return [idx]
    labels = KMeans(2, n_init=3, random_state=depth).fit(emb[idx]).labels_
    a, b = idx[labels == 0], idx[labels == 1]
    if len(a) == 0 or len(b) == 0:
        a, b = idx[: len(idx) // 2], idx[len(idx) // 2:]
    return bisect_batches(emb, a, max_size, depth + 1) + bisect_batches(emb, b, max_size, depth + 1)


def fit_char_budget(batches, size_of, budget):
    out = []
    for b in batches:
        cur, n = [], 0
        for i in b:
            s = size_of(i)
            if cur and n + s > budget:
                out.append(cur)
                cur, n = [], 0
            cur.append(i)
            n += s
        if cur:
            out.append(cur)
    return out


# --------------------------------------------------------------------------------------------- groups
def decode(result: dict, n: int):
    """[(canonical_name, [local ids])]; ids claimed twice keep their first group; missing ids -> singletons."""
    seen, out = set(), []
    for g in (result or {}).get("groups", []):
        ids = [i for i in g.get("ids", []) if isinstance(i, int) and 0 <= i < n and i not in seen]
        seen.update(ids)
        if ids and g.get("canonical_name", "").strip():
            out.append((g["canonical_name"].strip(), ids))
    for i in range(n):
        if i not in seen:
            out.append((None, [i]))
    return out


class Harmonizer:
    def __init__(self, llm: StructuredLLM, cache_dir: Path, embed_fn, args):
        self.llm, self.embed, self.a = llm, embed_fn, args
        self.cache_g = {t: JsonCache(cache_dir / "group", llm.prompt_hash(P.GROUP_SYSTEM[t], P.GROUP_USER, P.GROUP_SCHEMA))
                        for t in P.ENTITY_TYPES}
        self.cache_m = JsonCache(cache_dir / "merge", llm.prompt_hash(P.MERGE_SYSTEM, P.MERGE_USER, P.GROUP_SCHEMA))
        self.n_llm_fail = 0
        self._vec = {}
        self.n_gated = 0

    def vec(self, names):
        new = [n for n in dict.fromkeys(names) if n not in self._vec]
        if new:
            for n, v in zip(new, self.embed(new)):
                self._vec[n] = v
        return np.stack([self._vec[n] for n in names])

    def gate(self, name, members):
        """Similarity gate against LLM over-merging. members: [(rep_name, n_papers, payload)].
        Anchor = member with most papers; members whose name cosine to the anchor is < --merge-sim are split
        off as their own groups. The LLM's proposed name is kept only if it is close to the anchor too.
        Returns [(canonical_name, [payload])]."""
        if len(members) == 1:
            m = members[0]
            return [(name or m[0], [m[2]])]
        members = sorted(members, key=lambda m: -m[1])
        v = self.vec([m[0] for m in members] + ([name] if name else []))
        sims = v[: len(members)] @ v[0]
        thr = self.a.merge_sim
        keep = [m for m, sc in zip(members, sims) if sc >= thr]
        rest = [m for m, sc in zip(members, sims) if sc < thr]
        self.n_gated += len(rest)
        cname = name if name and float(v[-1] @ v[0]) >= thr else members[0][0]
        return [(cname, [m[2] for m in keep])] + [(m[0], [m[2]]) for m in rest]

    async def _call(self, cache, system, user, key):
        hit = cache.get(key)
        if hit is not None:
            return hit
        try:
            data, _ = await self.llm.complete_json(system, user, P.GROUP_SCHEMA, "groups")
        except (NonRetryable, RuntimeError) as e:
            log.error("LLM call failed (%s); keeping items ungrouped", e)
            self.n_llm_fail += 1
            return None
        cache.put(key, data)
        return data

    # groups are dicts: {"canonical_name": str, "units": [unit index]}
    def papers(self, g, units):
        return set().union(*(units[u].papers for u in g["units"]))

    def orig_names(self, g, units):
        return list(dict.fromkeys(units[u].name for u in sorted(g["units"], key=lambda u: -len(units[u].papers))))

    async def group_type(self, etype, units):
        a = self.a
        texts = [f"{u.name}: {u.definition}" for u in units]
        emb = self.embed(texts)
        rows = [{"name": u.name, "definition": u.definition[:150]} for u in units]
        batches = fit_char_budget(bisect_batches(emb, np.arange(len(units)), a.group_batch),
                                  lambda i: len(json.dumps(rows[i])) + 12, a.char_budget)
        log.info("[%s] %d units -> %d grouping batches", etype, len(units), len(batches))

        async def one(b):
            payload = json.dumps([{"id": j, **rows[i]} for j, i in enumerate(b)], ensure_ascii=False, indent=0)
            res = await self._call(self.cache_g[etype], P.GROUP_SYSTEM[etype], P.GROUP_USER.format(rows_json=payload),
                                   payload)
            if res is None and len(b) > 8:  # truncated/failed: retry as two smaller batches
                h = len(b) // 2
                return await one(b[:h]) + await one(b[h:])
            out = []
            for name, ids in decode(res, len(b)):
                mem = [(units[b[j]].name, len(units[b[j]].papers), int(b[j])) for j in ids]
                out += [{"canonical_name": c, "units": us} for c, us in self.gate(name, mem)]
            return out

        groups = [g for gs in await asyncio.gather(*(one(b) for b in batches)) for g in gs]
        log.info("[%s] batch grouping: %d units -> %d groups", etype, len(units), len(groups))
        return await self.merge_levels(etype, groups, units)

    def exact_merge(self, groups, units):
        parent = list(range(len(groups)))

        def find(x):
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x

        idx = defaultdict(list)
        for i, g in enumerate(groups):
            for n in [g["canonical_name"], *self.orig_names(g, units)]:
                if norm_name(n):
                    idx[norm_name(n)].append(i)
        for ii in idx.values():
            for j in ii[1:]:
                ra, rb = find(ii[0]), find(j)
                if ra != rb:
                    parent[rb] = ra
        clusters = defaultdict(list)
        for i in range(len(groups)):
            clusters[find(i)].append(i)
        out = []
        for mem in clusters.values():
            gs = sorted((groups[i] for i in mem), key=lambda g: -len(self.papers(g, units)))
            out.append({"canonical_name": gs[0]["canonical_name"], "units": [u for g in gs for u in g["units"]]})
        return out

    def validate_split(self, groups, units, min_members=3):
        """Original _validate_merge_candidates: pull qualified variants out of a generic canonical group."""
        out = []
        for g in groups:
            onames = self.orig_names(g, units)
            if len(onames) < min_members:
                out.append(g)
                continue
            canon = g["canonical_name"].strip().lower()
            canon_words = [w for w in canon.split() if w not in FILLER]
            specifics, generics = [], []
            for n in onames:
                core = [w for w in n.strip().lower().split() if w not in FILLER]
                (specifics if set(canon_words).issubset(core) and len(core) > len(canon_words) else generics).append(n)
            if not specifics:
                out.append(g)
                continue
            by_name = defaultdict(list)
            for u in g["units"]:
                by_name[units[u].name].append(u)
            quals = defaultdict(list)
            for n in specifics:
                extra = set(n.strip().lower().split()) - set(canon.split()) - FILLER
                quals[" ".join(sorted(extra))].append(n)
            if generics:
                out.append({"canonical_name": g["canonical_name"], "units": [u for n in generics for u in by_name[n]]})
            for names in quals.values():
                out.append({"canonical_name": max(names, key=len), "units": [u for n in names for u in by_name[n]]})
                log.debug("split '%s' out of '%s'", max(names, key=len), g["canonical_name"])
        return out

    async def merge_levels(self, etype, groups, units):
        a = self.a
        cur = self.exact_merge(groups, units)
        log.info("[%s] exact-match pre-merge: %d -> %d", etype, len(groups), len(cur))
        for level in range(1, a.max_merge_levels + 1):
            prev = len(cur)
            slim = []
            for g in cur:
                s = {"canonical_name": g["canonical_name"]}
                on = self.orig_names(g, units)
                if len(on) > 1:
                    s["original_names"] = [n[:60] for n in on[:8]]
                slim.append(s)
            emb = self.embed([g["canonical_name"] + " | " + "; ".join(s.get("original_names", [])[:3])
                              for g, s in zip(cur, slim)])
            windows = fit_char_budget(bisect_batches(emb, np.arange(len(cur)), a.merge_window),
                                      lambda i: len(json.dumps(slim[i])) + 12, a.char_budget)

            async def one(w):
                payload = json.dumps([{"id": j, **slim[i]} for j, i in enumerate(w)], ensure_ascii=False, indent=0)
                res = await self._call(self.cache_m, P.MERGE_SYSTEM.format(node_type=etype),
                                       P.MERGE_USER.format(groups_json=payload), etype + payload)
                if res is None and len(w) > 8:
                    h = len(w) // 2
                    return await one(w[:h]) + await one(w[h:])
                merged = []
                for name, ids in decode(res, len(w)):
                    mem = [(cur[w[j]]["canonical_name"], len(self.papers(cur[w[j]], units)), cur[w[j]]) for j in ids]
                    for c, gs in self.gate(name, mem):
                        merged.append({"canonical_name": c, "units": [u for m in gs for u in m["units"]]})
                return merged

            cur = [g for gs in await asyncio.gather(*(one(w) for w in windows)) for g in gs]
            n_llm = len(cur)
            cur = self.exact_merge(cur, units)
            n_exact = len(cur)
            cur = self.validate_split(cur, units)
            log.info("[%s] merge level %d: %d -> %d (LLM) -> %d (exact) -> %d (validation split), %d windows",
                     etype, level, prev, n_llm, n_exact, len(cur), len(windows))
            if prev - len(cur) < a.min_merge_frac * prev:
                break
        return cur


# --------------------------------------------------------------------------------------------- outputs
def group_record(g, units, titles):
    us = sorted(g["units"], key=lambda u: -len(units[u].papers))
    names = Counter()
    for u in us:
        names.update(units[u].names)
    papers = sorted(set().union(*(units[u].papers for u in us)))
    return {"canonical_name": g["canonical_name"], "paper_count": len(papers), "papers": papers,
            "original_names": dict(names.most_common()),
            "definitions": [{"paper": cid, "title": titles.get(cid, ""), "name": n, "definition": d}
                            for u in us for cid, n, d in units[u].defs],
            "source_snippets_evidence": [{"paper": cid, "original_name": n, "snippet": s}
                                         for u in us for cid, n, s in units[u].snippets]}


def write_csv(path, rows, cols):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


def write_outputs(out, papers, titles, all_units, all_groups, meta):
    """Build the canonical network from groups ({canonical_name, units}) and write every output file."""
    network, mapping, review = {}, {}, []
    for etype in P.ENTITY_TYPES:
        units, groups = all_units[etype], all_groups[etype]
        recs = sorted((group_record(g, units, titles) for g in groups), key=lambda r: (-r["paper_count"], r["canonical_name"]))
        network[etype] = recs
        for g in groups:
            for u in g["units"]:
                mapping[(etype, units[u].key)] = g["canonical_name"]
        log.info("[%s] final: %d canonical groups (%d in >=3 papers)", etype, len(recs),
                 sum(r["paper_count"] >= 3 for r in recs))
        write_csv(out / "csv" / f"canonical_{etype}.csv",
                  [{"canonical_name": r["canonical_name"], "paper_count": r["paper_count"],
                    "n_variants": len(r["original_names"]),
                    "original_names": "; ".join(f"{n} ({c})" for n, c in r["original_names"].items()),
                    "example_definitions": " | ".join(list(dict.fromkeys(d["definition"] for d in r["definitions"]))[:3]),
                    "papers": "; ".join(r["papers"])} for r in recs],
                  ["canonical_name", "paper_count", "n_variants", "original_names", "example_definitions", "papers"])
        for r in recs:
            review.append({"entity_type": etype, "canonical_name": r["canonical_name"], "paper_count": r["paper_count"],
                           "n_variants": len(r["original_names"]),
                           "original_names_with_counts": "; ".join(f"{n} ({c})" for n, c in r["original_names"].items()),
                           "example_definitions": " | ".join(list(dict.fromkeys(d["definition"] for d in r["definitions"]))[:3]),
                           "example_corpus_ids": "; ".join(r["papers"][:5]), "characterization": "",
                           "review_decision": "", "corrected_name": "", "split_or_merge_with": "", "reviewer_notes": ""})

    # relationships: deterministic bucketing on canonical (source, target, type)
    buckets, n_raw, n_self = {}, 0, 0
    for p in papers:
        for r in p["relationships"]:
            n_raw += 1
            s = mapping.get((r["source_type"], norm_name(r["source"])))
            t = mapping.get((r["target_type"], norm_name(r["target"])))
            if not s or not t:
                continue
            if (s, r["source_type"]) == (t, r["target_type"]):
                n_self += 1
                continue
            k = (s, r["source_type"], t, r["target_type"], r["type"])
            b = buckets.setdefault(k, {"source": s, "source_type": r["source_type"], "target": t,
                                       "target_type": r["target_type"], "type": r["type"], "evidence": [], "papers": []})
            b["evidence"].append({"paper": p["corpus_id"], "text": r["evidence"]})
            if p["corpus_id"] not in b["papers"]:
                b["papers"].append(p["corpus_id"])
    rels = sorted(buckets.values(), key=lambda b: (-len(b["papers"]), b["source"], b["target"]))
    for b in rels:
        b["paper_count"] = len(b["papers"])
    network["relationships"] = rels
    log.info("relationships: %d raw -> %d canonical (%d self-loops after canonicalization dropped)",
             n_raw, len(rels), n_self)

    network["name_mapping"] = [{"entity_type": t, "normalized_name": k, "canonical_name": c}
                               for (t, k), c in sorted(mapping.items())]
    network["meta"] = {"n_papers": len(papers), **meta}
    with open(out / "harmonized_network.json", "w") as f:
        json.dump(network, f, ensure_ascii=False, indent=1)
    write_csv(out / "csv" / "canonical_relationships.csv",
              [{**{k: b[k] for k in ("source", "source_type", "type", "target", "target_type", "paper_count")},
                "papers": "; ".join(b["papers"]), "evidence": " || ".join(e["text"] for e in b["evidence"][:5])}
               for b in rels],
              ["source", "source_type", "type", "target", "target_type", "paper_count", "papers", "evidence"])
    write_csv(out / "csv" / "name_mapping.csv", network["name_mapping"], ["entity_type", "normalized_name", "canonical_name"])
    write_csv(out / "group_review.csv", review, list(review[0].keys()) if review else ["entity_type"])
    return network


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--extract-dir", required=True)
    p.add_argument("--out-dir", default=None)
    p.add_argument("--cache-dir", required=True)
    p.add_argument("--base-url", default="http://127.0.0.1:8000/v1")
    p.add_argument("--model", default="Qwen/Qwen3.5-9B")
    p.add_argument("--embed-model", default="sentence-transformers/all-mpnet-base-v2")
    p.add_argument("--device", default="cuda")
    p.add_argument("--group-batch", type=int, default=50, help="max rows per grouping prompt")
    p.add_argument("--merge-window", type=int, default=80, help="max groups per merge prompt")
    p.add_argument("--char-budget", type=int, default=9000, help="max JSON chars of rows per prompt (8k context)")
    p.add_argument("--max-merge-levels", type=int, default=2)
    p.add_argument("--merge-sim", type=float, default=0.60,
                   help="min name-embedding cosine to the group's anchor for an LLM-proposed merge to be accepted")
    p.add_argument("--min-merge-frac", type=float, default=0.005)
    p.add_argument("--concurrency", type=int, default=64)
    p.add_argument("--rate", type=float, default=20.0)
    a = p.parse_args()
    out = Path(a.out_dir or Path(a.extract_dir) / "harmonized")
    (out / "csv").mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s",
                        handlers=[logging.StreamHandler(), logging.FileHandler(out / "harmonize.log")])
    for n in ("httpx", "httpx2"):
        logging.getLogger(n).setLevel(logging.WARNING)

    papers = [json.loads(l) for l in open(Path(a.extract_dir) / "extractions.jsonl")]
    titles = {p["corpus_id"]: p["title"] for p in papers}
    from sentence_transformers import SentenceTransformer
    st = SentenceTransformer(a.embed_model, device=a.device)
    embed = lambda texts: st.encode(texts, batch_size=256, normalize_embeddings=True, show_progress_bar=False)
    llm = StructuredLLM(a.base_url, a.model, temperature=0.0, max_tokens=4096, enable_thinking=False,
                        concurrency=a.concurrency, rate=a.rate)
    h = Harmonizer(llm, Path(a.cache_dir), embed, a)

    all_units = {t: build_units(papers, t) for t in P.ENTITY_TYPES}

    async def run_all():  # one event loop for every LLM call (the async client can't hop loops)
        res = {}
        for t in P.ENTITY_TYPES:
            us = all_units[t]
            log.info("[%s] %d mentions -> %d exact-name units", t, sum(sum(u.names.values()) for u in us), len(us))
            res[t] = await h.group_type(t, us) if len(us) > 1 else \
                [{"canonical_name": u.name, "units": [i]} for i, u in enumerate(us)]
        return res

    all_groups = asyncio.run(run_all())
    write_outputs(out, papers, titles, all_units, all_groups,
                  {"model": a.model, "embed_model": a.embed_model, "llm_failures": h.n_llm_fail,
                   "gated": h.n_gated, "args": vars(a)})
    log.info("wrote %s (LLM call failures: %d, members split off by similarity gate: %d)", out, h.n_llm_fail, h.n_gated)


if __name__ == "__main__":
    main()
