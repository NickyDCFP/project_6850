"""Stage 2b: apply manual curation edits to a harmonized network.

Reads <extract-dir>/extractions.jsonl and <harmonized-dir>/harmonized_network.json (its name_mapping is the
starting grouping), applies the edits in a curation CSV in file order, and writes a full set of harmonize
outputs (same files/format as harmonize.py) to --out-dir. Run characterize.py on --out-dir afterwards:
groups whose evidence is unchanged hit the characterization cache; edited groups are re-characterized.

Curation CSV columns: entity_type, action, name, target, note
  merge   group `name` is absorbed into group `target` (the merged group keeps the name `target`)
  move    original variant `name` (as extracted; matched case/punctuation-insensitively) moves out of its
          current group into group `target`; `target` is created if it does not exist
  rename  group `name` is renamed to `target` (merges into `target` if that group already exists)
Group names are matched exactly against current canonical names. Any edit that names something that does
not exist is an error, so stale edits are caught rather than silently skipped.
"""

import argparse
import csv
import json
import logging
from collections import defaultdict
from pathlib import Path

import lexis_prompts as P
from harmonize import build_units, norm_name, write_outputs

log = logging.getLogger("lexis.curate")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--extract-dir", required=True)
    p.add_argument("--harmonized-dir", required=True)
    p.add_argument("--curation", required=True)
    p.add_argument("--out-dir", required=True)
    a = p.parse_args()
    out = Path(a.out_dir)
    (out / "csv").mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s",
                        handlers=[logging.StreamHandler(), logging.FileHandler(out / "curate.log", mode="w")])

    papers = [json.loads(l) for l in open(Path(a.extract_dir) / "extractions.jsonl")]
    titles = {p["corpus_id"]: p["title"] for p in papers}
    base = json.load(open(Path(a.harmonized_dir) / "harmonized_network.json"))
    mapping = {(m["entity_type"], m["normalized_name"]): m["canonical_name"] for m in base["name_mapping"]}
    all_units = {t: build_units(papers, t) for t in P.ENTITY_TYPES}

    # current grouping: canonical name -> set of unit keys
    groups = {t: defaultdict(set) for t in P.ENTITY_TYPES}
    for t in P.ENTITY_TYPES:
        for u in all_units[t]:
            groups[t][mapping.get((t, u.key), u.name)].add(u.key)

    edits = [r for r in csv.DictReader(open(a.curation)) if r.get("action", "").strip()]
    errors, n_done = [], 0
    for i, e in enumerate(edits, 2):
        t, act, name, target = e["entity_type"].strip(), e["action"].strip(), e["name"].strip(), e["target"].strip()
        g = groups.get(t)
        if g is None:
            errors.append(f"line {i}: unknown entity_type {t!r}")
            continue
        if act in ("merge", "rename"):
            if name not in g:
                errors.append(f"line {i}: {act}: no {t} group named {name!r}")
                continue
            if name == target:
                continue
            g[target] |= g.pop(name)
        elif act == "move":
            k = norm_name(name)
            src = next((c for c, ks in g.items() if k in ks), None)
            if src is None:
                errors.append(f"line {i}: move: no {t} variant named {name!r}")
                continue
            g[src].discard(k)
            if not g[src]:
                del g[src]
            g[target].add(k)
        else:
            errors.append(f"line {i}: unknown action {act!r}")
            continue
        n_done += 1
    if errors:
        for x in errors:
            log.error(x)
        raise SystemExit(f"{len(errors)} curation edits failed; nothing written")

    all_groups = {}
    for t in P.ENTITY_TYPES:
        idx = {u.key: i for i, u in enumerate(all_units[t])}
        all_groups[t] = [{"canonical_name": c, "units": sorted(idx[k] for k in ks)} for c, ks in g_items(groups[t])]
        log.info("[%s] %d groups before curation -> %d after", t,
                 len({c for (tt, _), c in mapping.items() if tt == t}), len(all_groups[t]))
    write_outputs(out, papers, titles, all_units, all_groups,
                  {**base.get("meta", {}), "curated_from": str(a.harmonized_dir), "curation_file": str(a.curation),
                   "n_curation_edits": n_done})
    log.info("applied %d curation edits; wrote %s", n_done, out)


def g_items(g):
    return sorted(((c, ks) for c, ks in g.items() if ks), key=lambda x: x[0])


if __name__ == "__main__":
    main()
