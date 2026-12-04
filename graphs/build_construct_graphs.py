#!/usr/bin/env python3
"""Build construct graphs linked by shared measurement instruments (jangle detection across subfields).

Two construct names are linked when papers use the same measurement instrument for them, e.g. one paper
measures "Stereotypical bias" with StereoSet and another measures "Social bias" with StereoSet. Shared
instruments are evidence that differently-named constructs are operationalized the same way.

Design choices:
  1. Construct nodes are the names papers actually used, normalized only for case/punctuation/whitespace
     ("Gender Bias" == "gender bias"). They are NOT the harmonized groups, since harmonization merges exactly
     the naming differences this graph is meant to expose; the harmonized group is kept as a node attribute.
     Measurement instruments ARE harmonized ("CIFAR-10 evaluation" == "CIFAR-10") so reuse is recognized.
  2. Generic instruments are down-weighted: an instrument linked to k construct names contributes
     1/(k-1) to the edge weight (Newman's collaboration weighting), and instruments linked to more than
     --max-measurement-degree names ("User study", "Human evaluation", ...) are left out of the projection.
     `weight` sums these contributions and grows with how much each construct is studied; `similarity`
     = weight / sqrt(S_a * S_b), where S_c is construct c's total instrument weight, is in (0, 1] and says
     how much of two constructs' measurement profiles overlap (use it to rank jangle candidates).
     Only cross-paper evidence counts: an instrument links two names only if they come from different papers.
  3. Construct-instrument links come from same-abstract co-occurrence (denser); every edge also carries
     the same statistics computed from explicit "measured_by" relationships only (explicit_* attributes),
     and a separate explicit-only projection is written for checking results.
Subfield is approximated by venue (see SUBFIELD).

Run from the project_6850 root:
    pip install networkx
    python graphs/build_construct_graphs.py

Output (graphs/output/; gzip-compressed, ~20x smaller: nx.read_graphml / pandas.read_csv open them directly):
  construct_measurement_bipartite.graphml.gz  construct (C:) and measurement (M:) nodes, co-occurrence links
  construct_projection.graphml.gz             construct-construct, co-occurrence links (+ explicit_* attrs)
  construct_projection_explicit.graphml.gz    construct-construct, explicit measured_by links only
  construct_pairs.csv.gz                      every projection edge as a table, by similarity
  annual/<year>/construct_projection.graphml.gz  (and cumulative/<year>/ with --snapshots cumulative|both)
Inputs (the only construct-pipeline files kept in git): data/updated/constructs/lexis_full_v2/extractions.jsonl
and .../curated/csv/name_mapping.csv.
"""
import argparse
import csv
import gzip
import json
import math
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path

import networkx as nx

SUBFIELD = {"fat": "fairness_ethics", "aies": "fairness_ethics", "acl": "nlp", "neurips": "ml", "iclr": "ml",
            "icml": "ml", "satml": "security", "aaai": "general_ai"}
_HYPHENS = "‐‑‒–—―−"


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def norm_name(name):
    """Same exact-match normalization as constructs/harmonize.py: case, hyphens, punctuation, whitespace."""
    s = (name or "").strip().lower()
    for h in _HYPHENS:
        s = s.replace(h, "-")
    for ch in "-_/":
        s = s.replace(ch, " ")
    s = "".join(c if (c.isalnum() or c.isspace()) else " " for c in s)
    return " ".join(s.split())


def load(extractions, corpus, network):
    """Per-paper records: year, venue, subfield, construct names, and construct->instrument links."""
    meta = {str(p["corpus_id"]): p for p in read_jsonl(corpus)}
    if str(network).endswith(".csv"):
        with open(network, encoding="utf-8", newline="") as f:
            rows = list(csv.DictReader(f))
    else:
        rows = json.load(open(network, encoding="utf-8"))["name_mapping"]
    canon = {(m["entity_type"], m["normalized_name"]): m["canonical_name"] for m in rows}
    papers, skipped = [], Counter()
    for x in read_jsonl(extractions):
        pid = str(x["corpus_id"])
        m = meta.get(pid)
        if m is None or m.get("is_proceedings_record"):
            skipped["proceedings record" if m else "not in corpus"] += 1
            continue
        cons = {}
        for e in x["entities"]["constructs"]:
            k = norm_name(e["name"])
            if k and k not in cons:
                cons[k] = (e["name"], e["description"])
        meas = {canon.get(("measurements", norm_name(e["name"])), e["name"]) for e in x["entities"]["measurements"]
                if norm_name(e["name"])}
        explicit = set()
        for r in x["relationships"]:
            if r["type"] == "measured_by" and r["source_type"] == "constructs" and r["target_type"] == "measurements":
                c = norm_name(r["source"])
                if c in cons:
                    explicit.add((c, canon.get(("measurements", norm_name(r["target"])), r["target"])))
        papers.append({"id": pid, "year": int(m["year"]), "venue": str(m.get("venue") or ""),
                       "subfield": SUBFIELD.get(str(m.get("venue") or ""), "other"), "title": str(m.get("title") or ""),
                       "constructs": cons, "measurements": meas, "explicit": explicit})
    return papers, canon, skipped


def construct_nodes(papers, canon):
    names, defs, pids, years, venues, subs = (defaultdict(Counter), defaultdict(Counter), defaultdict(set),
                                               defaultdict(list), defaultdict(Counter), defaultdict(Counter))
    for p in papers:
        for k, (name, desc) in p["constructs"].items():
            names[k][name] += 1
            defs[k][desc] += 1
            pids[k].add(p["id"])
            years[k].append(p["year"])
            venues[k][p["venue"]] += 1
            subs[k][p["subfield"]] += 1
    nodes = {}
    for k in names:
        sub, n_sub = subs[k].most_common(1)[0]
        attrs = {"label": names[k].most_common(1)[0][0], "kind": "construct", "paper_count": len(pids[k]),
                 "first_year": min(years[k]), "last_year": max(years[k]),
                 "name_variants": "; ".join(n for n, _ in names[k].most_common()),
                 "harmonized_group": canon.get(("constructs", k), ""),
                 "dominant_subfield": sub, "dominant_subfield_share": round(n_sub / len(pids[k]), 3),
                 "definition": defs[k].most_common(1)[0][0][:400]}
        attrs.update({f"papers_{v}": n for v, n in sorted(venues[k].items())})
        attrs.update({f"papers_{s}": n for s, n in sorted(subs[k].items())})
        nodes[k] = attrs
    return nodes


def links(papers, explicit_only):
    """(construct, measurement) -> set of paper ids."""
    out = defaultdict(set)
    for p in papers:
        pairs = p["explicit"] if explicit_only else ((c, m) for c in p["constructs"] for m in p["measurements"])
        for c, m in pairs:
            out[(c, m)].add(p["id"])
    return out


def project(link, info, max_degree):
    """Construct-construct edges from shared instruments, cross-paper evidence only.
    Returns {(a, b): stats}, instrument breadth {m: k}, and the instruments left out as too generic."""
    by_m = defaultdict(dict)
    for (c, m), ps in link.items():
        by_m[m][c] = ps
    breadth = {m: len(cs) for m, cs in by_m.items()}
    generic = {m for m, k in breadth.items() if k > max_degree}
    strength = Counter()  # each construct's total instrument weight, to normalize edge weights
    for m, cs in by_m.items():
        if m not in generic and len(cs) >= 2:
            for c in cs:
                strength[c] += 1.0 / (len(cs) - 1)
    edges = {}
    for m, cs in by_m.items():
        if m in generic or len(cs) < 2:
            continue
        w = 1.0 / (len(cs) - 1)
        for a, b in combinations(sorted(cs), 2):
            pa, pb = cs[a], cs[b]
            pairs = [(x, y) for x in pa for y in pb if x != y]
            if not pairs:  # both names only ever tied to this instrument in the same single paper
                continue
            e = edges.setdefault((a, b), {"weight": 0.0, "measurements": [], "paper_pairs": 0,
                                          "cross_venue_pairs": 0, "cross_subfield_pairs": 0,
                                          "first_year": 9999, "papers": set(), "subfield_pairs": Counter()})
            e["weight"] += w
            e["measurements"].append((w, m))
            e["paper_pairs"] += len(pairs)
            for x, y in pairs:
                ix, iy = info[x], info[y]
                e["cross_venue_pairs"] += ix["venue"] != iy["venue"]
                e["cross_subfield_pairs"] += ix["subfield"] != iy["subfield"]
                e["subfield_pairs"]["|".join(sorted((ix["subfield"], iy["subfield"])))] += 1
                e["first_year"] = min(e["first_year"], max(ix["year"], iy["year"]))
                e["papers"].update((x, y))
    for (a, b), e in edges.items():
        e["similarity"] = e["weight"] / math.sqrt(strength[a] * strength[b])
    return edges, breadth, generic


def build(papers, canon, max_degree):
    info = {p["id"]: p for p in papers}
    nodes = construct_nodes(papers, canon)
    co_link, ex_link = links(papers, False), links(papers, True)
    co_edges, co_breadth, co_generic = project(co_link, info, max_degree)
    ex_edges, ex_breadth, ex_generic = project(ex_link, info, max_degree)

    meas_sets = defaultdict(set)
    for c, m in co_link:
        meas_sets[c].add(m)
    together = Counter()
    for p in papers:
        for a, b in combinations(sorted(p["constructs"]), 2):
            together[(a, b)] += 1

    def graph(edges, other=None):
        g = nx.Graph()
        used = {c for ab in edges for c in ab}
        for c in sorted(used):
            g.add_node(c, **nodes[c], n_measurements=len(meas_sets[c]))
        for (a, b), e in edges.items():
            ms = [m for _, m in sorted(e["measurements"], key=lambda t: (-t[0], t[1]))]
            union = meas_sets[a] | meas_sets[b]
            attrs = {"weight": round(e["weight"], 4), "similarity": round(e["similarity"], 4),
                     "shared_measurements": len(ms),
                     "measurements": "; ".join(ms), "paper_pairs": e["paper_pairs"],
                     "cross_venue_pairs": e["cross_venue_pairs"], "cross_subfield_pairs": e["cross_subfield_pairs"],
                     "cross_subfield": e["cross_subfield_pairs"] > 0,
                     "subfield_pairs": "; ".join(f"{k}:{v}" for k, v in e["subfield_pairs"].most_common()),
                     "jaccard": round(len(meas_sets[a] & meas_sets[b]) / len(union), 4) if union else 0.0,
                     "cooccur_papers": together[(a, b)], "first_year": e["first_year"],
                     "same_harmonized_group": bool(nodes[a]["harmonized_group"])
                                              and nodes[a]["harmonized_group"] == nodes[b]["harmonized_group"],
                     "papers": "; ".join(sorted(e["papers"])[:50])}
            if other is not None:
                o = other.get((a, b))
                attrs.update({"explicit_weight": round(o["weight"], 4) if o else 0.0,
                              "explicit_shared_measurements": len(o["measurements"]) if o else 0,
                              "explicit_measurements": "; ".join(sorted(m for _, m in o["measurements"])) if o else ""})
            g.add_edge(a, b, **attrs)
        return g

    proj = graph(co_edges, ex_edges)
    proj_ex = graph(ex_edges)
    proj.graph.update(max_measurement_degree=max_degree, excluded_generic_measurements="; ".join(sorted(co_generic)))
    proj_ex.graph.update(max_measurement_degree=max_degree, excluded_generic_measurements="; ".join(sorted(ex_generic)))

    bip = nx.Graph()
    for (c, m), ps in co_link.items():
        cn, mn = "C:" + c, "M:" + m
        if cn not in bip:
            bip.add_node(cn, **nodes[c], bipartite=0)
        if mn not in bip:
            bip.add_node(mn, label=m, kind="measurement", bipartite=1, construct_degree=co_breadth[m],
                         generic=m in co_generic)
        ys = sorted(info[p]["year"] for p in ps)
        bip.add_edge(cn, mn, weight=len(ps), explicit_papers=len(ex_link.get((c, m), ())),
                     first_year=ys[0], last_year=ys[-1], years=",".join(map(str, ys)),
                     papers="; ".join(sorted(ps)[:50]))
    return proj, proj_ex, bip, co_generic


def write_pairs(g, path):
    cols = ["source_label", "target_label", "similarity", "weight", "shared_measurements", "measurements", "cross_subfield",
            "cross_subfield_pairs", "subfield_pairs", "source_dominant_subfield", "target_dominant_subfield",
            "source_paper_count", "target_paper_count", "same_harmonized_group", "source_harmonized_group",
            "target_harmonized_group", "jaccard", "cooccur_papers", "explicit_weight",
            "explicit_shared_measurements", "explicit_measurements", "paper_pairs", "cross_venue_pairs",
            "first_year", "source", "target"]
    rows = []
    for a, b, d in g.edges(data=True):
        na, nb = g.nodes[a], g.nodes[b]
        rows.append({**d, "source": a, "target": b, "source_label": na["label"], "target_label": nb["label"],
                     "source_dominant_subfield": na["dominant_subfield"], "target_dominant_subfield": nb["dominant_subfield"],
                     "source_paper_count": na["paper_count"], "target_paper_count": nb["paper_count"],
                     "source_harmonized_group": na["harmonized_group"], "target_harmonized_group": nb["harmonized_group"]})
    rows.sort(key=lambda r: (-r["similarity"], -r["shared_measurements"], -r["weight"], r["source_label"]))
    with gzip.open(path, "wt", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


def snapshots(papers, canon, out, mode, max_degree):
    for year in sorted({p["year"] for p in papers}):
        subset = [p for p in papers if (p["year"] <= year if mode == "cumulative" else p["year"] == year)]
        proj, _, _, _ = build(subset, canon, max_degree)
        directory = out / mode / str(year)
        directory.mkdir(parents=True, exist_ok=True)
        nx.write_graphml(proj, directory / "construct_projection.graphml.gz")
        print(f"{mode} {year}: constructs {proj.number_of_nodes()} / {proj.number_of_edges()} edges "
              f"({sum(d['cross_subfield'] for _, _, d in proj.edges(data=True))} cross-subfield)")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--corpus", type=Path, default=Path("data/updated/corpus.jsonl"))
    parser.add_argument("--extractions", type=Path, default=Path("data/updated/constructs/lexis_full_v2/extractions.jsonl"))
    parser.add_argument("--network", type=Path,
                        default=Path("data/updated/constructs/lexis_full_v2/curated/csv/name_mapping.csv"),
                        help="harmonization name mapping (name_mapping.csv, or a harmonized_network*.json): "
                             "groups instruments and labels construct groups")
    parser.add_argument("--out", type=Path, default=Path("graphs/output"))
    parser.add_argument("--max-measurement-degree", type=int, default=100,
                        help="leave out instruments linked to more than this many construct names")
    parser.add_argument("--snapshots", choices=["none", "annual", "cumulative", "both"], default="annual")
    args = parser.parse_args()
    papers, canon, skipped = load(args.extractions, args.corpus, args.network)
    args.out.mkdir(parents=True, exist_ok=True)
    proj, proj_ex, bip, generic = build(papers, canon, args.max_measurement_degree)
    nx.write_graphml(bip, args.out / "construct_measurement_bipartite.graphml.gz")
    nx.write_graphml(proj, args.out / "construct_projection.graphml.gz")
    nx.write_graphml(proj_ex, args.out / "construct_projection_explicit.graphml.gz")
    write_pairs(proj, args.out / "construct_pairs.csv.gz")

    n_c = sum(d["kind"] == "construct" for _, d in bip.nodes(data=True))
    cross = sum(d["cross_subfield"] for _, _, d in proj.edges(data=True))
    print(f"Papers: {len(papers)} (skipped: {dict(skipped)})")
    print(f"Bipartite: {n_c} construct names, {bip.number_of_nodes() - n_c} measurement instruments, "
          f"{bip.number_of_edges()} links")
    print(f"Projection (co-occurrence): {proj.number_of_nodes()} constructs, {proj.number_of_edges()} edges, "
          f"{cross} cross-subfield, {sum(d['explicit_weight'] > 0 for _, _, d in proj.edges(data=True))} "
          f"also supported by explicit measured_by")
    print(f"Projection (explicit measured_by only): {proj_ex.number_of_nodes()} constructs, {proj_ex.number_of_edges()} edges")
    print(f"Left out {len(generic)} generic instruments (> {args.max_measurement_degree} construct names): "
          + "; ".join(sorted(generic)[:12]) + (" ..." if len(generic) > 12 else ""))
    if args.snapshots in ("annual", "both"):
        snapshots(papers, canon, args.out, "annual", args.max_measurement_degree)
    if args.snapshots in ("cumulative", "both"):
        snapshots(papers, canon, args.out, "cumulative", args.max_measurement_degree)
    print("NOTE: Constructs and instruments are LLM-extracted from abstracts (Qwen3.5-9B); most links come from one paper.")
    print("NOTE: Subfield is approximated by venue: " + ", ".join(f"{v}={s}" for v, s in SUBFIELD.items()) + ".")
    print("NOTE: Some 'measurements' are training methods (e.g. DPO, RLHF); sharing one means shared method, not shared measure.")


if __name__ == "__main__":
    main()
