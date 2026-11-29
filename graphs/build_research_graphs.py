#!/usr/bin/env python3
"""Build coauthorship and within-corpus citation graphs from project_6850.

Run from repository root:
    pip install networkx
    python graphs/build_research_graphs.py

Output: graphs/output/{coauthorship,citations}.graphml and annual snapshots.
"""
import argparse
import csv
import json
from collections import Counter
from itertools import combinations
from pathlib import Path
import networkx as nx


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def build(papers, edge_path):
    co = nx.Graph()
    ci = nx.DiGraph()
    by_id = {}
    collaborations = {}
    for p in papers:
        pid = str(p["corpus_id"])
        if pid in by_id:
            raise ValueError(f"Duplicate corpus_id: {pid}")
        by_id[pid] = p
        year = int(p["year"])
        # The source includes 14 proceedings-volume records, not research papers.
        if p.get("is_proceedings_record"):
            continue
        authors = list(dict.fromkeys(str(a).strip() for a in (p.get("authors_first_last") or []) if a and str(a).strip()))
        ci.add_node(pid, title=str(p.get("title") or ""), year=year,
                    venue=str(p.get("venue") or ""), origin=str(p.get("origin") or ""),
                    author_count=len(authors))
        for a in authors:
            if a not in co:
                co.add_node(a, first_year=year, last_year=year, paper_count=0)
            co.nodes[a]["paper_count"] += 1
            co.nodes[a]["first_year"] = min(co.nodes[a]["first_year"], year)
            co.nodes[a]["last_year"] = max(co.nodes[a]["last_year"], year)
        for a, b in combinations(sorted(authors), 2):
            if not co.has_edge(a, b):
                co.add_edge(a, b, weight=0)
            co[a][b]["weight"] += 1
            collaborations.setdefault((a, b), []).append(year)
    for (a, b), years in collaborations.items():
        co[a][b]["first_year"] = min(years)
        co[a][b]["last_year"] = max(years)
        co[a][b]["years"] = ",".join(map(str, sorted(years)))
    invalid = 0
    with open(edge_path, encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            src, dst = row["citing_id"], row["cited_id"]
            if src in ci and dst in ci and src != dst:
                ci.add_edge(src, dst, year=ci.nodes[src]["year"])
            else:
                invalid += 1
    return co, ci, by_id, invalid


def snapshots(papers, edge_path, out, mode, full_citation):
    years = sorted({int(p["year"]) for p in papers if not p.get("is_proceedings_record")})
    for year in years:
        subset = [p for p in papers if not p.get("is_proceedings_record") and
                  (int(p["year"]) <= year if mode == "cumulative" else int(p["year"]) == year)]
        co, ci, _, _ = build(subset, edge_path)
        if mode == "annual":
            # Count citations made in this publication year, including citations to older corpus papers.
            # Include citing-year papers with zero observed within-corpus references.
            ci = nx.DiGraph()
            ci.add_nodes_from((pid, data.copy()) for pid, data in full_citation.nodes(data=True)
                              if data["year"] == year)
            for u, v, data in full_citation.edges(data=True):
                if data["year"] == year:
                    if u not in ci:
                        ci.add_node(u, **full_citation.nodes[u])
                    if v not in ci:
                        ci.add_node(v, **full_citation.nodes[v])
                    ci.add_edge(u, v, **data)
        directory = out / mode / str(year)
        directory.mkdir(parents=True, exist_ok=True)
        nx.write_graphml(co, directory / "coauthorship.graphml")
        nx.write_graphml(ci, directory / "citations.graphml")
        print(f"{mode} {year}: coauthors {co.number_of_nodes()} / {co.number_of_edges()} edges; "
              f"citations {ci.number_of_nodes()} / {ci.number_of_edges()} edges")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--corpus", type=Path, default=Path("data/updated/corpus.jsonl"))
    parser.add_argument("--edges", type=Path, default=Path("data/updated/citations/edges.csv"))
    parser.add_argument("--out", type=Path, default=Path("graphs/output"))
    parser.add_argument("--snapshots", choices=["none", "annual", "cumulative", "both"], default="annual")
    args = parser.parse_args()
    papers = list(read_jsonl(args.corpus))
    args.out.mkdir(parents=True, exist_ok=True)
    co, ci, by_id, invalid = build(papers, args.edges)
    nx.write_graphml(co, args.out / "coauthorship.graphml")
    nx.write_graphml(ci, args.out / "citations.graphml")
    print(f"Source rows: {len(papers)} (excluded proceedings: {sum(bool(p.get('is_proceedings_record')) for p in papers)})")
    print(f"Coauthors: {co.number_of_nodes()} nodes, {co.number_of_edges()} edges")
    print(f"Citations: {ci.number_of_nodes()} nodes, {ci.number_of_edges()} edges")
    print(f"Ignored citation rows (excluded record, absent endpoint, or self-loop): {invalid}")
    if args.snapshots in ("annual", "both"):
        snapshots(papers, args.edges, args.out, "annual", ci)
    if args.snapshots in ("cumulative", "both"):
        snapshots(papers, args.edges, args.out, "cumulative", ci)
    print("NOTE: Author nodes are normalized display names, not disambiguated author IDs.")
    print("NOTE: Annual citation snapshots include older cited papers; edges are grouped by citing year.")


if __name__ == "__main__":
    main()
