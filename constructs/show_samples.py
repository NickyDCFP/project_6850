"""Pretty-print the first N per-paper extraction records (kept entities/relationships and dropped items)."""

import argparse
import json
import textwrap

ENTITY_TYPES = ["constructs", "measurements", "behaviors"]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("extractions")
    p.add_argument("-n", type=int, default=3)
    a = p.parse_args()
    with open(a.extractions) as f:
        recs = [json.loads(l) for _, l in zip(range(a.n), f)]
    for r in recs:
        print("=" * 100)
        print(f'{r["corpus_id"]}  |  {r["venue"]} {r["year"]}  |  s2={r["s2_paper_id"]}')
        print(textwrap.fill(r["title"], 100))
        print(textwrap.fill("summary: " + r["paper_summary"], 100, subsequent_indent="  "))
        print(f'stats: {r["stats"]}')
        for t in ENTITY_TYPES:
            print(f"  {t} ({len(r['entities'][t])})")
            for e in r["entities"][t]:
                print(f'    - {e["name"]}: {e["description"]}')
                for s in e["source_snippets"]:
                    print(f'        «{s["text"]}» [{s["score"]}]')
        print(f"  relationships ({len(r['relationships'])})")
        for x in r["relationships"]:
            print(f'    - {x["source"]} --{x["type"]}--> {x["target"]}\n        «{x["evidence"]}» [{x["evidence_score"]}]')
        if r["dropped"]:
            print(f"  DROPPED ({len(r['dropped'])})")
            for d in r["dropped"]:
                print(f'    - [{d["item"]}] {d["reason"]}: {d.get("name")}  «{d.get("text", "")[:150]}»')
    print("=" * 100)


if __name__ == "__main__":
    main()
