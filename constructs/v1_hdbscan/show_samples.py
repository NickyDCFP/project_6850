"""Pretty-print the first N extraction records (kept items and dropped items) for manual checking."""

import argparse
import json
import textwrap

from schema import ENTITY_TYPES


def fmt_item(etype, it):
    span = f'  «{it["evidence_span"]}» [{it.get("evidence_match_score")}]'
    if etype == "constructs":
        head = f'{it["id"]} {it["name"]} ({it["definition_status"]}): {it["definition"]}'
    elif etype == "instruments":
        head = f'{it["id"]} {it["name"]} [{it["kind"]}]'
    elif etype in ("operationalizations", "behavioral_indicators"):
        head = f'{it["id"]} {it["description"]}'
    elif etype in ("measured_systems", "validity_evidence"):
        head = f'[{it["type"]}] {it["description"]}'
    elif etype == "relations":
        head = f'{it["source_id"]} --{it["relation"]}/{it["stance"]}--> {it["target_id"]}' + (
            f'  ({it["note"]})' if it.get("note") else "")
    else:
        head = it["description"]
    return f"    - {head}\n      {span}"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("extractions")
    p.add_argument("-n", type=int, default=3)
    args = p.parse_args()
    with open(args.extractions) as f:
        recs = [json.loads(l) for _, l in zip(range(args.n), f)]
    for r in recs:
        print("=" * 100)
        print(f'{r["corpus_id"]}  |  {r["venue"]} {r["year"]}  |  s2={r["s2_paper_id"]}')
        print(textwrap.fill(r["title"], 100))
        print(f'stats: {r["stats"]}')
        for etype in ENTITY_TYPES:
            items = r["extraction"][etype]
            print(f"  {etype} ({len(items)})")
            for it in items:
                print(fmt_item(etype, it))
        if r["dropped"]:
            print(f"  DROPPED ({len(r['dropped'])})")
            for d in r["dropped"]:
                desc = d.get("name") or d.get("description") or f'{d.get("source_id")}->{d.get("target_id")}'
                print(f'    - [{d["entity_type"]}] {d["reason"]}: {desc}\n      «{d.get("evidence_span")}»')
    print("=" * 100)


if __name__ == "__main__":
    main()
