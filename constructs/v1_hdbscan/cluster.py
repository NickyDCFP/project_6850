"""Stage 2: embed constructs (name + definition), cluster with HDBSCAN, label clusters with the LLM.

Writes:
  <out>/construct_clusters.csv   one row per construct with its cluster id and membership probability
  <out>/cluster_review.csv       one row per cluster (plus a noise row) with the LLM's canonical label
                                 and empty review columns to fill in
  <out>/cluster.log
"""

import argparse
import asyncio
import csv
import json
import logging
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.cluster import HDBSCAN

from llm import JsonCache, NonRetryable, StructuredLLM
from schema import LABEL_SCHEMA, LABEL_SYSTEM, LABEL_USER

log = logging.getLogger("constructs.cluster")

MAX_MEMBERS_SHOWN = 40


def embed(texts: list[str], model_name: str, device: str) -> np.ndarray:
    from sentence_transformers import SentenceTransformer
    model = SentenceTransformer(model_name, device=device)
    return model.encode(texts, batch_size=128, normalize_embeddings=True, show_progress_bar=False)


def representative_order(idx: np.ndarray, emb: np.ndarray) -> np.ndarray:
    """Member indices sorted by cosine similarity to the cluster centroid (most central first)."""
    centroid = emb[idx].mean(0)
    centroid /= np.linalg.norm(centroid) + 1e-12
    return idx[np.argsort(-(emb[idx] @ centroid))]


async def label_clusters(df, emb, llm: StructuredLLM, cache: JsonCache):
    async def one(cid):
        idx = representative_order(np.where(df["cluster_id"].values == cid)[0], emb)
        shown = idx[:MAX_MEMBERS_SHOWN]
        members = "\n".join(f"{i + 1}. {df.at[j, 'name']}: {df.at[j, 'definition']}" for i, j in enumerate(shown))
        user = LABEL_USER.format(n_shown=len(shown), n_total=len(idx), members=members)
        key = json.dumps([user])
        hit = cache.get(key)
        if hit is None:
            try:
                data, meta = await llm.complete_json(LABEL_SYSTEM, user, LABEL_SCHEMA, "cluster_label")
            except (NonRetryable, RuntimeError) as e:
                log.error("labeling failed for cluster %s: %s", cid, e)
                return cid, None, shown
            hit = {"data": data, "meta": meta}
            cache.put(key, hit)
        return cid, hit["data"], shown

    cids = sorted(c for c in df["cluster_id"].unique() if c >= 0)
    return await asyncio.gather(*(one(c) for c in cids))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--extract-dir", required=True, help="output dir of extract.py")
    p.add_argument("--out-dir", default=None, help="defaults to <extract-dir>/clusters")
    p.add_argument("--cache-dir", required=True)
    p.add_argument("--base-url", default="http://127.0.0.1:8000/v1")
    p.add_argument("--model", default="Qwen/Qwen3.5-9B")
    p.add_argument("--embed-model", default="sentence-transformers/all-mpnet-base-v2")
    p.add_argument("--device", default="cuda")
    p.add_argument("--min-cluster-size", type=int, default=5)
    p.add_argument("--min-samples", type=int, default=None)
    p.add_argument("--concurrency", type=int, default=32)
    p.add_argument("--rate", type=float, default=20.0)
    args = p.parse_args()

    out = Path(args.out_dir or Path(args.extract_dir) / "clusters")
    out.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s",
                        handlers=[logging.StreamHandler(), logging.FileHandler(out / "cluster.log")])
    logging.getLogger("httpx").setLevel(logging.WARNING)

    df = pd.read_csv(Path(args.extract_dir) / "csv" / "constructs.csv", keep_default_na=False)
    log.info("%d constructs from %d papers", len(df), df["corpus_id"].nunique())
    if len(df) < 2:
        raise SystemExit("not enough constructs to cluster")

    texts = (df["name"].str.strip() + ": " + df["definition"].str.strip()).tolist()
    emb = embed(texts, args.embed_model, args.device)
    mcs = max(2, min(args.min_cluster_size, len(df) // 2))
    hdb = HDBSCAN(min_cluster_size=mcs, min_samples=args.min_samples, metric="euclidean",
                  cluster_selection_method="eom", copy=True).fit(emb)
    df["cluster_id"] = hdb.labels_
    df["membership_prob"] = np.round(hdb.probabilities_, 3)
    n_clusters = len(set(hdb.labels_) - {-1})
    log.info("HDBSCAN(min_cluster_size=%d): %d clusters, %d noise of %d", mcs, n_clusters,
             int((df["cluster_id"] < 0).sum()), len(df))

    llm = StructuredLLM(args.base_url, args.model, temperature=0.0, max_tokens=4096, enable_thinking=False,
                        concurrency=args.concurrency, rate=args.rate)
    ph = llm.prompt_hash(LABEL_SYSTEM, LABEL_USER, LABEL_SCHEMA)
    cache = JsonCache(Path(args.cache_dir) / "label", ph)
    labels = asyncio.run(label_clusters(df, emb, llm, cache))

    df["canonical_label"] = ""
    rows = []
    for cid, data, shown in labels:
        m = df["cluster_id"] == cid
        data = data or {}
        df.loc[m, "canonical_label"] = data.get("canonical_label", "")
        names = Counter(df.loc[m, "name"].str.strip().str.lower())
        outliers = [df.at[shown[k - 1], "name"] for k in data.get("outlier_member_numbers", []) if 1 <= k <= len(shown)]
        rows.append({
            "cluster_id": cid, "size": int(m.sum()), "n_papers": df.loc[m, "corpus_id"].nunique(),
            "canonical_label": data.get("canonical_label", ""),
            "canonical_definition": data.get("canonical_definition", ""),
            "coherence": data.get("coherence", ""), "label_failed": not data,
            "llm_outlier_members": "; ".join(outliers), "llm_rationale": data.get("rationale", ""),
            "member_names_with_counts": "; ".join(f"{n} ({c})" for n, c in names.most_common()),
            "representative_definitions": " | ".join(df.at[j, "definition"] for j in shown[:3]),
            "example_corpus_ids": "; ".join(df.loc[m, "corpus_id"].unique()[:5]),
            "review_decision": "", "corrected_label": "", "split_or_merge_with": "", "reviewer_notes": "",
        })
    rows.sort(key=lambda r: -r["size"])
    noise = df["cluster_id"] < 0
    if noise.any():
        names = Counter(df.loc[noise, "name"].str.strip().str.lower())
        rows.append({"cluster_id": -1, "size": int(noise.sum()), "n_papers": df.loc[noise, "corpus_id"].nunique(),
                     "canonical_label": "(noise: unclustered)", "member_names_with_counts":
                     "; ".join(f"{n} ({c})" for n, c in names.most_common()),
                     "review_decision": "", "corrected_label": "", "split_or_merge_with": "", "reviewer_notes": ""})

    df.to_csv(out / "construct_clusters.csv", index=False)
    with open(out / "cluster_review.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()) if rows else ["cluster_id"])
        w.writeheader()
        w.writerows(rows)
    log.info("wrote %s and %s", out / "construct_clusters.csv", out / "cluster_review.csv")


if __name__ == "__main__":
    main()
