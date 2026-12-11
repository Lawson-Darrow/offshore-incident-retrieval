"""Generate a spreadsheet-friendly relevance-judgment pool from retrieval results.

Open the CSV, enter relevance 0/1/2 for every row, then evaluate it.
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

from .evaluate import read_queries
from .retrieval import METHODS, Retriever, read_corpus


def make_pool(docs: list[dict], queries: list[dict], methods: list[str], top_k: int) -> list[dict]:
    retriever = Retriever(docs, use_dense=any(m in {"dense", "hybrid", "field_hybrid"} for m in methods),
                          use_lsa=any(m in {"lsa", "lsa_hybrid"} for m in methods))
    rows = []
    for query in queries:
        candidates = {}
        for method in methods:
            for doc, _ in retriever.rank(query["query"], method, top_k):
                candidates[doc["id"]] = doc
        for doc_id in sorted(candidates):
            doc = candidates[doc_id]
            rows.append({"query_id": query["query_id"], "doc_id": doc_id,
                         "relevance": "", "query": query["query"],
                         "document_title": doc["title"], "source_url": doc.get("source_url", "")})
    return rows


def main() -> None:
    p = argparse.ArgumentParser(description="Create pooled candidate judgments")
    p.add_argument("--corpus", type=Path, default=Path("data/alerts.jsonl"))
    p.add_argument("--queries", type=Path, default=Path("data/evaluation_queries.csv"))
    p.add_argument("--out", type=Path, default=Path("data/judgments_to_fill.csv"))
    p.add_argument("--methods", nargs="+", choices=METHODS, default=["bm25"])
    p.add_argument("--top", type=int, default=10)
    p.add_argument("--full", action="store_true", help="Create exhaustive query-by-document labels for small corpora")
    args = p.parse_args()
    docs, queries = read_corpus(args.corpus), read_queries(args.queries)
    if args.full:
        rows = [
            {"query_id": q["query_id"], "doc_id": d["id"], "relevance": "",
             "query": q["query"], "document_title": d["title"],
             "source_url": d.get("source_url", "")}
            for q in queries for d in docs
        ]
    else:
        rows = make_pool(docs, queries, args.methods, args.top)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=["query_id", "doc_id", "relevance", "query", "document_title", "source_url"])
        writer.writeheader()
        writer.writerows(rows)
    print(f"Wrote {len(rows)} candidate relevance judgments to {args.out}")
    print("Set relevance to 0, 1, or 2 on every row. The first three columns are used by evaluate.")
    if args.full:
        print("This is an EXHAUSTIVE judgment grid; completed labels support strict evaluation.")
    else:
        print("WARNING: pooled judgments are incomplete; use --full for an exhaustive small-corpus benchmark.")


if __name__ == "__main__":
    main()
