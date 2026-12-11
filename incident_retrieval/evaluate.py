"""Evaluate relevance judgments with P@5, nDCG@10, and MRR.

By default require exhaustive judgments; partial pooled evaluations are possible
only with an explicit opt-in because unjudged results are treated as nonrelevant.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path

from .retrieval import METHODS, Retriever, read_corpus


def ndcg_at_k(ranked_ids: list[str], labels: dict[str, int], k: int = 10) -> float:
    def dcg(grades: list[int]) -> float:
        return sum((2 ** grade - 1) / math.log2(i + 2)
                   for i, grade in enumerate(grades))
    actual = [labels.get(doc_id, 0) for doc_id in ranked_ids[:k]]
    ideal = sorted(labels.values(), reverse=True)[:k]
    normalizer = dcg(ideal)
    return dcg(actual) / normalizer if normalizer else 0.0


def precision_at_k(ranked_ids: list[str], labels: dict[str, int], k: int = 5) -> float:
    return sum(labels.get(doc_id, 0) > 0 for doc_id in ranked_ids[:k]) / k


def reciprocal_rank(ranked_ids: list[str], labels: dict[str, int]) -> float:
    for rank, doc_id in enumerate(ranked_ids, start=1):
        if labels.get(doc_id, 0) > 0:
            return 1.0 / rank
    return 0.0


def read_queries(path: Path) -> list[dict]:
    with path.open(newline="", encoding="utf-8-sig") as handle:
        queries = list(csv.DictReader(handle))
    if not queries or any(not row.get("query_id") or not row.get("query") for row in queries):
        raise ValueError("Queries file needs query_id and query columns with nonempty rows")
    if len({row["query_id"] for row in queries}) != len(queries):
        raise ValueError("Duplicate query IDs")
    return queries


def read_qrels(path: Path) -> dict[str, dict[str, int]]:
    results: dict[str, dict[str, int]] = {}
    with path.open(newline="", encoding="utf-8-sig") as handle:
        for row in csv.DictReader(handle):
            q = row.get("query_id", "").strip()
            doc = row.get("doc_id", "").strip()
            grade = row.get("relevance", "").strip()
            if not q or not doc or grade not in {"0", "1", "2"}:
                raise ValueError("Each qrels row needs query_id, doc_id, and relevance=0/1/2")
            if doc in results.get(q, {}):
                raise ValueError(f"Duplicate relevance judgment: {q}/{doc}")
            results.setdefault(q, {})[doc] = int(grade)
    if not results:
        raise ValueError(f"No relevance judgments found in {path}")
    return results


def evaluate(docs: list[dict], queries: list[dict], qrels: dict[str, dict[str, int]], method: str,
             allow_pooled: bool = False) -> dict:
    from .experiment import validate_judgments
    coverage = validate_judgments(docs, queries, qrels, allow_pooled=allow_pooled)
    retriever = Retriever(docs, use_dense=method in {"dense", "hybrid", "field_hybrid"},
                          use_lsa=method in {"lsa", "lsa_hybrid"})
    measures = {"P@5": [], "nDCG@10": [], "MRR": []}
    for item in queries:
        qid = item["query_id"]
        labels = qrels[qid]
        results = retriever.rank(item["query"], method=method, top_k=len(docs))
        ranked_ids = [doc["id"] for doc, _ in results]
        measures["P@5"].append(precision_at_k(ranked_ids, labels))
        measures["nDCG@10"].append(ndcg_at_k(ranked_ids, labels))
        measures["MRR"].append(reciprocal_rank(ranked_ids, labels))
    n = len(measures["P@5"])
    if n == 0:
        raise ValueError("No query IDs match the relevance judgments")
    return {"method": method, "evaluated_queries": n, "corpus_docs": len(docs),
            "metrics": {name: round(sum(values) / n, 4) for name, values in measures.items()},
            "judgment_coverage": coverage["judgment_coverage"],
            "warning": ("Unjudged documents treated as irrelevant; pooled labels may bias results."
                        if coverage["policy"] != "exhaustive" else None)}


def main() -> None:
    p = argparse.ArgumentParser(description="Evaluate retrieval against relevance judgments")
    p.add_argument("--corpus", type=Path, default=Path("data/alerts.jsonl"))
    p.add_argument("--queries", type=Path, default=Path("data/evaluation_queries.csv"))
    p.add_argument("--qrels", type=Path, default=Path("data/fulltext_reviewed.csv"))
    p.add_argument("--method", choices=METHODS, default="bm25")
    p.add_argument("--allow-pooled", action="store_true")
    a = p.parse_args()
    result = evaluate(read_corpus(a.corpus), read_queries(a.queries), read_qrels(a.qrels), a.method, a.allow_pooled)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
