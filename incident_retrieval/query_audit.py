"""Title-only query-to-manifest audit BEFORE labeling or full experiments.

This identifies which draft questions lack an obvious title match. It does not
assess relevance and must never be used as qrels or experimental evidence.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

from .collect import read_source_manifest
from .evaluate import read_queries
from .retrieval import BM25, tokenize

# Common question vocabulary creates spurious overlap for title-level triage.
STOP = set("a an the and or in on of to for with from is are was were what how where which "
           "can do find look prior reports report cases case examples example incidents incident "
           "offshore occurred describe discuss caused related lead leading work worker workers "
           "associated involved involvement what would could have been a previous".split())


def audit_queries(queries: list[dict], sources: list[dict], top_k: int = 3) -> list[dict]:
    if top_k < 1:
        raise ValueError("top_k must be positive")
    docs = [{"id": s["id"], "title": s["title"], "text": s["title"]} for s in sources]
    model = BM25(docs)
    results = []
    for q in queries:
        specific = " ".join(word for word in tokenize(q["query"]) if word not in STOP)
        scores = model.scores(specific)
        ranked = sorted(range(len(docs)), key=lambda i: -scores[i])
        ids = [docs[i]["id"] for i in ranked[:top_k] if scores[i] > 0]
        titles = [docs[i]["title"] for i in ranked[:top_k] if scores[i] > 0]
        results.append({
            "query_id": q["query_id"], "query": q["query"],
            "specific_query_terms": specific,
            "title_candidates": "; ".join(ids),
            "candidate_titles": " | ".join(titles),
            "max_title_bm25_score": round(float(scores[ranked[0]]), 3),
            "screening_note": ("no_specific_title_match_review_full_text" if scores[ranked[0]] == 0
                               else "title_signal_only_review_full_text"),
            "relevance_judgments": "NOT MADE",
        })
    return results


def main() -> None:
    p = argparse.ArgumentParser(description="Check title-level candidates for draft evaluation questions")
    p.add_argument("--manifest", type=Path, default=Path("data/bsee_source_manifest_2026-11-22.csv"))
    p.add_argument("--queries", type=Path, default=Path("data/evaluation_queries.csv"))
    p.add_argument("--out", type=Path, default=Path("results/query_title_precheck.csv"))
    p.add_argument("--top", type=int, default=3)
    a = p.parse_args()
    rows = audit_queries(read_queries(a.queries), read_source_manifest(a.manifest), a.top)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    with a.out.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    summary = {"queries": len(rows), "title_match_missing": [r["query_id"] for r in rows
                 if r["screening_note"].startswith("no_specific")],
               "warning": "Title overlap cannot establish whether a full report answers the query"}
    a.out.with_suffix(".json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
