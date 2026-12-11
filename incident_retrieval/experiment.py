"""Reproducible multi-system comparison with judgment-coverage safeguards.

Run after reading and labeling BSEE documents. By default, refuse to report
metrics unless all query-document pairs in the selected corpus are judged.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

from .evaluate import (
    ndcg_at_k,
    precision_at_k,
    read_qrels,
    read_queries,
    reciprocal_rank,
)
from .retrieval import METHODS, Retriever, read_corpus

METRICS = ("P@5", "nDCG@10", "MRR")


def validate_judgments(
    docs: list[dict],
    queries: list[dict],
    qrels: dict[str, dict[str, int]],
    allow_pooled: bool = False,
) -> dict:
    doc_ids = {d["id"] for d in docs}
    query_ids = [q["query_id"] for q in queries]
    if len(set(query_ids)) != len(query_ids):
        raise ValueError("Duplicate query IDs")
    unknown_queries = sorted(set(qrels) - set(query_ids))
    unknown_documents = sorted({d for labels in qrels.values() for d in labels if d not in doc_ids})
    if unknown_queries or unknown_documents:
        raise ValueError(
            f"Unknown IDs in judgments: queries={unknown_queries}, documents={unknown_documents}"
        )
    total = len(docs) * len(queries)
    judged = sum(len(qrels.get(qid, {})) for qid in query_ids)
    per_query = {
        qid: {
            "judged": len(qrels.get(qid, {})),
            "missing": len(docs) - len(qrels.get(qid, {})),
            "relevant": sum(g > 0 for g in qrels.get(qid, {}).values()),
        }
        for qid in query_ids
    }
    if judged != total and not allow_pooled:
        raise ValueError(
            f"Incomplete judgments: {judged}/{total} query-document pairs. "
            "Fill the exhaustive --full annotation CSV, or explicitly use "
            "--allow-pooled with caution."
        )
    missing_queries = [qid for qid in query_ids if not qrels.get(qid)]
    if missing_queries:
        raise ValueError(f"No judgments for queries: {missing_queries}")
    return {
        "judged_pairs": judged,
        "total_pairs": total,
        "judgment_coverage": round(judged / total, 4),
        "policy": "pooled_unjudged_as_zero" if judged != total else "exhaustive",
        "zero_relevant_queries": [qid for qid, d in per_query.items() if d["relevant"] == 0],
        "per_query": per_query,
    }


def run_experiment(
    docs: list[dict],
    queries: list[dict],
    qrels: dict[str, dict[str, int]],
    methods: list[str] | None = None,
    allow_pooled: bool = False,
    onnx_model_dir: Path | None = None,
) -> tuple[dict, list[dict]]:
    methods = list(methods or METHODS)
    if not methods or any(m not in METHODS for m in methods):
        raise ValueError(f"Valid methods: {METHODS}")
    coverage = validate_judgments(docs, queries, qrels, allow_pooled=allow_pooled)
    retriever = Retriever(
        docs,
        use_dense=any(m in {"dense", "hybrid", "field_hybrid"} for m in methods),
        use_lsa=any(m in {"lsa", "lsa_hybrid"} for m in methods),
        onnx_model_dir=onnx_model_dir,
    )
    by_method = {}
    per_query_rows = []
    for method in methods:
        scores = {k: [] for k in METRICS}
        for q in queries:
            ranked = [d["id"] for d, _ in retriever.rank(q["query"], method, top_k=len(docs))]
            labels = qrels[q["query_id"]]
            measures = {
                "P@5": precision_at_k(ranked, labels),
                "nDCG@10": ndcg_at_k(ranked, labels),
                "MRR": reciprocal_rank(ranked, labels),
            }
            for name, value in measures.items():
                scores[name].append(value)
            per_query_rows.append(
                {
                    "method": method,
                    "query_id": q["query_id"],
                    **{name: round(val, 6) for name, val in measures.items()},
                    "top_5_ids": " ".join(ranked[:5]),
                }
            )
        by_method[method] = {k: round(sum(v) / len(v), 6) for k, v in scores.items()}
    full_pdf_count = sum(
        bool(d.get("pdf_url") and d.get("sha256") and d.get("pages"))
        and not d.get("sample_only", True)
        for d in docs
    )
    sample_or_unverified = full_pdf_count != len(docs)
    source_types = sorted({d.get("collection_method", "unspecified") for d in docs})
    result = {
        "document_count": len(docs),
        "query_count": len(queries),
        "full_pdf_document_count": full_pdf_count,
        "corpus_type": "pdf_byte_backed_text_requires_screening"
        if not sample_or_unverified
        else "pilot_or_unverified_not_full_pdf",
        "source_provenance_types": source_types,
        "method_settings": {
            "bm25": {"k1": 1.5, "b": 0.75},
            "bm25f_style": {"k1": 1.5, "field_weights": retriever.field_bm25.WEIGHTS},
            "dense": "sentence-transformers/all-MiniLM-L6-v2 (150-word chunks, 30-word overlap)",
            "hybrid": "reciprocal rank fusion k=60",
            "lsa": (
                "EXPLORATORY offline TF-IDF unigram/bigram + truncated SVD (max 8 components, "
                "fixed random_state=410); fitted on unsupervised current corpus, NOT pretrained neural embeddings"
            ),
            "lsa_hybrid": "RRF k=60 of BM25 and offline LSA ranks; NOT the planned MiniLM hybrid",
            "relevance": "0=irrelevant; 1=partially relevant; 2=highly relevant",
        },
        "judgments": coverage,
        "judgment_validation_scope": (
            "Judgment pair coverage validated by software only; "
            "relevance accuracy and annotator independence NOT verified"
        ),
        "metrics": by_method,
        "warning": "Incomplete pooled judgments treated as nonrelevant"
        if coverage["policy"] != "exhaustive"
        else None,
        "sample_only": sample_or_unverified,
        "interpretation_warning": (
            "Diagnostic only: not all inputs contain verified, full source PDF text; "
            "do not present as full-corpus results."
            if sample_or_unverified
            else None
        ),
    }
    return result, per_query_rows


def main() -> None:
    p = argparse.ArgumentParser(description="Compare lexical, semantic, hybrid, and field-aware IR")
    p.add_argument("--corpus", type=Path, default=Path("data/alerts.jsonl"))
    p.add_argument("--queries", type=Path, default=Path("data/evaluation_queries.csv"))
    p.add_argument("--qrels", type=Path, default=Path("data/fulltext_reviewed.csv"))
    p.add_argument(
        "--methods",
        choices=METHODS,
        nargs="+",
        default=["bm25", "dense", "hybrid", "field_bm25", "field_hybrid"],
    )
    p.add_argument(
        "--allow-pooled", action="store_true", help="Allow incomplete judgments (biased metrics)"
    )
    p.add_argument("--out", type=Path, default=Path("results/experiment.json"))
    p.add_argument("--onnx-model-dir", type=Path, help="Use the pinned offline MiniLM CPU export")
    args = p.parse_args()
    result, rows = run_experiment(
        read_corpus(args.corpus),
        read_queries(args.queries),
        read_qrels(args.qrels),
        args.methods,
        args.allow_pooled,
        args.onnx_model_dir,
    )
    if (
        args.onnx_model_dir
        or (Path(__file__).resolve().parents[1] / "models/minilm/onnx/model.onnx").is_file()
    ) and {"dense", "hybrid", "field_hybrid"}.intersection(args.methods):
        from .onnx_minilm import FILES, MODEL_ID, REVISION

        result["neural_encoder"] = {
            "model": MODEL_ID,
            "revision": REVISION,
            "sha256": FILES,
            "backend": "onnxruntime CPU, float32",
            "pooling": "masked mean and L2 normalization",
        }
    result["qrels_file"] = args.qrels.name
    result["qrels_sha256"] = hashlib.sha256(args.qrels.read_bytes()).hexdigest()
    if result["qrels_sha256"] == "eeea8f1c63bdb6ead39e3566e5bcacec03de65eb49d5021c1b3321adfa46a18e":
        result["judgment_validation_scope"] = (
            "Single full-text review covering all 320 query-report pairs. "
            "All positive grades carry PDF page evidence. No independent human validation."
        )
    if args.qrels.name == "pilot_provisional_qrels_16.csv":
        result["judgment_validation_scope"] = (
            "Provisional November summary-based grades reused for diagnostic comparison. Independent full-PDF grades pending."
        )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    per_query_file = args.out.with_name(args.out.stem + "_per_query.csv")
    with per_query_file.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["method", "query_id", *METRICS, "top_5_ids"])
        writer.writeheader()
        writer.writerows(rows)
    print(
        json.dumps(
            {
                "metrics": result["metrics"],
                "judgments": result["judgments"],
                "sample_only": result["sample_only"],
            },
            indent=2,
        )
    )
    print(f"Saved {args.out} and {per_query_file}")
    if result["sample_only"]:
        print("WARNING: excerpt-only sample data; diagnostic results are NOT full-corpus findings.")


if __name__ == "__main__":
    main()
