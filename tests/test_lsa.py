"""Regression tests for optional LSA retrieval on the full-text collection."""
from pathlib import Path

import numpy as np
import pytest

from incident_retrieval.evaluate import read_qrels, read_queries
from incident_retrieval.experiment import run_experiment
from incident_retrieval.retrieval import LSAIndex, Retriever, read_corpus

ROOT = Path(__file__).resolve().parents[1]


def evaluation_data():
    docs = read_corpus(ROOT / "data/alerts.jsonl")
    queries = read_queries(ROOT / "data/evaluation_queries.csv")
    qrels = read_qrels(ROOT / "data/fulltext_reviewed.csv")
    return docs, queries, qrels


def test_lsa_returns_finite_document_scores_without_model_download():
    docs, _, _ = evaluation_data()
    model = LSAIndex(docs)
    scores = model.scores("trapped pressure valve operator")
    assert scores.shape == (16,)
    assert np.all(np.isfinite(scores))
    assert model.components == 8
    assert np.allclose(model.scores("zzzzunknowntokennotincorpus"), 0.0)


def test_lsa_and_hybrid_are_deterministic():
    docs, _, _ = evaluation_data()
    x = Retriever(docs, use_lsa=True)
    y = Retriever(docs, use_lsa=True)
    for method in ("lsa", "lsa_hybrid"):
        assert [d["id"] for d, _ in x.rank("crane wire rope corrosion", method)] == [
            d["id"] for d, _ in y.rank("crane wire rope corrosion", method)]
        assert len(x.rank("crane wire rope corrosion", method, top_k=6)) == 6


def test_lsa_method_requires_explicit_loading():
    docs, _, _ = evaluation_data()
    with pytest.raises(ValueError, match="LSA was not loaded"):
        Retriever(docs).rank("valve", method="lsa")


def test_lsa_experiment_uses_full_text_and_reviewed_judgments():
    docs, queries, qrels = evaluation_data()
    report, rows = run_experiment(docs, queries, qrels,
                                  methods=["bm25", "field_bm25", "lsa", "lsa_hybrid"])
    assert not report["sample_only"]
    assert report["full_pdf_document_count"] == 16
    assert report["judgments"]["judged_pairs"] == 320
    assert "NOT pretrained neural" in report["method_settings"]["lsa"]
    assert "NOT the planned MiniLM" in report["method_settings"]["lsa_hybrid"]
    assert len(rows) == 20 * 4
    assert set(report["metrics"]) == {"bm25", "field_bm25", "lsa", "lsa_hybrid"}
