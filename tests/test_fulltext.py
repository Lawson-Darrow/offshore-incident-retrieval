from pathlib import Path

import pytest

from incident_retrieval.fields import extract_fields
from incident_retrieval.page_evidence import best_page
from incident_retrieval.retrieval import Retriever, read_corpus

ROOT = Path(__file__).resolve().parents[1]


def test_fatigue_query_points_to_original_alert_page():
    docs = read_corpus(ROOT / "data/alerts.jsonl")
    doc, _ = Retriever(docs).rank("fatigue cracking pipe nipple", top_k=1)[0]
    assert doc["id"] == "bsee-502"
    assert "¾-Inch" in doc["title"]
    page, excerpt = best_page(doc["text"].split("\f"), "fatigue cracking pipe nipple")
    assert page == 1 and "[Fatigue]" in excerpt


def test_long_wrapped_recommendation_heading():
    fields, _ = extract_fields(
        "Findings: A pin failed.\nTo help prevent similar incidents, the Bureau of Safety and Environmental\nEnforcement recommends that operators do the following:\nInspect lifting pins."
    )
    assert "Inspect lifting pins" in fields["corrective_actions"]
    assert "Inspect lifting pins" not in fields["causes"]


def test_reported_unresolved_cause_stays_in_narrative():
    fields, _ = extract_fields(
        "Background: The cause of the dislodged part is under investigation."
    )
    assert not fields["causes"]


def test_unmatched_lexical_query_returns_no_reports():
    docs = read_corpus(ROOT / "data/alerts.jsonl")
    assert Retriever(docs).rank("xylophonicz", method="bm25") == []


def test_packaged_minilm_on_new_text():
    if not (ROOT / "models/minilm/onnx/model.onnx").exists():
        pytest.skip("Optional model download")
    pytest.importorskip("onnxruntime")
    pytest.importorskip("tokenizers")
    import numpy as np

    from incident_retrieval.onnx_minilm import MiniLMEncoder

    vectors = MiniLMEncoder(ROOT / "models/minilm").encode(
        ["a worker was hurt", "a crew member sustained an injury", "the clouds are white"]
    )
    assert vectors.shape == (3, 384)
    assert np.allclose(np.linalg.norm(vectors, axis=1), 1, atol=1e-5)
    assert vectors[0] @ vectors[1] > vectors[0] @ vectors[2]
