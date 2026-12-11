import csv
from pathlib import Path

from incident_retrieval.evaluate import read_qrels, read_queries
from incident_retrieval.experiment import validate_judgments
from incident_retrieval.retrieval import read_corpus

ROOT = Path(__file__).resolve().parents[1]


def test_final_judgments_cover_the_collection_and_cite_valid_pages():
    docs = read_corpus(ROOT / "data/alerts.jsonl")
    queries = read_queries(ROOT / "data/evaluation_queries.csv")
    worksheet = ROOT / "data/fulltext_reviewed.csv"
    coverage = validate_judgments(docs, queries, read_qrels(worksheet))
    assert len(docs) == 16 and len(queries) == 20
    assert coverage["judged_pairs"] == 320

    by_id = {doc["id"]: doc for doc in docs}
    by_query = {item["query_id"]: item["query"] for item in queries}
    with worksheet.open(encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    positives = [row for row in rows if int(row["relevance"]) > 0]
    assert len(positives) == 84
    for row in rows:
        assert row["source_pdf"] == by_id[row["doc_id"]]["pdf_url"]
        assert row["query"] == by_query[row["query_id"]]
    for row in positives:
        pages = [int(page) for page in row["evidence_page"].split("-")]
        assert 1 <= pages[0] <= pages[-1] <= by_id[row["doc_id"]]["pages"]
        assert row["reviewer_notes"].strip()

