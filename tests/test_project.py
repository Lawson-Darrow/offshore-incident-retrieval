from pathlib import Path

import fitz
import pytest

from incident_retrieval.annotation import make_pool
from incident_retrieval.collect import (
    extract_listing_entries,
    extract_pdf_url,
    text_from_pdf,
)
from incident_retrieval.evaluate import (
    ndcg_at_k,
    precision_at_k,
    read_queries,
    reciprocal_rank,
)
from incident_retrieval.experiment import run_experiment, validate_judgments
from incident_retrieval.fields import enrich_fields, extract_fields
from incident_retrieval.quality import inspect
from incident_retrieval.retrieval import (
    BM25,
    FieldBM25,
    Retriever,
    chunk_text,
    read_corpus,
    reciprocal_rank_fusion,
)

PROJECT_ROOT = Path(__file__).parents[1]
DOCS = read_corpus(PROJECT_ROOT / "tests/fixtures/alert_excerpts.jsonl")


def test_demo_is_explicitly_excerpts():
    assert len(DOCS) == 6
    assert all(d["sample_only"] for d in DOCS)
    assert len({d["id"] for d in DOCS}) == 6


def test_bm25_trapped_pressure():
    ranked = Retriever(DOCS).rank("trapped pressure during valve maintenance", top_k=2)
    assert [doc["id"] for doc, score in ranked] == ["bsee-509", "bsee-484"]


def test_bm25_corroded_crane():
    ranked = Retriever(DOCS).rank("corrosion on crane boom", top_k=1)
    assert ranked[0][0]["id"] == "bsee-511"


def test_bm25_equipment_variants():
    cases = [
        ("vibration fatigue compressor piping", "bsee-502"),
        ("magnetic lifting dropped steel plate", "bsee-500"),
        ("rental generator air shutoff fire", "bsee-504"),
        ("hydrate gas lift depressurizing", "bsee-484"),
    ]
    retriever = Retriever(DOCS)
    for query, expected in cases:
        assert retriever.rank(query, top_k=1)[0][0]["id"] == expected


def test_empty_query_returns_zero_bm25_scores():
    assert not any(BM25(DOCS).scores(""))


def test_chunk_overlap():
    original = " ".join(f"word{i}" for i in range(10))
    chunks = chunk_text(original, window_words=5, overlap_words=2)
    assert chunks[0] == "word0 word1 word2 word3 word4"
    assert chunks[1].startswith("word3 word4")
    assert len(chunks) == 4


def test_rrf_ranks_agreement():
    s = reciprocal_rank_fusion([0, 1, 2], [1, 0, 2])
    assert s[0] == pytest.approx(s[1])
    assert s[0] > s[2]


def test_retrieval_metrics():
    labels = {"a": 2, "b": 1, "c": 0}
    ids = ["c", "a", "b"]
    assert precision_at_k(ids, labels, 2) == 0.5
    assert reciprocal_rank(ids, labels) == 0.5
    assert ndcg_at_k(["a", "b", "c"], labels, 3) == pytest.approx(1.0)
    assert 0.0 < ndcg_at_k(ids, labels, 3) < 1.0


def test_listing_parser_supports_nonstandard_article_paths():
    sample = """
    <table><tbody>
     <tr><th>Number</th><th>Title</th><th>Date</th><th>Category</th></tr>
     <tr><td>511</td><td><a href='/falling-corroded-crane-component-results-in-near-miss'>Falling component</a></td>
         <td>12/05/2025</td><td>Cranes/Lifting, Personnel Safety</td></tr>
     <tr><td>509</td><td><a href='/safety-alerts/miscommunication-and-trapped-pressure-causes-injury'>Pressure</a></td>
         <td>12/03/2025</td><td>Equipment Maintenance, Gas Release</td></tr>
    </tbody></table>"""
    results = extract_listing_entries(sample)
    assert [x["id"] for x in results] == ["bsee-511", "bsee-509"]
    assert results[0]["categories"] == ["Cranes/Lifting", "Personnel Safety"]
    assert results[0]["issued_date"] == "12/05/2025"


def test_article_pdf_link_parser():
    html = '<div><a href="/sites/bsee.gov/files/2025-12/report.pdf">Official report</a></div>'
    assert extract_pdf_url(html, "https://www.bsee.gov/sample") == \
           "https://www.bsee.gov/sites/bsee.gov/files/2025-12/report.pdf"


def test_pdf_text_extraction():
    doc = fitz.open()
    page = doc.new_page()
    page.insert_text((72, 72), "Incident findings: Valve maintenance and trapped pressure.")
    data = doc.tobytes()
    doc.close()
    extracted, pages = text_from_pdf(data)
    assert pages == 1
    assert "Incident findings" in extracted
    assert "trapped pressure" in extracted


def test_annotation_pool():
    queries = read_queries(PROJECT_ROOT / "data" / "evaluation_queries.csv")
    assert len(queries) == 20
    pooled = make_pool(DOCS, queries[:2], ["bm25"], top_k=3)
    assert len(pooled) == 6
    assert all(row["relevance"] == "" for row in pooled)


def test_bm25f_retrieval():
    rank = Retriever(DOCS).rank("trapped pressure during valve maintenance", method="field_bm25")
    assert [d["id"] for d, _ in rank[:2]] == ["bsee-509", "bsee-484"]
    assert FieldBM25(DOCS).scores("").sum() == 0


def test_explicit_sections_split_without_conflation():
    source = """Safety Alert No. 509
Background:
Worker was repairing a control valve.

    Incident Findings:
Energy isolation permit was missing.

    To help prevent similar incidents in the future, BSEE recommends that crews consider the following:

    Verify zero energy state before starting repairs.

    – BSEE –
A Safety Alert is a tool used by BSEE to inform industry.
"""
    f, provenance = extract_fields(source)
    assert "repairing a control valve" in f["description"]
    assert "Energy isolation permit" in f["causes"]
    assert "Verify zero energy state" in f["corrective_actions"]
    assert "Verify zero energy state" not in f["causes"]
    assert provenance["causes"] == "explicit_heading"
    assert provenance["corrective_actions"] == "explicit_recommendation_phrase"


def test_no_invented_corrective_actions():
    f, provenance = extract_fields("A compressor part cracked due to fatigue. The crew evacuated.")
    assert "fatigue" in f["causes"]
    assert f["corrective_actions"] == ""
    assert provenance["corrective_actions"] == "missing"


def test_extraction_audit_and_quality_reject_demo_as_complete():
    result = inspect(DOCS)
    assert result["document_count"] == 6
    assert result["full_pdf_documents"] == 0
    assert result["sample_only_documents"] == 6
    assert len(result["review_flags"]) == 6


def test_strict_judgments_reject_partial_qrels():
    queries = [{"query_id": "q01", "query": "pressure"}]
    qrels = {"q01": {"bsee-509": 2}}
    with pytest.raises(ValueError, match="Incomplete judgments"):
        validate_judgments(DOCS, queries, qrels)
    flags = validate_judgments(DOCS, queries, qrels, allow_pooled=True)
    assert flags["policy"] == "pooled_unjudged_as_zero"


def test_experiment_runs_both_lexical_methods():
    queries = [{"query_id": "q01", "query": "trapped pressure valve maintenance"}]
    qrels = {"q01": {d["id"]: (2 if d["id"] == "bsee-509" else 0) for d in DOCS}}
    report, rows = run_experiment(DOCS, queries, qrels, methods=["bm25", "field_bm25"])
    assert report["judgments"]["policy"] == "exhaustive"
    assert report["sample_only"] is True
    assert report["metrics"]["bm25"]["MRR"] == 1
    assert report["metrics"]["field_bm25"]["MRR"] == 1
    assert len(rows) == 2


def test_missing_field_is_not_fabricated():
    doc = enrich_fields(DOCS[0])
    assert "description" in doc["fields"]
    assert not doc["fields"]["corrective_actions"] or "Always confirm" in doc["fields"]["corrective_actions"]


def test_unstructured_alert_separates_causal_cues_from_recommendations():
    narrative = """A lifting device failed during a transfer operation.
    Investigation revealed that equipment wear reduced lifting capacity.
    Workers did not identify the load-release hazard during planning.
    BSEE recommends that crews consider the following:
    Inspect lifting devices before use.
    Discuss hazards before the lift."""
    fields, methods = extract_fields(narrative)
    assert "equipment wear" in fields["causes"]
    assert methods["causes"] == "heuristic_cue_sentences"
    assert "Inspect lifting devices" in fields["corrective_actions"]
    assert "Inspect lifting devices" not in fields["causes"]


def test_collector_end_to_end_on_mocked_official_responses(tmp_path, monkeypatch):
    """Validates the pipeline with a synthetic PDF, not a live BSEE download."""
    from types import SimpleNamespace

    from incident_retrieval import collect as collector

    pdf = fitz.open()
    page = pdf.new_page()
    page.insert_text((50, 80), "Background:")
    for i in range(10):
        page.insert_text((50, 105 + i * 14),
                         "During maintenance a crew checked a valve in a pipe system.")
    page.insert_text((50, 260), "Incident Findings:")
    page.insert_text((50, 290), "Inadequate isolation contributed to the release of pressure during work.")
    page.insert_text((50, 400), "BSEE recommends that operators consider the following:")
    page.insert_text((50, 440), "Verify the energy state before disassembly or repairs.")
    pdf_bytes = pdf.tobytes()
    pdf.close()
    listing = """<table><tr><td>509</td>
       <td><a href='/safety-alerts/example'>Sample pressure incident</a></td>
       <td>12/03/2025</td><td>Gas Release</td></tr></table>"""
    detail = "<a href='/sites/bsee.gov/files/sample.pdf'>Download PDF</a>"

    def fake_fetch(session, url, timeout=25):
        if "?page=" in url:
            return SimpleNamespace(text=listing, url=url)
        if url.endswith("sample.pdf"):
            return SimpleNamespace(content=pdf_bytes, url=url)
        return SimpleNamespace(text=detail, url=url)

    monkeypatch.setattr(collector, "fetch", fake_fetch)
    result = collector.collect(1, 1, tmp_path / "alerts.jsonl", tmp_path / "pdfs", 0)
    assert result["documents"] == 1
    doc = read_corpus(tmp_path / "alerts.jsonl")[0]
    assert doc["sha256"]
    assert doc["pages"] == 1
    assert doc["fields"]["causes"]
    assert doc["field_provenance"]["causes"] == "explicit_heading"
    assert (tmp_path / "pdfs" / "bsee-509.pdf").exists()


def test_manifest_only_admits_verified_candidate_urls(tmp_path):
    from incident_retrieval.collect import read_source_manifest
    path = tmp_path / "links.csv"
    path.write_text(
        "number,title,issued_date,source_url,screening_status\n"
        "509,Valve event,2025-12-03,https://www.bsee.gov/safety-alerts/valve,candidate\n"
        "483,Scam warning,2024-04-15,https://www.bsee.gov/safety-alerts/scam,exclude_title_only\n"
        "505,Inspection survey,2025-08-11,https://www.bsee.gov/safety-alerts/inspection,advisory_review\n",
        encoding="utf-8",
    )
    assert [d["id"] for d in read_source_manifest(path)] == ["bsee-509"]
    assert [d["id"] for d in read_source_manifest(path, include_advisories=True)] == ["bsee-509", "bsee-505"]


def test_pdf_link_prefers_matching_alert_number():
    html = """<a href='/random-appendix.pdf'>Appendix</a>
    <a href='/files/BSEE-Alert-509.pdf'>Safety Alert 509</a>"""
    assert extract_pdf_url(html, "https://www.bsee.gov/example", 509).endswith("BSEE-Alert-509.pdf")


def test_pdf_alert_number_detection():
    from incident_retrieval.collect import detected_alert_number
    assert detected_alert_number("SAFETY ALERT\nSafety Alert No. 509\nBackground") == 509
    assert detected_alert_number("BSEE Safety Alert 484 - Pressure") == 484
    assert detected_alert_number("Incident summary, no number") is None


def test_screening_requires_human_inclusion_and_full_pdf(tmp_path):
    from incident_retrieval.screen import (
        apply_decisions,
        review_rows,
        write_review_sheet,
    )
    with pytest.raises(ValueError, match="actual extracted PDF"):
        review_rows(DOCS)
    real = [{**d, "sample_only": False, "pdf_url": f"https://www.bsee.gov/{d['id']}.pdf",
             "sha256": "abc123"} for d in DOCS[:2]]
    sheet = tmp_path / "screening.csv"
    assert write_review_sheet(real, sheet) == 2
    with pytest.raises(ValueError, match="decision must be"):
        apply_decisions(real, sheet)
    import csv
    with sheet.open(newline="", encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    rows[0]["decision"] = "include"
    rows[1]["decision"] = "exclude"
    rows[1]["reason"] = "No incident narrative on manual review"
    with sheet.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    included, audit = apply_decisions(real, sheet)
    assert len(included) == 1
    assert audit["excluded"] == 1
    assert included[0]["manual_screening"]["decision"] == "include"


def test_source_manifest_has_unique_official_links():
    import csv

    from incident_retrieval.collect import read_source_manifest
    manifest = PROJECT_ROOT / "data" / "bsee_source_manifest_2026-11-22.csv"
    with manifest.open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) >= 45
    assert len({r["number"] for r in rows}) == len(rows)
    assert all(r["source_url"].startswith("https://www.bsee.gov/") for r in rows)
    assert len(read_source_manifest(manifest)) >= 40

# Synthetic fixtures cover heading variants from the BSEE reports.
def test_mma_multi_incident_report_keeps_separate_evidence_fields():
    source = """MARINE MINERALS ADMINISTRATION
SAFETY ALERT
Safety Alert No. 522
Background:
Two platform crane incidents were investigated.
Incident 1:
A boom cable separated during a vessel lift.
Incident 1 Findings:
A sheave bearing seized under load.
Incident 2:
A load block fell onto a vessel deck.
Incident 2 Findings:
Corrosion blocked a bearing lubrication passage.
Therefore, MMA recommends that operators and their contractors consider the following:
Inspect bearing condition and lubrication.
CATEGORY: Dynamic Positioning
Train personnel to recognize abnormal sounds.
- MMA -
As of July 10, 2026, the Department of the Interior merged several agencies.
"""
    fields, source_methods = extract_fields(source)
    assert "boom cable separated" in fields["description"]
    assert "load block fell" in fields["description"]
    assert "sheave bearing seized" in fields["causes"]
    assert "Corrosion blocked" in fields["causes"]
    assert "Inspect bearing" in fields["corrective_actions"]
    assert "Train personnel" in fields["corrective_actions"]
    assert "As of July 10" not in fields["corrective_actions"]
    assert source_methods["causes"] == "explicit_heading"
    assert source_methods["corrective_actions"] == "explicit_recommendation_phrase"


def test_mma_generic_findings_and_advice_without_named_agency():
    source = """Background:
Two pipe slippage incidents damaged equipment.
Incident 1:
A work string dropped into the well.
Incident 2:
The rotary dies lost grip and the pipe slipped.
Findings:
The chosen pipe grade was harder than the gripping dies could hold.
Therefore, operators and their contractors should consider the following as appropriate:
Verify pipe compatibility and equipment condition.
- MMA -
"""
    fields, _ = extract_fields(source)
    assert "pipe slipped" in fields["description"]
    assert "harder than" in fields["causes"]
    assert "Verify pipe" in fields["corrective_actions"]
    assert "Verify pipe" not in fields["causes"]


def test_bsee_inline_incident_findings_and_long_name_recommendations():
    source = """Incident: A cable reached an energized bus bar during maintenance.
Findings: Communication between two crews was not established.
Contributing Factors:
The job safety analysis did not identify the energized hazard.
To help prevent similar incidents in the future, the Bureau of Safety and Environmental Enforcement recommends that crews do the following:
Confirm the energy isolation state before work.
"""
    fields, origins = extract_fields(source)
    assert "energized bus bar" in fields["description"]
    assert "Communication between two crews" in fields["causes"]
    assert "did not identify" in fields["causes"]
    assert "Confirm the energy" in fields["corrective_actions"]
    assert origins["corrective_actions"] == "explicit_recommendation_phrase"


def test_incident_analysis_and_additional_resources_do_not_leak_into_actions():
    source = """Workers were using unsuitable tools.
INCIDENT ANALYSIS
Inspections missed use of non-rated electrical tools.
BSEE recommends that operators and their contractors implement the following actions to reduce offshore risk:
Require pre-job tool inspections.
ADDITIONAL RESOURCES
A list of other technical standards and alerts.
- BSEE -
"""
    fields, origins = extract_fields(source)
    assert "Inspections missed" in fields["causes"]
    assert "Require pre-job tool" in fields["corrective_actions"]
    assert "technical standards" not in fields["corrective_actions"]
    assert origins["causes"] == "explicit_heading"


def test_manifest_accepts_official_direct_pdf_and_rejects_external(tmp_path):
    from incident_retrieval.collect import read_source_manifest
    p = tmp_path / "manifest.csv"
    p.write_text("number,title,source_url,screening_status,pdf_url\n"
                 "509,Sample,https://www.bsee.gov/safety-alerts/sample,candidate,"
                 "https://www.bsee.gov/sites/bsee.gov/files/509.pdf\n", encoding="utf-8")
    entry = read_source_manifest(p)[0]
    assert entry["pdf_url"].endswith("509.pdf")
    p.write_text(p.read_text().replace("www.bsee.gov/sites", "example.com/sites"), encoding="utf-8")
    with pytest.raises(ValueError, match="direct PDF"):
        read_source_manifest(p)


def test_official_direct_pdf_skips_article_lookup(tmp_path, monkeypatch):
    import csv
    from types import SimpleNamespace

    from incident_retrieval import collect as collector
    pdf = fitz.open()
    page = pdf.new_page()
    page.insert_text((72, 80), "Safety Alert No. 509")
    for idx in range(8):
        page.insert_text((72, 105 + idx * 16),
                         "Background: A worker was exposed to trapped pressure during maintenance.")
    pdfbytes = pdf.tobytes()
    pdf.close()
    manifest = tmp_path / "m.csv"
    with manifest.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["number", "title", "source_url", "screening_status", "pdf_url"])
        writer.writeheader()
        writer.writerow({"number": 509, "title": "Test", "source_url": "https://www.bsee.gov/article",
                         "screening_status": "candidate", "pdf_url": "https://www.bsee.gov/509.pdf"})
    accessed = []
    def fake_fetch(session, url, timeout=25):
        accessed.append(url)
        return SimpleNamespace(url=url, content=pdfbytes)
    monkeypatch.setattr(collector, "fetch", fake_fetch)
    report = collector.collect(1, 1, tmp_path / "corpus.jsonl", tmp_path / "pdfs", 0, manifest=manifest)
    assert report["documents"] == 1
    assert accessed == ["https://www.bsee.gov/509.pdf"]
    assert read_corpus(tmp_path / "corpus.jsonl")[0]["pdf_url"].endswith("509.pdf")


def test_offline_import_accepts_matching_locally_saved_pdf(tmp_path):
    import csv

    from incident_retrieval.ingest_local import ingest_local
    from incident_retrieval.retrieval import read_corpus
    pdf = fitz.open()
    page = pdf.new_page()
    page.insert_text((72, 80), "Safety Alert No. 509")
    for idx in range(8):
        page.insert_text((72, 105 + idx * 16),
                         "During valve maintenance a worker was injured after trapped pressure escaped.")
    pdf_dir = tmp_path / "pdfs"
    pdf_dir.mkdir()
    (pdf_dir / "bsee-509.pdf").write_bytes(pdf.tobytes())
    pdf.close()
    manifest = tmp_path / "sources.csv"
    with manifest.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["number", "title", "source_url", "screening_status", "pdf_url"])
        writer.writeheader()
        writer.writerow({"number": 509, "title": "Pressure", "source_url": "https://www.bsee.gov/article",
                         "screening_status": "candidate", "pdf_url": "https://www.bsee.gov/509.pdf"})
    out = tmp_path / "imported.jsonl"
    report = ingest_local(manifest, pdf_dir, out)
    assert report["documents"] == 1
    result = read_corpus(out)[0]
    assert result["sha256"]
    assert result["collection_method"].startswith("local_pdf_import")
    assert result["alert_number_pdf_check"] == "matched"


def test_manifest_pins_at_least_sixteen_correct_numbered_official_pdfs():
    from incident_retrieval.collect import read_source_manifest
    entries = read_source_manifest(PROJECT_ROOT / 'data/bsee_source_manifest_2026-11-22.csv')
    direct = {entry['number']: entry['pdf_url'] for entry in entries if entry['pdf_url']}
    assert len(direct) >= 16
    assert all('/sites/bsee.gov/files/' in link for link in direct.values())
    assert '507' in direct[507] and '506' in direct[506]
    assert direct[507] != direct[506]


def test_title_only_query_audit_does_not_create_judgments():
    from incident_retrieval.collect import read_source_manifest
    from incident_retrieval.query_audit import audit_queries
    sources = read_source_manifest(PROJECT_ROOT / 'data/bsee_source_manifest_2026-11-22.csv')
    queries = read_queries(PROJECT_ROOT / 'data/evaluation_queries.csv')
    rows = audit_queries(queries, sources)
    assert len(rows) == len(queries) == 20
    assert all(row['relevance_judgments'] == 'NOT MADE' for row in rows)
    assert any('tools' in row['specific_query_terms'] for row in rows if row['query_id'] == 'q18')
    assert not any('confined space' in row['query'].lower() for row in rows)


def test_offline_import_does_not_overwrite_on_repeated_runs(tmp_path):
    import csv

    from incident_retrieval.ingest_local import ingest_local
    pdf_dir = tmp_path / 'pdfs'
    pdf_dir.mkdir()
    pdf = fitz.open()
    page = pdf.new_page()
    page.insert_text((72, 80), 'Safety Alert No. 509')
    for i in range(8):
        page.insert_text((72, 105+i*14),
                         'Background: A complete sample sentence for local import verification.')
    (pdf_dir / 'bsee-509.pdf').write_bytes(pdf.tobytes())
    pdf.close()
    manifest = tmp_path / 'm.csv'
    with manifest.open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=['number','title','source_url','screening_status','pdf_url'])
        writer.writeheader()
        writer.writerow({'number':509,'title':'Sample', 'source_url':'https://www.bsee.gov/509',
                         'screening_status':'candidate', 'pdf_url':'https://www.bsee.gov/509.pdf'})
    out = tmp_path / 'corpus.jsonl'
    first = ingest_local(manifest, pdf_dir, out)
    second = ingest_local(manifest, pdf_dir, out)
    assert first['newly_imported'] == 1
    assert second['newly_imported'] == 0
    assert second['corpus_total_after_merge'] == 1
