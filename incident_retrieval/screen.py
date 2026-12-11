"""Build an auditable inclusion/exclusion decision sheet for downloaded reports.

Titles alone cannot establish whether an alert describes a real incident or near miss.
The reviewer must consult the original PDF for each decision.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

from .retrieval import read_corpus

COLUMNS = ["doc_id", "title", "date", "word_count", "pdf_url", "source_url",
           "description_provenance", "causes_provenance", "actions_provenance",
           "decision", "reason", "reviewer_notes"]


def review_rows(docs: list[dict]) -> list[dict]:
    if not docs or any(d.get("sample_only", False) for d in docs):
        raise ValueError("Screening requires actual extracted PDF documents, not sample excerpts")
    rows = []
    for d in docs:
        p = d.get("field_provenance", {})
        if not d.get("pdf_url") or not d.get("sha256"):
            raise ValueError(f"Missing full-PDF provenance for {d['id']}")
        rows.append({
            "doc_id": d["id"], "title": d.get("title", ""), "date": d.get("issued_date", ""),
            "word_count": len(d["text"].split()),
            "pdf_url": d.get("pdf_url", ""), "source_url": d.get("source_url", ""),
            "description_provenance": p.get("description", "missing"),
            "causes_provenance": p.get("causes", "missing"),
            "actions_provenance": p.get("corrective_actions", "missing"),
            "decision": "", "reason": "", "reviewer_notes": "",
        })
    return rows


def write_review_sheet(docs: list[dict], destination: Path) -> int:
    rows = review_rows(docs)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
    return len(rows)


def apply_decisions(docs: list[dict], sheet: Path) -> tuple[list[dict], dict]:
    doc_map = {d["id"]: d for d in docs}
    if len(doc_map) != len(docs):
        raise ValueError("Duplicate document IDs in corpus")
    decisions = {}
    with sheet.open(newline="", encoding="utf-8-sig") as handle:
        for row in csv.DictReader(handle):
            doc_id = row["doc_id"].strip()
            decision = row["decision"].strip().lower()
            if doc_id not in doc_map or doc_id in decisions:
                raise ValueError(f"Unknown or duplicate document in screening: {doc_id}")
            if decision not in {"include", "exclude"}:
                raise ValueError(f"Review {doc_id}: decision must be 'include' or 'exclude'")
            if decision == "exclude" and not row.get("reason", "").strip():
                raise ValueError(f"Review {doc_id}: excluded reports require a reason")
            decisions[doc_id] = (decision, row.get("reason", "").strip(),
                                 row.get("reviewer_notes", "").strip())
    if set(doc_map) != set(decisions):
        raise ValueError(f"Incomplete screening: reviewed {len(decisions)} of {len(doc_map)} PDFs")
    included = []
    excluded = []
    for d in docs:
        decision, reason, notes = decisions[d["id"]]
        if decision == "include":
            item = dict(d)
            item["manual_screening"] = {"decision": decision, "reviewer_notes": notes}
            included.append(item)
        else:
            excluded.append({"id": d["id"], "reason": reason})
    if not included:
        raise ValueError("No documents passed screening")
    return included, {"reviewed": len(docs), "included": len(included),
                      "excluded": len(excluded), "excluded_records": excluded,
                      "inclusion_rule": ("Describes an actual offshore incident or near miss with "
                                         "causal findings and/or transferable preventive actions")}


def main() -> None:
    p = argparse.ArgumentParser(description="Manually screen collected BSEE reports")
    p.add_argument("--corpus", type=Path, default=Path("data/alerts.jsonl"))
    p.add_argument("--sheet", type=Path, default=Path("data/corpus_screening.csv"))
    p.add_argument("--apply", action="store_true", help="Apply completed decisions")
    p.add_argument("--out", type=Path, default=Path("data/incident_corpus.jsonl"))
    a = p.parse_args()
    docs = read_corpus(a.corpus)
    if not a.apply:
        count = write_review_sheet(docs, a.sheet)
        print(f"Wrote {count} blank review decisions to {a.sheet}")
        print("Open every original PDF; enter decision include/exclude. Exclusions require a reason.")
    else:
        chosen, summary = apply_decisions(docs, a.sheet)
        a.out.parent.mkdir(parents=True, exist_ok=True)
        with a.out.open("w", encoding="utf-8") as f:
            for d in chosen:
                f.write(json.dumps(d, ensure_ascii=False) + "\n")
        report = a.out.with_name(a.out.stem + "_screening.json")
        report.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(summary, ensure_ascii=False, indent=2))
        print(f"Saved {len(chosen)} screened documents to {a.out}")


if __name__ == "__main__":
    main()
