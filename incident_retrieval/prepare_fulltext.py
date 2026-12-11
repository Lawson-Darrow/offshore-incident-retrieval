"""Verify the 16 full reports, rebuild the search corpus and prepare blind relevance review."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
import re
import unicodedata
from pathlib import Path

from pypdf import PdfReader

from .fields import enrich_fields


def normalize_title(text: str) -> str:
    return " ".join(unicodedata.normalize("NFKC", text).split())


def prepare(root: Path):
    sources = root / "fulltext"
    with (sources / "manifest.csv").open(encoding="utf-8", newline="") as handle:
        manifest = list(csv.DictReader(handle))
    raw_records = [
        json.loads(line)
        for line in (sources / "reports.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    records = {item["doc_id"]: item for item in raw_records}
    with (root / "data/bsee_source_manifest_2026-11-22.csv").open(
        encoding="utf-8", newline=""
    ) as handle:
        metadata = {item["id"]: item for item in csv.DictReader(handle)}
    ids = {row["doc_id"] for row in manifest}
    if len(manifest) != 16 or len(raw_records) != 16 or len(ids) != 16 or ids != records.keys():
        raise ValueError("The source manifest and page index must contain the same 16 distinct IDs")
    docs = []
    for row in manifest:
        doc_id = row["doc_id"]
        meta = metadata[doc_id]
        path = sources / row["pdf"]
        binary = path.read_bytes()
        digest = hashlib.sha256(binary).hexdigest()
        pages = [
            unicodedata.normalize("NFKC", p.extract_text() or "") for p in PdfReader(path).pages
        ]
        num = int(meta["number"])
        record = records[doc_id]
        if (
            digest != row["sha256"]
            or len(binary) != int(row["bytes"])
            or len(pages) != int(row["pages"])
            or any(not p.strip() for p in pages)
            or pages != record["pages"]
            or row["source_url"] != meta["pdf_url"]
            or record["source_url"] != row["source_url"]
            or row["title"] != record["title"]
            or normalize_title(row["title"]) not in normalize_title(pages[0])
            or not re.search(rf"Safety\s+Alert\s+No\.?\s*{num}\b", pages[0], re.I)
        ):
            raise ValueError(f"Source, page text or metadata mismatch for {doc_id}")
        docs.append(
            enrich_fields(
                {
                    "id": doc_id,
                    "number": num,
                    "title": row["title"],
                    "source_url": meta["source_url"],
                    "pdf_url": row["source_url"],
                    "issued_date": meta["issued_date"],
                    "sha256": digest,
                    "pdf_path": f"fulltext/{row['pdf']}",
                    "pages": len(pages),
                    "text": "\n\f\n".join(pages),
                    "sample_only": False,
                    "collection_method": "official_pdf_verified_against_page_index",
                    "alert_number_pdf_check": "matched",
                }
            )
        )
    if len({d["sha256"] for d in docs}) != len(docs):
        raise ValueError("PDF content is duplicated across alert numbers")
    out = root / "data/alerts.jsonl"
    out.write_text(
        "".join(json.dumps(d, ensure_ascii=False) + "\n" for d in docs), encoding="utf-8"
    )
    return docs


def create_review(root, docs, destination):
    if destination.exists():
        raise FileExistsError(
            f"Review worksheet already exists: {destination}. Choose a new name to protect any entered grades."
        )
    with (root / "data/evaluation_queries.csv").open(encoding="utf-8", newline="") as handle:
        queries = list(csv.DictReader(handle))
    rng = random.Random(410)
    with destination.open("x", encoding="utf-8-sig", newline="") as handle:
        cols = [
            "query_id",
            "doc_id",
            "relevance",
            "query",
            "title",
            "source_pdf",
            "evidence_page",
            "reviewer_notes",
        ]
        writer = csv.DictWriter(handle, fieldnames=cols)
        writer.writeheader()
        for q in queries:
            order = list(docs)
            rng.shuffle(order)
            for d in order:
                writer.writerow(
                    {**q, "doc_id": d["id"], "title": d["title"], "source_pdf": d["pdf_url"]}
                )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--review", type=Path, help="Also write a NEW blank review worksheet to this path"
    )
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    docs = prepare(root)
    if args.review:
        create_review(root, docs, args.review)
    print(
        f"Verified {len(docs)} PDFs, {sum(d['pages'] for d in docs)} pages. Built data/alerts.jsonl."
    )
