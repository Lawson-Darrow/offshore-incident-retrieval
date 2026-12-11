"""Corpus integrity, extraction-coverage and source-link checks (offline)."""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from urllib.parse import urlparse

from .fields import audit, enrich_fields
from .retrieval import read_corpus


def inspect(docs: list[dict]) -> dict:
    numbers = Counter(d.get("number") for d in docs)
    duplicates = sorted(str(n) for n, count in numbers.items() if n is not None and count > 1)
    by_digest = Counter(d.get("sha256") for d in docs if d.get("sha256"))
    word_counts = [len(d["text"].split()) for d in docs]
    issues = []
    for d in docs:
        flags = []
        if not d.get("source_url") or urlparse(d["source_url"]).hostname not in {"www.bsee.gov", "bsee.gov"}:
            flags.append("missing_or_nonofficial_source")
        if len(d["text"].split()) < 80:
            flags.append("short_extracted_text")
        if d.get("sample_only"):
            flags.append("excerpt_only_not_full_pdf")
        elif d.get("collection_method", "").startswith("local_pdf_import"):
            flags.append("manually_imported_pdf_source_needs_confirmation")
        fields = d.get("fields") or enrich_fields(d)["fields"]
        origins = d.get("field_provenance", {})
        if not fields.get("causes"):
            flags.append("no_extracted_causal_field_review_pdf")
        elif origins.get("causes") == "heuristic_cue_sentences":
            flags.append("causal_field_heuristic_review_pdf")
        if not fields.get("corrective_actions"):
            flags.append("no_extracted_corrective_actions_review_pdf")
        if len(fields.get("description", "").split()) < 20:
            flags.append("short_incident_description_review_pdf")
        if not d.get("sample_only"):
            if not d.get("sha256") or not d.get("pdf_url"):
                flags.append("missing_pdf_provenance")
            if d.get("alert_number_pdf_check") != "matched":
                flags.append("pdf_alert_number_needs_manual_verification")
        if flags:
            issues.append({"id": d["id"], "flags": flags})
    return {
        "document_count": len(docs),
        "full_pdf_documents": sum(bool(d.get("pdf_url") and d.get("sha256"))
                                  and not d.get("sample_only") for d in docs),
        "pdf_number_matched": sum(d.get("alert_number_pdf_check") == "matched" for d in docs),
        "sample_only_documents": sum(bool(d.get("sample_only")) for d in docs),
        "word_count": {"min": min(word_counts), "median": sorted(word_counts)[len(docs) // 2], "max": max(word_counts)},
        "duplicate_numbers": duplicates,
        "duplicate_pdf_hashes": sorted(k for k, v in by_digest.items() if v > 1),
        "field_audit": audit([d if d.get("fields") else enrich_fields(d) for d in docs]),
        "review_flags": issues,
    }


def main() -> None:
    p = argparse.ArgumentParser(description="Audit source provenance and field-extraction coverage")
    p.add_argument("--corpus", type=Path, default=Path("data/alerts.jsonl"))
    p.add_argument("--out", type=Path)
    args = p.parse_args()
    report = inspect(read_corpus(args.corpus))
    payload = json.dumps(report, ensure_ascii=False, indent=2)
    print(payload)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(payload + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
