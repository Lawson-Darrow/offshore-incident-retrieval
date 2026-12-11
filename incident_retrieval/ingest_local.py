"""Import BSEE PDFs saved by the researcher when automated downloading is blocked.

Expected file names: data/pdfs/bsee-509.pdf, data/pdfs/bsee-522.pdf, ...

The official source manifest must provide a verified direct PDF URL for each
imported file. A matching number in PDF text is checked when present. This
cannot prove where a user-supplied file originated; check original sources.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from .collect import detected_alert_number, read_source_manifest, text_from_pdf
from .fields import enrich_fields


def ingest_local(manifest: Path, pdf_dir: Path, out: Path,
                 include_advisories: bool = False) -> dict:
    entries = read_source_manifest(manifest, include_advisories=include_advisories)
    docs = []
    missing, skipped = [], []
    hashes = set()
    for entry in entries:
        path = pdf_dir / f"{entry['id']}.pdf"
        if not path.is_file():
            missing.append(entry["id"])
            continue
        if not entry.get("pdf_url"):
            skipped.append({"id": entry["id"], "reason": "No official direct PDF URL in manifest"})
            continue
        try:
            binary = path.read_bytes()
            if not binary.startswith(b"%PDF"):
                raise ValueError("Not a PDF file")
            text, pages = text_from_pdf(binary)
            detected = detected_alert_number(text)
            if detected is not None and detected != entry["number"]:
                raise ValueError(f"PDF says Alert {detected}, expected {entry['number']}")
            if len(text.split()) < 60:
                raise ValueError("Less than 60 extractable words; review scan")
            digest = hashlib.sha256(binary).hexdigest()
            if digest in hashes:
                raise ValueError("Duplicate PDF bytes under different alert number")
            hashes.add(digest)
            doc = dict(entry)
            doc.update({
                "pages": pages, "text": text, "sha256": digest,
                "sample_only": False,
                "collection_method": "local_pdf_import_requires_source_confirmation",
                "alert_number_pdf_check": ("matched" if detected == entry["number"]
                                           else "unverified_no_number_detected"),
            })
            docs.append(enrich_fields(doc))
        except (ValueError, RuntimeError, OSError) as exc:
            skipped.append({"id": entry["id"], "reason": str(exc)})
    report = {"documents": len(docs), "present_but_skipped": skipped,
              "missing_filenames": missing, "out": str(out),
              "warning": ("Manual imports require source confirmation against the official "
                          "PDF URL before inclusion in the final screened corpus")}
    if not docs:
        raise ValueError("No usable PDFs found. Save BSEE reports as bsee-NNN.pdf "
                         "and add their verified direct pdf_url to the manifest.")
    previous: dict[str, dict] = {}
    if out.exists():
        from .retrieval import read_corpus
        for item in read_corpus(out):
            if item.get("sample_only"):
                raise ValueError("Cannot merge imported full PDFs with an excerpt-only corpus")
            previous[item["id"]] = item
    newly_added = 0
    for item in docs:
        if item["id"] not in previous:
            previous[item["id"]] = item
            newly_added += 1
    report["newly_imported"] = newly_added
    report["corpus_total_after_merge"] = len(previous)
    out.parent.mkdir(parents=True, exist_ok=True)
    # Atomic replacement avoids corrupting a previous corpus on interruption.
    tmp = out.with_suffix(out.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as handle:
        for item in previous.values():
            handle.write(json.dumps(item, ensure_ascii=False) + "\n")
    tmp.replace(out)
    return report


def main() -> None:
    p = argparse.ArgumentParser(description="Import locally saved official safety alert PDFs")
    p.add_argument("--manifest", type=Path, default=Path("data/bsee_source_manifest_2026-11-22.csv"))
    p.add_argument("--pdf-dir", type=Path, default=Path("data/pdfs"))
    p.add_argument("--out", type=Path, default=Path("data/alerts.jsonl"))
    p.add_argument("--include-advisories", action="store_true")
    p.add_argument("--report", type=Path, default=Path("results/local_ingest_report.json"))
    a = p.parse_args()
    report = ingest_local(a.manifest, a.pdf_dir, a.out, a.include_advisories)
    a.report.parent.mkdir(parents=True, exist_ok=True)
    a.report.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
