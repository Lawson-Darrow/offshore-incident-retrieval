"""Collect public BSEE Safety Alert PDFs and turn them into a JSONL corpus.

Run locally with an internet connection:
    python -m incident_retrieval.collect --limit 45 --pages 4

Source: https://www.bsee.gov/guidance-and-regulations/guidance/safety-alerts-program
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import sys
import time
from pathlib import Path
from urllib.parse import unquote, urljoin, urlparse

import fitz
import requests
from bs4 import BeautifulSoup

from .fields import enrich_fields

BASE = "https://www.bsee.gov"
LISTING = BASE + "/guidance-and-regulations/guidance/safety-alerts-program"
DATE_RE = re.compile(r"\b\d{1,2}/\d{1,2}/\d{4}\b")
USER_AGENT = "CS410-offshore-safety-research/1.0 (educational, low-rate; publicly available documents)"


def is_bsee_url(url: str) -> bool:
    parsed = urlparse(url)
    return parsed.scheme == "https" and parsed.hostname in {"bsee.gov", "www.bsee.gov"}


def extract_listing_entries(html: str, listing_url: str = LISTING) -> list[dict]:
    """Parse list-table rows; does not assume all alert URLs share one URL path."""
    soup = BeautifulSoup(html, "html.parser")
    result: list[dict] = []
    seen: set[str] = set()
    for tr in soup.find_all("tr"):
        cells = tr.find_all("td", recursive=False)
        if len(cells) < 3:
            continue
        number_text = cells[0].get_text(" ", strip=True)
        match = re.fullmatch(r"\s*(\d{2,4})\s*", number_text)
        if not match:
            continue
        anchor = cells[1].find("a", href=True)
        if not anchor:
            continue
        link = urljoin(listing_url, anchor["href"])
        if not is_bsee_url(link) or link in seen:
            continue
        date = next((DATE_RE.search(c.get_text(" ", strip=True)).group(0)
                     for c in cells[2:] if DATE_RE.search(c.get_text(" ", strip=True))), "")
        categories = cells[-1].get_text(" ", strip=True) if len(cells) >= 4 else ""
        result.append({
            "id": f"bsee-{match.group(1)}",
            "number": int(match.group(1)),
            "title": anchor.get_text(" ", strip=True),
            "issued_date": date,
            "categories": [c.strip() for c in categories.split(",") if c.strip()],
            "source_url": link,
        })
        seen.add(link)
    return result


def extract_pdf_url(html: str, article_url: str, alert_number: int | None = None) -> str | None:
    """Find the most likely official attachment, matching alert number when possible.

    Some BSEE detail pages link multiple PDFs and attachments have inconsistent
    filenames. Never synthesize a PDF URL from the alert title.
    """
    soup = BeautifulSoup(html, "html.parser")
    links = []
    for a in soup.find_all("a", href=True):
        url = urljoin(article_url, a["href"])
        if is_bsee_url(url) and urlparse(url).path.lower().endswith(".pdf"):
            if url not in links:
                links.append(url)
    if not links:
        return None
    if alert_number is not None:
        number_pattern = re.compile(rf"(?<!\d)0*{alert_number}(?!\d)")
        matching = [url for url in links if number_pattern.search(unquote(urlparse(url).path))]
        if matching:
            return matching[0]
    return links[0]


def read_source_manifest(path: Path, include_advisories: bool = False) -> list[dict]:
    """Read a manually verified URL manifest; candidates still require PDF review."""
    entries = []
    seen = set()
    with path.open(encoding="utf-8-sig", newline="") as handle:
        for row in csv.DictReader(handle):
            status = row.get("screening_status", "").strip()
            if status not in {"candidate", "advisory_review"}:
                continue
            if status == "advisory_review" and not include_advisories:
                continue
            try:
                num = int(row["number"])
                url = row["source_url"].strip()
                if not is_bsee_url(url):
                    raise ValueError("Source URL must point to official BSEE site")
                if num in seen:
                    raise ValueError(f"Duplicate alert number: {num}")
                if not row.get("title", "").strip():
                    raise ValueError(f"Missing title for {num}")
                direct_pdf = row.get("pdf_url", "").strip()
                if direct_pdf and (not is_bsee_url(direct_pdf)
                                   or not urlparse(direct_pdf).path.lower().endswith(".pdf")):
                    raise ValueError(f"Untrusted or invalid direct PDF URL for {num}")
            except (KeyError, TypeError) as exc:
                raise ValueError(f"Invalid manifest row: {row}") from exc
            seen.add(num)
            entries.append({
                "id": f"bsee-{num}", "number": num,
                "title": row["title"].strip(),
                "issued_date": row.get("issued_date", "").strip(),
                "categories": [],
                "source_url": url,
                "pdf_url": direct_pdf,
                "screening_status": status,
                "metadata_source": str(path),
            })
    if not entries:
        raise ValueError("No eligible records in source manifest")
    return entries


def detected_alert_number(text: str) -> int | None:
    """Look for a clearly identified BSEE alert number near the front of a PDF."""
    match = re.search(r"(?:BSEE\s+)?Safety Alert\s*(?:No\.?\s*)?[-:#\s]+(\d{2,4})(?!\d)",
                      text[:4000], re.IGNORECASE)
    return int(match.group(1)) if match else None


def text_from_pdf(content: bytes) -> tuple[str, int]:
    with fitz.open(stream=content, filetype="pdf") as pdf:
        pages = [page.get_text(sort=True) for page in pdf]
    text = "\n\n".join(pages).replace("\u00ad", "")
    text = re.sub(r"(?<=\w)-\n(?=\w)", "", text)
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text).strip()
    return text, len(pages)


def fetch(session: requests.Session, url: str, timeout: float = 25) -> requests.Response:
    if not is_bsee_url(url):
        raise ValueError(f"Refusing non-BSEE URL: {url}")
    for attempt in range(3):
        try:
            res = session.get(url, timeout=timeout, allow_redirects=True)
            res.raise_for_status()
            if not is_bsee_url(res.url):
                raise ValueError(f"Unexpected redirect outside BSEE: {res.url}")
            return res
        except (requests.RequestException, ValueError):
            if attempt == 2:
                raise
            time.sleep(1.5 * (attempt + 1))
    raise RuntimeError("unreachable")


def collect(limit: int, pages: int, out: Path, pdf_dir: Path, delay: float,
            manifest: Path | None = None, include_advisories: bool = False) -> dict:
    if limit < 1 or pages < 1:
        raise ValueError("limit and pages must be positive")
    session = requests.Session()
    session.headers.update({"User-Agent": USER_AGENT})
    out.parent.mkdir(parents=True, exist_ok=True)
    pdf_dir.mkdir(parents=True, exist_ok=True)
    existing: dict[str, dict] = {}
    if out.exists():
        for line in out.read_text(encoding="utf-8").splitlines():
            if line.strip():
                item = json.loads(line)
                existing[item["id"]] = item
    entries: dict[str, dict] = {}
    if manifest is not None:
        for item in read_source_manifest(manifest, include_advisories=include_advisories):
            entries.setdefault(item["id"], item)
        print(f"Source manifest: {len(entries)} eligible official BSEE links")
    else:
        for page in range(pages):
            url = f"{LISTING}?page={page}"
            html = fetch(session, url).text
            page_entries = extract_listing_entries(html, url)
            print(f"Listing page {page + 1}: {len(page_entries)} alerts discovered")
            for item in page_entries:
                entries.setdefault(item["id"], item)
            time.sleep(delay)
            if len(entries) >= limit + 25:
                break
    success, failures = 0, []
    for item in list(entries.values()):
        if len(existing) >= limit:
            break
        if item["id"] in existing:
            continue
        try:
            pdf_url = item.get("pdf_url")
            if not pdf_url:
                detail = fetch(session, item["source_url"])
                pdf_url = (detail.url if urlparse(detail.url).path.lower().endswith(".pdf")
                           else extract_pdf_url(detail.text, item["source_url"], item["number"]))
            if not pdf_url:
                raise ValueError("No PDF attachment found")
            binary = fetch(session, pdf_url).content
            if not binary.startswith(b"%PDF"):
                raise ValueError("PDF attachment response was not a PDF")
            text, page_count = text_from_pdf(binary)
            pdf_alert_number = detected_alert_number(text)
            if pdf_alert_number is not None and pdf_alert_number != item["number"]:
                raise ValueError(f"PDF identifies Safety Alert {pdf_alert_number}, expected {item['number']}")
            if len(text.split()) < 60:
                raise ValueError("PDF has insufficient extractable text (possible image-only scan)")
            doc = dict(item)
            doc.update({
                "pdf_url": pdf_url,
                "pages": page_count,
                "text": text,
                "sha256": hashlib.sha256(binary).hexdigest(),
                "sample_only": False,
                "collection_method": "official_pdf_download",
                "alert_number_pdf_check": ("matched" if pdf_alert_number == item["number"]
                                           else "unverified_no_number_detected"),
            })
            doc = enrich_fields(doc)
            existing[item["id"]] = doc
            (pdf_dir / (item["id"] + ".pdf")).write_bytes(binary)
            # Incrementally persist, so an interrupted run can resume.
            out.write_text("".join(json.dumps(d, ensure_ascii=False) + "\n"
                                   for d in existing.values()), encoding="utf-8")
            success += 1
            print(f"Downloaded {item['id']} | {len(text.split())} words | {item['title'][:65]}")
        except (requests.RequestException, ValueError, RuntimeError, fitz.FileDataError) as exc:
            failures.append((item["id"], str(exc)))
            print(f"SKIPPED {item['id']}: {exc}", file=sys.stderr)
        time.sleep(delay)
    return {"documents": len(existing), "new_downloads": success,
            "failures": failures, "corpus": str(out)}


def main() -> None:
    parser = argparse.ArgumentParser(description="Build an official BSEE Safety Alert corpus")
    parser.add_argument("--limit", type=int, default=45, help="Target number of documents")
    parser.add_argument("--pages", type=int, default=4, help="Number of listing pages to scan")
    parser.add_argument("--out", type=Path, default=Path("data/alerts.jsonl"))
    parser.add_argument("--pdf-dir", type=Path, default=Path("data/pdfs"))
    parser.add_argument("--delay", type=float, default=0.5, help="Polite pause between requests")
    parser.add_argument("--manifest", type=Path, help="Use verified BSEE URL manifest instead of listing pages")
    parser.add_argument("--report", type=Path, default=Path("results/collection_report.json"),
                        help="Save success and failure summary for troubleshooting")
    parser.add_argument("--include-advisories", action="store_true",
                        help="Also collect advisory_review rows from manifest for manual classification")
    args = parser.parse_args()
    summary = collect(args.limit, args.pages, args.out, args.pdf_dir, args.delay,
                      manifest=args.manifest, include_advisories=args.include_advisories)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))
    print(f"Saved collection report: {args.report}")
    if summary["documents"] < args.limit:
        print("Fewer documents than requested; increase --pages or inspect skipped alerts.")


if __name__ == "__main__":
    main()
