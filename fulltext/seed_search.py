"""Search the 16 complete report texts and display the best matching source page."""
import argparse
import json
import re
import sqlite3
from pathlib import Path


def search(folder, query, limit=5):
    terms = list(dict.fromkeys(re.findall(r"[^\W_]+", query.casefold())))
    if not terms:
        return []
    expression = " OR ".join(f'"{term}"' for term in terms)
    with sqlite3.connect(":memory:") as db:
        db.execute("CREATE VIRTUAL TABLE reports USING fts5(doc_id UNINDEXED, body)")
        db.execute("CREATE VIRTUAL TABLE pages USING fts5(doc_id UNINDEXED, page UNINDEXED, body)")
        for line in (folder / "reports.jsonl").read_text(encoding="utf-8").splitlines():
            report = json.loads(line)
            doc_id = report["doc_id"]
            pages = report["pages"]
            db.execute("INSERT INTO reports VALUES (?, ?)", (doc_id, " ".join(pages)))
            db.executemany("INSERT INTO pages VALUES (?, ?, ?)",
                           [(doc_id, i, body) for i, body in enumerate(pages, start=1)])
        ranked = db.execute(
            "SELECT doc_id FROM reports WHERE reports MATCH ? ORDER BY bm25(reports), doc_id LIMIT ?",
            (expression, limit),
        ).fetchall()
        hits = []
        for (doc_id,) in ranked:
            page_number, snippet = db.execute(
                "SELECT page, snippet(pages, 2, '[', ']', ' ... ', 20) FROM pages "
                "WHERE pages MATCH ? AND doc_id = ? ORDER BY bm25(pages), page LIMIT 1",
                (expression, doc_id),
            ).fetchone()
            hits.append((doc_id, page_number, " ".join(snippet.split())))
        return hits

if __name__ == "__main__":
    import sys
    sys.stdout.reconfigure(encoding="utf-8", errors="backslashreplace")
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("query")
    args = cli.parse_args()
    for rank, (doc_id, page, snippet) in enumerate(search(Path(__file__).resolve().parent, args.query), 1):
        print(f"{rank}. {doc_id}, page {page}: {snippet}")
