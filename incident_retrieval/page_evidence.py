"""Find a lexical supporting excerpt within one full-text search result."""
import re
import sqlite3


def best_page(pages: list[str], query: str):
    terms = list(dict.fromkeys(re.findall(r"[^\W_]+", query.casefold())))
    if not terms:
        return None
    expression = " OR ".join(f'"{word}"' for word in terms)
    with sqlite3.connect(":memory:") as db:
        db.execute("CREATE VIRTUAL TABLE pages USING fts5(body)")
        db.executemany("INSERT INTO pages(rowid, body) VALUES (?, ?)", enumerate(pages, 1))
        row = db.execute(
            "SELECT rowid, snippet(pages, 0, '[', ']', ' ... ', 24) FROM pages "
            "WHERE pages MATCH ? ORDER BY bm25(pages), rowid LIMIT 1", (expression,)
        ).fetchone()
    if row:
        return row[0], " ".join(row[1].split())
    return None

