"""BM25, dense sentence embeddings, and reciprocal-rank fusion (RRF)."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
from collections import Counter
from pathlib import Path

import numpy as np

from .fields import enrich_fields

TOKEN_PATTERN = re.compile(r"[a-z0-9]+")
METHODS = ("bm25", "dense", "hybrid", "field_bm25", "field_hybrid", "lsa", "lsa_hybrid")


def tokenize(text: str) -> list[str]:
    return TOKEN_PATTERN.findall(text.lower())


def read_corpus(path: str | Path) -> list[dict]:
    docs = []
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                item = json.loads(line)
                if not item.get("text"):
                    raise ValueError(f"Empty document: {item.get('id')}")
                docs.append(item)
    if not docs:
        raise ValueError(f"No documents found in {path}")
    if len({d["id"] for d in docs}) != len(docs):
        raise ValueError("Duplicate document IDs")
    return docs


class BM25:
    """Robertson-style BM25; standard positive IDF (k1=1.5, b=0.75)."""

    def __init__(self, docs: list[dict], k1: float = 1.5, b: float = 0.75):
        self.docs = docs
        self.k1 = k1
        self.b = b
        self.counts = [Counter(tokenize(d["title"] + " " + d["text"])) for d in docs]
        self.lengths = [sum(c.values()) for c in self.counts]
        self.avgdl = sum(self.lengths) / len(self.lengths)
        document_freq = Counter()
        for count in self.counts:
            document_freq.update(count.keys())
        n = len(self.counts)
        self.idf = {
            term: math.log(1 + (n - df + 0.5) / (df + 0.5)) for term, df in document_freq.items()
        }

    def scores(self, query: str) -> np.ndarray:
        qterms = set(tokenize(query))
        scores = np.zeros(len(self.docs), dtype=float)
        for i, counts in enumerate(self.counts):
            normalizer = self.k1 * (1 - self.b + self.b * self.lengths[i] / self.avgdl)
            for term in qterms:
                freq = counts.get(term, 0)
                if freq:
                    scores[i] += self.idf.get(term, 0) * freq * (self.k1 + 1) / (freq + normalizer)
        return scores


def chunk_text(text: str, window_words: int = 150, overlap_words: int = 30) -> list[str]:
    """Short chunks avoid encoder truncation on multi-page alerts."""
    if not 0 <= overlap_words < window_words:
        raise ValueError("overlap must be less than the chunk window")
    words = text.split()
    if not words:
        return []
    stride = window_words - overlap_words
    return [" ".join(words[start : start + window_words]) for start in range(0, len(words), stride)]


class FieldBM25:
    """Weight term frequencies by field and normalize for field length."""

    WEIGHTS = {"title": 0.5, "description": 1.0, "causes": 1.5, "corrective_actions": 1.5}
    B = {"title": 0.2, "description": 0.75, "causes": 0.75, "corrective_actions": 0.75}

    def __init__(self, docs: list[dict], k1: float = 1.5):
        self.docs = [d if d.get("fields") else enrich_fields(d) for d in docs]
        self.k1 = k1
        self.counters = {}
        self.lengths = {}
        self.avg_lengths = {}
        frequencies: Counter = Counter()
        for field in self.WEIGHTS:
            texts = [
                d.get("title", "") if field == "title" else d["fields"].get(field, "")
                for d in self.docs
            ]
            self.counters[field] = [Counter(tokenize(s)) for s in texts]
            self.lengths[field] = [sum(c.values()) for c in self.counters[field]]
            self.avg_lengths[field] = max(sum(self.lengths[field]) / len(self.docs), 1.0)
        for i in range(len(self.docs)):
            union = set().union(*(self.counters[f][i].keys() for f in self.WEIGHTS))
            frequencies.update(union)
        n = len(self.docs)
        self.idf = {
            term: math.log(1 + (n - df + 0.5) / (df + 0.5)) for term, df in frequencies.items()
        }

    def scores(self, query: str) -> np.ndarray:
        out = np.zeros(len(self.docs), dtype=float)
        for term in set(tokenize(query)):
            idf = self.idf.get(term, 0.0)
            if not idf:
                continue
            for i in range(len(self.docs)):
                tf = 0.0
                for field, weight in self.WEIGHTS.items():
                    count = self.counters[field][i].get(term, 0)
                    if count:
                        b = self.B[field]
                        denom = 1.0 - b + b * self.lengths[field][i] / self.avg_lengths[field]
                        tf += weight * count / denom
                if tf:
                    out[i] += idf * tf * (self.k1 + 1) / (tf + self.k1)
        return out


class LSAIndex:
    """Fit TF-IDF and truncated SVD on the unlabeled corpus."""

    def __init__(self, docs: list[dict], max_components: int = 8):
        try:
            from sklearn.decomposition import TruncatedSVD
            from sklearn.feature_extraction.text import TfidfVectorizer
            from sklearn.preprocessing import normalize
        except ImportError as exc:
            raise RuntimeError(
                "Install optional offline baseline: pip install -r requirements-lsa.txt"
            ) from exc
        self.vectorizer = TfidfVectorizer(
            stop_words="english", ngram_range=(1, 2), sublinear_tf=True
        )
        texts = [d.get("title", "") + " " + d["text"] for d in docs]
        matrix = self.vectorizer.fit_transform(texts)
        # For very small corpora do not request more SVD dimensions than rank.
        dimensions = min(max_components, matrix.shape[0] - 1, matrix.shape[1] - 1)
        if dimensions < 1:
            raise ValueError("LSA requires at least two nonempty documents and text features")
        self.svd = TruncatedSVD(n_components=dimensions, random_state=410)
        self.embeddings = normalize(self.svd.fit_transform(matrix))
        self.components = dimensions

    def scores(self, query: str) -> np.ndarray:
        from sklearn.preprocessing import normalize

        encoded = self.vectorizer.transform([query])
        if encoded.nnz == 0:
            return np.zeros(self.embeddings.shape[0], dtype=float)
        v = normalize(self.svd.transform(encoded))[0]
        return np.asarray(self.embeddings @ v, dtype=float)


class DenseIndex:
    def __init__(
        self,
        docs: list[dict],
        model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
        cache_dir: Path | None = Path("data/cache"),
        onnx_model_dir: Path | None = None,
    ):
        if onnx_model_dir is not None:
            from .onnx_minilm import REVISION, MiniLMEncoder

            self.model = MiniLMEncoder(onnx_model_dir)
            model_name = f"{model_name}@{REVISION}:onnx-fp32"
        else:
            try:
                from sentence_transformers import SentenceTransformer
            except ImportError as exc:
                raise RuntimeError(
                    "Install requirements-dense.txt or supply --onnx-model-dir with requirements-onnx.txt"
                ) from exc
            self.model = SentenceTransformer(model_name)
        self.doc_chunk_ids = []
        texts = []
        for idx, doc in enumerate(docs):
            for chunk in chunk_text(doc["title"] + " " + doc["text"]):
                texts.append(chunk)
                self.doc_chunk_ids.append(idx)
        cache_path = None
        if cache_dir is not None:
            key = hashlib.sha256(
                json.dumps({"model": model_name, "texts": texts}, ensure_ascii=False).encode(
                    "utf-8"
                )
            ).hexdigest()[:20]
            cache_dir.mkdir(parents=True, exist_ok=True)
            cache_path = cache_dir / f"embeddings-{key}.npz"
        if cache_path is not None and cache_path.exists():
            with np.load(cache_path, allow_pickle=False) as stored:
                embeddings = stored["embeddings"]
            if embeddings.shape[0] != len(texts):
                raise ValueError("Embedding cache shape mismatch: delete the stale cache entry")
            self.embeddings = embeddings
        else:
            self.embeddings = np.asarray(
                self.model.encode(
                    texts, normalize_embeddings=True, convert_to_numpy=True, show_progress_bar=False
                ),
                dtype=np.float32,
            )
            if cache_path is not None:
                np.savez_compressed(cache_path, embeddings=self.embeddings)
        self.n_docs = len(docs)

    def scores(self, query: str) -> np.ndarray:
        encoded_query = self.model.encode(
            [query], normalize_embeddings=True, convert_to_numpy=True
        )[0]
        chunk_scores = self.embeddings @ encoded_query
        per_doc = np.full(self.n_docs, -1.0)
        for doc_idx, chunk_score in zip(self.doc_chunk_ids, chunk_scores):
            per_doc[doc_idx] = max(per_doc[doc_idx], float(chunk_score))
        return per_doc


def reciprocal_rank_fusion(
    *rankings: list[int], k: int = 60, n_docs: int | None = None
) -> np.ndarray:
    if not rankings:
        raise ValueError("Supply at least one ranking")
    if n_docs is None:
        n_docs = len(rankings[0])
    scores = np.zeros(n_docs, dtype=float)
    for ranking in rankings:
        for rank, doc_idx in enumerate(ranking, start=1):
            scores[doc_idx] += 1.0 / (k + rank)
    return scores


class Retriever:
    def __init__(
        self,
        docs: list[dict],
        use_dense: bool = False,
        use_lsa: bool = False,
        onnx_model_dir: Path | None = None,
    ):
        self.docs = docs
        self.bm25 = BM25(docs)
        self.field_bm25 = FieldBM25(docs)
        if use_dense and onnx_model_dir is None:
            bundled = Path(__file__).resolve().parents[1] / "models/minilm"
            if (bundled / "onnx/model.onnx").is_file():
                onnx_model_dir = bundled
        self.dense = DenseIndex(docs, onnx_model_dir=onnx_model_dir) if use_dense else None
        self.lsa = LSAIndex(docs) if use_lsa else None

    def rank(self, query: str, method: str = "bm25", top_k: int = 10) -> list[tuple[dict, float]]:
        if method not in METHODS:
            raise ValueError("Unknown method")
        lexical = (
            self.field_bm25.scores(query)
            if method.startswith("field_")
            else self.bm25.scores(query)
        )
        if method in {"bm25", "field_bm25"}:
            scores = lexical
        else:
            if method in {"lsa", "lsa_hybrid"}:
                index = self.lsa
                if index is None:
                    raise ValueError("LSA was not loaded; create Retriever(..., use_lsa=True)")
            else:
                index = self.dense
                if index is None:
                    raise ValueError(
                        "The neural dense model was not loaded; create Retriever(..., use_dense=True)"
                    )
            scores = index.scores(query)
            if method.endswith("hybrid"):
                # Only lexical hits contribute to the fused ranking.
                lexical_order = np.argsort(-lexical, kind="stable")
                lexical_hits = lexical_order[lexical[lexical_order] > 0]
                semantic_order = np.argsort(-scores, kind="stable")
                scores = reciprocal_rank_fusion(lexical_hits, semantic_order, n_docs=len(self.docs))
        order = np.argsort(-scores, kind="stable")
        if method in {"bm25", "field_bm25"}:
            order = order[scores[order] > 0]
        order = order[:top_k]
        return [(self.docs[i], float(scores[i])) for i in order]


def main() -> None:
    parser = argparse.ArgumentParser(description="Search historical offshore incident alerts")
    parser.add_argument("--corpus", type=Path, default=Path("data/alerts.jsonl"))
    parser.add_argument("--method", choices=METHODS, default="bm25")
    parser.add_argument("--query", required=True)
    parser.add_argument("--top", type=int, default=5)
    parser.add_argument(
        "--onnx-model-dir", type=Path, help="Use the pinned offline MiniLM CPU export"
    )
    args = parser.parse_args()
    import sys

    sys.stdout.reconfigure(encoding="utf-8", errors="backslashreplace")
    docs = read_corpus(args.corpus)
    retriever = Retriever(
        docs,
        use_dense=args.method in {"dense", "hybrid", "field_hybrid"},
        use_lsa=args.method in {"lsa", "lsa_hybrid"},
        onnx_model_dir=args.onnx_model_dir,
    )
    print(f"Corpus: {len(docs)} documents | method: {args.method} | query: {args.query!r}\n")
    for rank, (doc, score) in enumerate(retriever.rank(args.query, args.method, args.top), 1):
        print(f"{rank}. [{doc['id']}] score={score:.4f} | {doc['title']}")
        if doc.get("pdf_path") and doc.get("pdf_url"):
            from .page_evidence import best_page

            evidence = best_page(doc["text"].split("\f"), args.query)
            if evidence:
                page, snippet = evidence
                print(f"   PDF p. {page} (query-term excerpt): {snippet}")
                print(f"   {doc['pdf_url']}#page={page}")
                continue
        print("   " + (doc.get("pdf_url") or doc.get("source_url", "")))


if __name__ == "__main__":
    main()
