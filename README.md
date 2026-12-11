# Retrieving Lessons from Historical Oil & Gas Incidents

Lawson Darrow · UIUC CS 410 · December 2026

Describe an offshore equipment failure or near miss to find related BSEE safety alerts. The tool ranks 16 reports and links to the original PDFs. Where query terms match, it also returns a page number and excerpt.

[Watch the narrated software tutorial on Illinois MediaSpace](https://mediaspace.illinois.edu/media/t/1_1zu3v2p2) · [Download the complete project with the offline model](https://github.com/Lawson-Darrow/offshore-incident-retrieval/releases/download/v1.0.0/CS410_Incident_Retrieval_Final.zip)

## Run your first search

Open a terminal in the folder containing this README. The standalone search needs Python 3 with SQLite FTS5.

```console
python fulltext/seed_search.py "fatigue cracking pipe nipple"
```

The first hit is **Alert 502, page 1**. Open `fulltext/pdfs/bsee-502.pdf` to see the failed threaded connection on the compressor suction scrubber.

## Run the hybrid search

Use Python 3.13 or 3.14. On Windows, substitute `py -3.14` for `python` if needed. Install the dependencies in your virtual environment.

```console
python -m pip install -r requirements-fulltext.txt -r requirements-onnx.txt
```

The complete ZIP includes the MiniLM model. For a source checkout, download it once.

```console
python -m incident_retrieval.onnx_minilm --out models/minilm
```

Searches then run offline. To return the three highest-ranked alerts, run

```console
python -m incident_retrieval.retrieval --method hybrid --query "gas escaping from damaged piping" --top 3
```

## How the software works

The corpus contains 49 pages from 16 [BSEE safety alerts](https://www.bsee.gov/guidance-and-regulations/guidance/safety-alerts-program). Each alert is one searchable document, including alerts that describe several incidents. The [source manifest](fulltext/manifest.csv) records PDF URLs, page counts and hashes. The [page index](fulltext/reports.jsonl) preserves the original page order. Consult the PDFs for figures, captions and page layout. The preparation step checks the source manifest, PDF hashes, page counts and extracted text before building `data/alerts.jsonl`.

| Method | How it ranks an alert |
| --- | --- |
| `bm25` | Matches terms in the title and full report, accounting for document length. |
| `field_bm25` | Weights term matches in the title (0.5), description (1.0), causal evidence (1.5) and recommendations (1.5). Missing fields contribute zero. |
| `dense` | MiniLM embeds 150-word chunks with 30 words of overlap. The best chunk-to-query cosine similarity sets the alert’s score. |
| `hybrid` | Combines BM25 and MiniLM rankings using reciprocal rank fusion with a rank constant of 60. |
| `field_hybrid` | Applies the same fusion rule to field-aware BM25 and MiniLM. |

Headings, recommendation phrases and causal cues identify the fields. After ranking reports, SQLite selects a page excerpt using query terms. A semantic match can therefore return a report link without an excerpt. The standalone search uses SQLite BM25 for both steps.

The CPU encoder verifies the model and vocabulary hashes, tokenizes up to 256 tokens per chunk, then applies masked mean pooling and L2 normalization. The model revision and license accompany the [model source record](models/minilm/SOURCE.txt).

## Reproduce the evaluation

```console
python -m incident_retrieval.experiment --out results/my_run.json
```

The JSON contains aggregate metrics, settings and the hash of the judgments. The companion `results/my_run_per_query.csv` lists metrics and the five highest-ranked document IDs for each query and method.

| Method | Precision@5 | nDCG@10 | MRR |
| --- | ---: | ---: | ---: |
| BM25 | 0.520 | 0.810 | 0.8667 |
| MiniLM | 0.530 | 0.795 | 0.8542 |
| BM25 + MiniLM | **0.570** | 0.825 | **0.9125** |
| Field-aware BM25 | 0.490 | 0.825 | 0.9000 |
| Field-aware BM25 + MiniLM | 0.530 | **0.826** | **0.9125** |

Across 20 queries, the hybrid returned 57 relevant reports in 100 top-five positions. BM25 returned 52. The field-aware hybrid led the standard hybrid by 0.0014 on nDCG@10. The collection is too small to draw a strong conclusion from that difference.

The evaluation covers all 320 query–report pairs. One review assigned grades of 0 (irrelevant), 1 (partial match) or 2 (direct match). All 84 positive judgments cite source pages. The grades have no independent human validation. Precision and reciprocal rank count both positive grades, while nDCG gives more weight to direct matches. [Grading procedure and examples](RELEVANCE_REVIEW.md) · [Judgments and evidence](data/fulltext_reviewed.csv) · [Reference results](results/fulltext_16_reviewed.json)

## Verify the corpus and run the tests

```console
python -m incident_retrieval.prepare_fulltext
python -m incident_retrieval.quality --out results/fulltext_16_quality.json
python -m pip install -r requirements-dev.txt -r requirements-lsa.txt -r requirements-fulltext.txt -r requirements-onnx.txt
python -m pytest -q
```

To run a second assessment, create a blank worksheet, fill in its grades and pass it to the experiment with `--qrels`. The evaluator checks that each query-report pair has one valid grade.

```console
python -m incident_retrieval.prepare_fulltext --review data/my_review.csv
```
