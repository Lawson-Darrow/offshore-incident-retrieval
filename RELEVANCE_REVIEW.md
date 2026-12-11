# Full-text relevance judgments

This evaluation uses 20 previously specified operational queries and 16 safety alerts. Each row in `data/fulltext_reviewed.csv` is one query paired with one complete alert. A multi-incident alert receives a single grade based on its most useful documented incident or recommendation. Page references are one-based PDF pages.

## How the judgments were made

The December 10 review used the verified page text. The worksheet showed each query, document ID, title and PDF link. It hid provisional grades and model rankings. The same assessor had seen some preliminary results. Grades were fixed before scoring the final run. There was no independent human validation.

| Grade | Rule |
| --- | --- |
| 2 | The report documents the event, mechanism or preventive action the question asks for. |
| 1 | The report supplies a concrete transferable lesson but differs on an important condition, such as the energy source, task, or observed outcome. |
| 0 | The alert supplies no specific evidence useful for the question. A shared industry term alone is insufficient. |

For an event query, distinguish a documented outcome from a hazard that might have occurred. For a corrective-action query, a directly applicable recommendation can qualify even if the initiating event differed. A suspected mechanism retains the report's uncertainty. Each positive judgment includes a page or page range and an explanation. Some close exclusions also include page references. Other exclusions summarize the event and the missing criterion.

## Decisions a reviewer may want to revisit

| Query and report | Grade | Evidence |
| --- | ---: | --- |
| q05 · Alert 506 | 1 | Pages 1–2 describe a live-cabinet arc flash, charring and a burn. The alert does not establish combustion of fuel. None of the 16 reports met every condition of this question. |
| q11 · Alert 484 | 1 | Pages 1–2 document residual pressure and inadequate isolation while bleeding a gas-lift line. The report does not say the crew assumed the entire line was depressurized. |
| q11 · Alert 509 | 2 | Page 2 specifically reports the worker's assumption that the line and valve were fully depressurized before disassembly. |
| q12 · Alert 481 | 0 | Page 1 attributes the movement of loose helideck skirting to rotor downwash. Weather was the condition specified by the query. |
| q17 · Alert 509 | 1 | Pages 2–3 address failure to verify zero energy before valve maintenance. The source of energy was gas pressure, while the question specifies electricity. |
| q19 · Alert 522 | 0 | Pages 2–3 identify bearing seizure, wear and corrosion. They do not diagnose fatigue cracking from repeated vibration. |

There are **49 grades of 2**, **35 grades of 1** and **236 grades of 0**.

## Interpreting the evaluation

The queries and documents form a small, selected collection. Query q08, about job safety analysis, has 13 positive matches. Query q19, about vibration-induced fatigue cracking, has one. Precision@5 therefore has different attainable ceilings across queries. The metrics describe retrieval against these judgments and this collection. They do not establish a performance difference across the full offshore archive.

The frozen CSV has SHA-256 `eeea8f1c63bdb6ead39e3566e5bcacec03de65eb49d5021c1b3321adfa46a18e`. The research data, full-text extraction and system outputs can be examined locally. Open the alert in `fulltext/pdfs/` or use the publisher URL in each worksheet row.

