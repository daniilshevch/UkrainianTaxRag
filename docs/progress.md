# Progress

Updated: 2026-12-30. Reasons for each choice are in [decisions.md](decisions.md), numbers in [results](../results/README.md).

| # | Stage | Status |
|---|---|---|
| 1 | Project skeleton: settings, Docker, tests | done |
| 2 | Tax Code parser | done |
| 3 | Chunking | done |
| 4 | UNLP PDF parser | done |
| 5 | Indexing and search: embeddings, pgvector, BM25, RRF | done |
| 6 | Search evaluation on UNLP | done |
| 7 | Reranker | **next**, the plan needs approval |
| 8 | Answers with citations and refusal | |
| 9 | Tax questions: collection, labels, evaluation | |
| 10 | Long-context baseline, API and local models | |
| 11 | API, frontend, demo | |
| 12 | README | |

## Where search stands

Share of UNLP test questions with a chunk of the right page in the first 8,000 characters:

| Search | Question only | With answer options |
|---|---|---|
| BM25, words as written (start) | 0.765 | 0.841 |
| Final hybrid | **0.938** | **0.951** |

Quality on tax questions has not been measured yet (stage 9).

## Money

About $0.15 of the $5 limit, all of it for embeddings.

## To do later

- **After 2027-01-01:** download the new revision of the Tax Code, then parse, chunk, embed and load it.
- **Before stage 9:** save five trial pages of ZIR by hand.
- **Stage 9:** compare chunks of 1,000 and 2,000 characters on the laws.
- Other open questions are at the end of [decisions.md](decisions.md).
