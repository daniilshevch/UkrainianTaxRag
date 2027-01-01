# Progress

Updated: 2027-01-01. Reasons for each choice are in [decisions.md](decisions.md), numbers in [results](../results/README.md).

| # | Stage | Status |
|---|---|---|
| 1 | Project skeleton: settings, Docker, tests | done |
| 2 | Tax Code parser | done |
| 3 | Chunking | done |
| 4 | UNLP PDF parser | done |
| 5 | Indexing and search: embeddings, pgvector, BM25, RRF | done |
| 6 | Search evaluation on UNLP | done |
| 7 | Reranker | done |
| 8 | Answers with citations and refusal | **in progress**: step 2 of 7 is done |
| 9 | Tax questions: collection, labels, evaluation | |
| 10 | Long-context baseline, API and local models | |
| 11 | API, frontend, demo | |
| 12 | README | |

## Where search stands

Share of UNLP test questions with a chunk of the right page in the first 8,000 characters:

| Search | Question only | With answer options |
|---|---|---|
| BM25, words as written (start) | 0.765 | 0.841 |
| Final hybrid | 0.938 | 0.951 |
| Final hybrid + reranker bge | **0.965** | **0.969** |

The reranker also puts the right page first more often: 0.673 -> 0.814, with options 0.717 -> 0.850.

Quality on tax questions has not been measured yet (stage 9).

## Plan of stage 8

| # | Step | Cost | Status |
|---|---|---|---|
| 1 | New revision of the Tax Code: download, parse, compare with the old one, vectors | up to $0.06 | waits for the API of the Rada; also new chunks and vectors of the Social Contribution Law (D53) |
| 2 | Answer format and prompt, check of quotes, correct names of points of the Social Contribution Law | $0 | done |
| 3 | Cost record with a stop before the limit, first answers to about 5 tax questions | up to $0.05 | the cost record is done |
| 4 | About 20 trial tax questions, 8 of them without an answer in the documents | about $0.20 | |
| 5 | 30 UNLP dev questions through the API: two models, 8,000 and 4,000 characters | $0.1589 | done |
| 6 | Judge of faithfulness on about 50 answers | about $0.20 | |
| 7 | Full UNLP runs with a local model in Colab: three models on dev, the best one on test | $0 | MamayLM on dev: 0.964 |

## Money

$0.3032 of the $5 limit: $0.1444 for embeddings and $0.1589 for answers to UNLP questions. All requests are in `results/costs.jsonl`. The goal is about $2 for the whole project; the present estimate is $2.1-2.4.

## To do later

- **Now (step 1 of stage 8):** download the new revision of the Tax Code, then parse, chunk, embed and load it.
- **Before stage 9:** save five trial pages of ZIR by hand.
- **Before stage 11:** decide where the reranker runs in the demo, because bge needs about 5 seconds per question on the CPU.
- **Stage 9:** compare chunks of 1,000 and 2,000 characters on the laws.
- Other open questions are at the end of [decisions.md](decisions.md).

## History

Newest entries go to the end. "D" is the number of a decision in [decisions.md](decisions.md). Recall is on UNLP dev questions without answer options, unless said otherwise.

### 2026-12-28: stages 1 and 2

- **Skeleton:** package with `uv`, `ruff` and `pytest`, `RAG_*` settings, Postgres with pgvector in Docker (D1-D4). `2b6d8a1`..`fbf097a`
- **Law parser:** one block format for all parsers, normalized text, amendment notes kept apart from the law, a check that no text is lost, download from the Rada API (D5-D14). `e441fc9`..`851032d`

### 2026-12-29: stages 3, 4 and the start of 5

- **Chunking:** chunks follow the tree of points and keep separate texts for search and for quotes. Changes to other laws are left out, and every part of a split point repeats its introduction (D15-D22). `636b811`..`ac119b3`
- **PDF parser for UNLP:** repairs mixed Cyrillic and Latin letters, chunks stay within one page and name their document (D23-D26). `3d03c5b`..`74e8405`
- **Search:** BM25, exact vector search in memory, hybrid with RRF (D27-D29). `53363f4`..`486f949`

### 2026-12-30: stages 5 and 6

- **Embeddings:** vectors in Parquet, paid for once, $0.0777. Python moved from 3.12.12 to 3.12.16, because the old build crashed together with the antivirus. HTTPS checks stay on (D30, D31). `f625e04`
- **pgvector:** exact search. An HNSW index was tested and left out, because exact search is fast enough at this size (D32, D33). `ea2886a`
- **Search command** that shows all three searches side by side (D34). `e58db32`
- **Evaluation:** dev and test come from different documents. First recall@5: BM25 0.664, vector 0.766, hybrid 0.791 (D35-D37). `59d493e`..`75a2202`
- **Dictionary forms in BM25:** hybrid recall@5 0.791 -> 0.843 (D38). `4cdd348`, `3e8c479`
- **First push** of 30 commits, after the whole history was checked for keys, UNLP data and large files.
- **Weighted RRF:** hybrid recall@5 0.843 -> 0.881 (D39). Section headings for PDF chunks were considered and left out (D40). `28f3f1e`, `1d4e48e`
- **Chunk size:** 1,000 characters chosen for UNLP out of 500, 1,000, 2,000 and 3,000, up to $0.0653 (D41). `5a84455`, `075c3a7`
- **Final run on test:** page recall at 8,000 characters 0.765 -> 0.938, with options 0.841 -> 0.951, $0.0007 (D42). `04df1f1`
- **Progress file** with this history. The plan of stage 7 (reranker) was shown and waits for approval. `e019942`

### 2026-12-30: stage 7

- **Plan approved.** Conditions: measure the speed on the CPU first and discuss Kaggle only if the full run takes more than a few hours; the libraries of the model are an optional group.
- **Step 1, reranker interface:** a model only gives scores, the order is made by our code. `none` returns exactly the same results as the hybrid on all 235 dev questions in both modes. A perfect reranker over 50 candidates would raise recall@1 from 0.609 to 0.974 (D43).
- **Step 2, choice of models:** gte and bge were chosen for measuring, 20 candidates instead of 50. The libraries are the optional group `rerank`. On the CPU with other programs closed, gte needs 2.6 seconds per question and bge 6.1; full runs on dev take about 20 and 47 minutes, so Kaggle is not needed. The full run needs a separate approval (D44).

### 2026-12-31: stage 7

- **Step 3, scores of the dev pairs:** a local reranker with a fixed version, and scores saved after each query. gte took 16 minutes and bge 37 for 9,400 pairs each, free of charge. Nothing is compared yet (D45). `c18354f`
- **Step 4, comparison on dev:** bge with 20 candidates is the best. MRR@10 0.721 -> 0.839 and page recall at 8,000 characters 0.902 -> 0.936, with options 0.774 -> 0.864 and 0.923 -> 0.945, all four gains proven. gte is weaker (MRR 0.796 and 0.799). 50 candidates were not measured, because they could help only 4 to 6 questions of 235 (D46). `0686f94`
- **Step 5, errors and named points:** the first chunk is from the right document for 234 of 235 dev questions, and half of the 52 errors are one page away (D48). bge put the named point first in all 42 questions checked on the Tax Code, so a direct lookup by number is not added (D47). `dce2bf5`
- **Step 6, one run on test:** the choice of dev is confirmed. MRR@10 0.765 -> 0.874 and page recall at 8,000 characters 0.938 -> 0.965, with options 0.808 -> 0.899 and 0.951 -> 0.969, all four gains proven. bge is kept (D49). **Stage 7 is finished**, free of charge. `d0e0391`
- **Push** of 13 commits, after a check of the whole history.

### 2027-01-01: stage 8

- **Plan approved.** Full UNLP runs move to an open model in Google Colab, the API gets 30 questions, and the judge reads about 50 answers (D50). Three local models are candidates (D51).
- **New revision of the Tax Code:** at 12:50 the API of the Rada answered with the server error 500 to a request for the list of revisions. Nothing was downloaded; the next try is after 20:00.
- **`gpt-6-luna`** replaces `gpt-5.4-nano` in the comparison, because the latter is shut down in April (D50). `e82709e`
- **Step 2, answer format:** the prompt, the format of an answer and a check of each quote by code (D52). Parts of articles are now called "ч." (D53). No model was called, free of charge. `d9a3bcd`
- **Metric of sentences without a proof** (D54). The user sees such a sentence with the mark "(не підтверджено)". `c030b3f`
- **Cost record** with a limit of $2.50 for the whole project (D55). `d989b7b`
- **Answers to UNLP questions:** prompts, runner and metric of the task, the same for the API and a local model, and a notebook for Colab (D56). Only a fake server was asked. `78f806b`
- **Step 5, 30 UNLP questions through the API:** gpt-5.4-mini and gpt-6-luna with 8,000 characters both 0.994, with 4,000 characters 0.977 and 0.994; $0.1589. The questions are too easy to choose a model with them (D57).
- **First start of the notebook in Colab:** the package, `llama.cpp` and the model were installed, but the server could not take port 8080, which was already in use there. The notebook uses 18080 now.
- **Second model in the same session:** the notebook did not stop the server of the first model, and the memory of the session ran out. It stops the old server before the download now.
- **MamayLM on dev,** 235 questions in Colab: 0.964 with the question only and 0.958 with options, free of charge (D58).
