# Search results on UNLP 2026

Each row after the first three adds one change to the row above. The number is the share of questions for which a chunk of the right page is among the first 8,000 characters of found text. "Answer found" also needs the correct answer in the chunk, and uses the test questions whose answer is on the page word for word (119 of 226).

| Search | Dev | Test | Test, answer found | Dev, with options | Test, with options | Test, answer found, with options |
|---|---|---|---|---|---|---|
| BM25, words as written | 0.672 | 0.765 | 0.748 | 0.774 | 0.841 | 0.899 |
| vector search | 0.787 | 0.863 | 0.874 | 0.791 | 0.880 | 0.891 |
| hybrid, equal weights | 0.791 | 0.863 | 0.874 | 0.838 | 0.898 | 0.941 |
| + dictionary forms of words | 0.860 | 0.894 | 0.933 | 0.847 | 0.920 | 0.958 |
| + weights 0.6 / 0.4, constant 10 | 0.881 | 0.907 | 0.958 | 0.860 | 0.943 | 0.983 |
| **+ chunks of 1,000 characters** | **0.902** | **0.938** | **0.958** | **0.923** | **0.951** | **0.983** |

The final search without one of its parts:

| Search | Dev | Test | Test, answer found | Dev, with options | Test, with options | Test, answer found, with options |
|---|---|---|---|---|---|---|
| **+ chunks of 1,000 characters** | **0.902** | **0.938** | **0.958** | **0.923** | **0.951** | **0.983** |
| final without vector search | 0.851 | 0.889 | 0.849 | 0.868 | 0.903 | 0.966 |
| final without BM25 | 0.864 | 0.903 | 0.916 | 0.902 | 0.943 | 0.941 |

- **Dev** (235 questions, 21 documents) was used to choose the settings. **Test** (226 questions, 20 other documents) was measured only after the settings were fixed: once for this table and once for the reranker below.
- All 461 questions were seen earlier, when the PDF parser and the chunks were checked, so test is not completely unseen. No search setting was chosen with it.
- "With options" means that the six answer options are added to the query. The participants of the task had them; a real user does not.
- These numbers are only about search. They cannot be compared with the scores of the task, which also count the chosen answer.
- The questions and PDF files have no license, so they are not in this repository.

## Reranker

A reranker reads the question together with each of the first 20 chunks of the final search and orders them again. "Page found" is the metric of the first table. MRR@10 shows how high the first right chunk is: 1 for the first place, 0.5 for the second.

| Reranker | Questions | MRR@10 | Page found | MRR@10, with options | Page found, with options |
|---|---|---|---|---|---|
| none | dev | 0.721 | 0.902 | 0.774 | 0.923 |
| gte-multilingual-reranker-base | dev | 0.796 | 0.928 | 0.799 | 0.940 |
| **bge-reranker-v2-m3** | dev | **0.839** | **0.936** | **0.864** | **0.945** |
| none | test | 0.765 | 0.938 | 0.808 | 0.951 |
| **bge-reranker-v2-m3** | test | **0.874** | **0.965** | **0.899** | **0.969** |

bge was chosen on dev, and only bge was measured on test. This was the second look at test, after the table above; nothing was changed after either of them.

| File | What is in it |
|---|---|
| `final.jsonl` | this table with all metrics, dev and test (`python -m tax_rag.evals.final`) |
| `chunk_sizes.jsonl` | chunks of 500, 1,000, 2,000 and 3,000 characters, dev |
| `fusion_grid.csv` | 330 settings of the hybrid search, dev |
| `rerankers.jsonl` | two rerankers with 10 and 20 candidates on dev, bge with 20 on test, and the intervals of the changes (`python -m tax_rag.evals.rerankers`) |
| `search.jsonl` | the first comparisons of the searches, dev |

The reasons for each choice are in [docs/decisions.md](../docs/decisions.md), decisions 35-49.

## Answers

Score of the UNLP task: `0.5 * right letter + 0.25 * right document + 0.25 * page`. 30 dev questions, query with options, sources after the bge reranker.

| Model | Context, characters | Score | Right letter | Document | Page |
|---|---|---|---|---|---|
| gpt-5.4-mini | 8,000 | 0.994 | 1.000 | 1.000 | 0.976 |
| gpt-5.4-mini | 4,000 | 0.977 | 0.967 | 1.000 | 0.976 |
| gpt-6-luna | 8,000 | 0.994 | 1.000 | 1.000 | 0.975 |
| gpt-6-luna | 4,000 | 0.994 | 1.000 | 1.000 | 0.975 |

This is a small check, not a final result: the sample is part of dev, one question is 3.3 points, and the models are equal within this precision.

All 235 dev questions, a local model with 4 bits on a free T4 GPU, 8,000 characters:

| Model | Query | Score | Right letter | Document | Page |
|---|---|---|---|---|---|
| MamayLM-Gemma-3-12B v2.0 | question | 0.964 | 0.953 | 0.992 | 0.957 |
| MamayLM-Gemma-3-12B v2.0 | question + options | 0.958 | 0.949 | 0.983 | 0.949 |

Two more models follow on dev, then the best one on test.
