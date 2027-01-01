# Design decisions

Each entry records the decision, the alternatives and the reason for the choice.

## 1. Raw data stays out of git

- **Date:** 2026-12-28
- **Decision:** `data/` and `research/raw/` are ignored. The repository holds only code, notes and metrics.
- **Alternatives:** commit the raw files; use Git LFS.
- **Why:** the UNLP 2026 dataset has no license, so it must not be redistributed. The Tax Code HTML is about 8 MB per revision and can be downloaded again from the official API.

## 2. Model names live in the environment, not in code

- **Date:** 2026-12-28
- **Decision:** `RAG_LLM` and `RAG_EMBEDDINGS` have no default in code. Development values are listed in `.env.example`. Code that needs a model fails with a clear error if the variable is missing.
- **Alternatives:** defaults in `config.py`.
- **Why:** a forgotten variable cannot silently start a paid model, and every evaluation run states its models explicitly. The cost is one extra setup step: copying `.env.example` to `.env`.

## 3. Provider API keys are loaded with `load_dotenv()`

- **Date:** 2026-12-28
- **Decision:** `.env` is loaded into the process environment at startup, where LangChain integrations look for keys such as `OPENAI_API_KEY`.
- **Alternatives:** a separate `Settings` field for each provider key.
- **Why:** `pydantic-settings` reads `.env` only into its own object, so LangChain would not see the key. With `load_dotenv()`, switching providers needs no code change.

## 4. Postgres image is pinned, tables come later

- **Date:** 2026-12-28
- **Decision:** use `pgvector/pgvector:1.0.0-pg17`. The init script only enables the `vector` extension; it creates no tables.
- **Alternatives:** the floating `pg17` tag; Postgres 18; creating the schema now.
- **Why:** a floating tag can change the pgvector version between two evaluation runs. Postgres 17 is mature and the project needs nothing from version 18. The table layout depends on the chunk format, which is defined in the chunking stage.

## 5. Parsers return a flat list of blocks

- **Date:** 2026-12-28
- **Decision:** every parser returns `Block` objects. Each block carries its full position (section, article, point) or its PDF page. Repealed points are kept and marked `repealed`.
- **Alternatives:** a tree of sections, articles and points; dropping repealed points while parsing.
- **Why:** a flat list is easy to store, check and chunk, and it also fits PDFs, which have no reliable hierarchy. Keeping repealed points makes it possible to verify that no paragraph was lost; they can be excluded from the index later.

## 6. Anchors identify blocks, not point numbers

- **Date:** 2026-12-28
- **Decision:** `block_id` for laws is the paragraph anchor from the official HTML, such as `n6951`.
- **Alternatives:** the point number or the full path.
- **Why:** point numbers repeat. Subsection 2 of Section XX has two different points 71, 72 and 74, and subsection 10 has two points 62. In the checked revision all anchors are unique.

## 7. `lxml` reads the HTML

- **Date:** 2026-12-28
- **Decision:** use `lxml` to extract paragraphs.
- **Alternatives:** BeautifulSoup; the standard `html.parser`.
- **Why:** it tolerates the unquoted attributes in the source and reads the whole code (about 8 MB) in under a second. BeautifulSoup has a friendlier API but is slower, and `html.parser` would need more code of our own.

## 8. Normalization changes only whitespace

- **Date:** 2026-12-28
- **Decision:** a lost superscript is written as `39-1`, and only when the numbers do not look like a range, a rate or a product code.
- **Alternatives:** joining every `N - N`; restoring real superscripts (`39¹`).
- **Why:** joining everything would turn `2012 - 2015` or `0,1 - 1` into wrong values. `39-1` can be typed in a query, unlike `39¹`. Because no other characters change, the result can be compared with the source automatically.

## 9. Amendments are recognized by the words before the law

- **Date:** 2026-12-28
- **Decision:** a law counts as an amendment only after "згідно із", "в редакції", "на підставі" or "внесених". The full note text is always kept, even when nothing is recognized in it.
- **Alternatives:** treating every law number in a note as an amendment; keeping only the raw text.
- **Why:** about 60 references only point to another law ("див. пункт 2 розділу II Закону № ..."). Counting them would give points a wrong last amendment date.

## 10. An open note ends at the next opening brace

- **Date:** 2026-12-28
- **Decision:** a note without `}` continues into the following paragraphs only if the next brace closes it. Otherwise it ends with its own paragraph.
- **Alternatives:** counting braces; treating every paragraph separately.
- **Why:** one note in article 267 is never closed. Counting braces hides the rest of the code, including the single tax chapter. Three notes at the start of the code do span several paragraphs, so they cannot be read one paragraph at a time either.

## 11. A stack of open levels defines the position of a paragraph

- **Date:** 2026-12-28
- **Decision:** paragraphs are read in order, and each new number closes the levels it does not belong to.
- **Alternatives:** deriving the position from the number alone.
- **Why:** numbers are not enough. The military levy is point 16-1 of the transitional provisions, and its subpoints are numbered 1.1 to 1.17; point 29 also has a subpoint 1.1. Paragraphs without a number join the last open block, because the source does not show whether they continue a list item or the point above it.

## 12. Notes belong to the level they name

- **Date:** 2026-12-28
- **Decision:** a note is attached to the point, article or section named in it. If that element no longer exists, the note goes to its parent. A block is `repealed` only when nothing but its number is left.
- **Alternatives:** attaching every note to the paragraph before it.
- **Why:** "{Стаття 39 із змінами ...}" stands after the last point of the article and would give that point a wrong amendment date. "Абзац другий пункту 291.3 виключено" removes one paragraph, not the whole point.

## 13. The parser fails if any text is lost

- **Date:** 2026-12-28
- **Decision:** after parsing, all characters of the source document are compared with the characters in blocks and notes. Any difference stops the command, and no file is written.
- **Alternatives:** checking once by hand; comparing only the number of articles.
- **Why:** silent loss is the most dangerous parser error: an early version hid everything after article 267 without failing. The check runs on every law and revision, including those we have not seen yet. It does not check order or levels; tests and the report cover those.

## 14. Laws are downloaded by the day they are in force

- **Date:** 2026-12-28
- **Decision:** the downloader reads the document card, finds the revision in force on the requested day and saves it as `<number>_<revision date>.html`. Cached revisions are never requested again. The pause between requests is always 6 seconds, and a refused request is not retried.
- **Alternatives:** always downloading the current text; requiring an exact revision date; a faster rate at night, which the API allows.
- **Why:** the Tax Code changes on 2027-01-01, and answers must match a date. The user knows the day, not the list of 250 revisions. The page is saved only if its own number and date match the request, so an error page cannot enter the cache.
- **Implementation note:** the standard `urllib` is enough for two requests per law and adds no dependency.

## 15. Chunk size is measured in characters

- **Date:** 2026-12-29
- **Decision:** the limit and the overlap are in characters. The starting values are 2000 and 200; the final ones are chosen by experiments in the retrieval evaluation stage.
- **Alternatives:** tokens of a particular model.
- **Why:** token counts depend on the tokenizer, so changing the embedding model would also change the chunks, and the comparison of models would not be fair.

## 16. A chunk has separate texts for search and for quotes

- **Date:** 2026-12-29
- **Decision:** `context` holds the path, the article title and the introductory line. `text` holds only the wording of the law. Search uses both, quotes are checked only against `text`.
- **Alternatives:** one text with the prefix inside.
- **Why:** without the context, "2) 5 відсотків ..." cannot be found or understood. But the prefix is our own text, and a quote that contains it would not be verbatim. "Verbatim" means equal to the source except for whitespace, see decision 8.

## 17. Chunk sizes are compared at an equal amount of context

- **Date:** 2026-12-29
- **Status:** a rule for the retrieval evaluation stage.
- **Decision:** when chunk sizes are compared, each configuration returns its top chunks until they reach the same total size, about 8000 characters with context included. Recall is computed on that set. Recall@k with a fixed k is used only to compare methods on the same chunks.
- **Alternatives:** Recall@k with the same k for all sizes.
- **Why:** a larger chunk contains more points, so it finds the right one more often at the same k, but the model then receives more irrelevant text. A fixed k would reward size, not search quality.

## 18. Chunks follow the tree of points

- **Date:** 2026-12-29
- **Decision:** a point stays whole if it fits into the limit with all its subpoints. Otherwise it is divided between subpoints, and small neighbours inside the same point are packed together. The limit covers the context too. Chunks repeat the introductory lines of their parent points; a line longer than 15% of the limit (300 characters for 2000) is cut in the middle. An introductory phrase alone does not become a chunk.
- **Alternatives:** one chunk per block; one chunk per point; windows of a fixed size; merging neighbouring points.
- **Why:** in the Tax Code, 2483 blocks are shorter than 200 characters, while whole points reach 197,000. Fixed windows cut points in random places and make exact citations impossible. Merging points would blur which one is cited.
- **To check in evaluation:** packing puts several unrelated definitions of article 14 into one chunk, which may weaken vector search for a single term.

## 19. Long blocks are split at natural borders

- **Date:** 2026-12-29
- **Decision:** a block over the limit is split at line ends, then at sentence ends, and only then between words. Every part is an exact piece of the block. A part repeats up to 200 characters of the previous one, but only whole sentences, except after a cut in the middle of a sentence. Later parts get the introduction of the block in the context (decision 22), and parts of a table get its header. Table rows are not repeated.
- **Alternatives:** a fixed window with a constant overlap; a ready splitter from LangChain; no overlap.
- **Why:** a constant overlap starts parts in the middle of a sentence. In legal text the last sentence is often longer than the overlap, so most parts repeat nothing, and the topic line in the context connects them instead. Our own code keeps the parts verbatim and knows about tables.
- **Known limits:** a sentence that ends with a word shorter than four letters is not recognized as an end, because such words are usually abbreviations. With a limit of 1000, 38 of 7664 chunks are longer than the limit (up to 1149), because the context of deeply nested points is long. With 2000 and 3000 there are none.

## 20. The chunking command fails if any text is lost

- **Date:** 2026-12-29
- **Decision:** before saving, the command checks that every block in force is covered, that every chunk text is verbatim, and that no repealed block is included. An introductory phrase may be only in the context. The file name contains the limits, so results of different settings never overwrite each other. Chunks are stored as JSON Lines; the database comes in the indexing stage.
- **Alternatives:** check only in tests; write directly to Postgres.
- **Why:** tests use small examples, while a real law may contain a case that nobody expected. The table depends on the embedding model, which is not chosen by experiments yet.

## 21. Changes to other laws are left out of the chunks

- **Date:** 2026-12-29
- **Decision:** a point that starts with "Внести зміни до таких законодавчих актів" is left out with everything after it, until the next point by number or the end of the section. The parsed file still contains it, and the command prints how many blocks were left out.
- **Alternatives:** keep everything; list the anchors by hand for each law.
- **Why:** such a point quotes other laws, and their numbers look like points of this law. A citation of the Criminal Code would point to "Розділ VIII › п. 1" of the Social Contribution Law. A rule also works for the next revision, while a list of anchors could silently become outdated.
- **Result:** in the Social Contribution Law, point 11 of Section VIII is left out: 97 blocks, 41 of 247 chunks. In the Tax Code nothing is left out. Section XIX was read in full: it repeals other laws but does not quote changes to them. A search for typical phrases ("викласти в ... редакції", "доповнити", "виключити" and others) found 72 of the 97 blocks of point 11, and no changes to other laws in the whole Tax Code.
- **Kept on purpose:** 11 points of Subsection 10, Section XX (54 and 60-2 to 60-11) quote temporary or old wordings of the Tax Code itself. They are rules of this law and have correct paths.

## 22. Every part of a split point repeats its introduction

- **Date:** 2026-12-29
- **Decision:** the context of each later part contains the lines without which its text could be misunderstood: the first line of the point; the line that introduces a quoted wording ("... в такій редакції:"), until the quote ends; and the phrase before a list, if the part starts inside this list. Subpoints get the same lines from their parent points.
- **Alternatives:** only the first line, as before; a larger overlap; a special case for the affected points.
- **Why:** points 60-3 and 60-5 of Subsection 10, Section XX quote rules that applied until 31 December 2020, and three parts had lost this date. The problem was wider: without "Не вважаються роялті платежі, отримані:" a list means the opposite. A phrase is not repeated after its list ends, because then it would mislead.
- **Known limits:** the end of a list and of a quote is recognized by punctuation, so an unusual point may lose a phrase or keep it too long.
- **Result:** the date is present in every part with limits of 1000, 2000 and 3000. The totals changed little: 3922 chunks in the Tax Code and 202 in the Social Contribution Law.

## 23. `pypdfium2` reads PDF files

- **Date:** 2026-12-29
- **Decision:** use `pypdfium2`, the PDF engine of Chrome.
- **Alternatives:** `pypdf`; Poppler as an external program; PyMuPDF.
- **Why:** on the 41 UNLP files, `pypdfium2`, `pypdf` and Poppler find the correct answer verbatim on the right page equally often (233 of 461), and `pypdfium2` is about 8 times faster than `pypdf` (2.9 s and 24.6 s). Poppler must be installed separately, which is inconvenient on Kaggle. PyMuPDF was not tested: its AGPL license does not suit a public project under a permissive license.

## 24. PDF text is repaired where search would fail

- **Date:** 2026-12-29
- **Decision:** the reader writes words with mixed Latin and Cyrillic letters in one alphabet, removes page numbers, restores words split by a hyphen at the line end, and replaces known characters of symbol fonts. Unlike the law parser (decision 8), it changes letters, but the text looks the same as on the page.
- **Alternatives:** leave the text as it is; repair it only inside the search index.
- **Why:** 984 words in the files mix the alphabets ("лiкування" with the Latin "i"), mostly in three documents. Keyword search cannot find them, and embeddings suffer too. In one of these documents, the average share of question words found on the right page grew from 0.48 to 0.61 (only 7 questions). Over all questions the change is small: 0.528 to 0.532.
- **Known limits:** a hyphen is removed only if the document has the same word without it, so some split words keep a wrong hyphen. The questions also contain a few mixed words, so the search must repair the query in the same way.

## 25. A PDF block is one paragraph of one page

- **Date:** 2026-12-29
- **Decision:** lines are joined into a paragraph unless the line break was made on purpose: the first word of the next line would have fitted on the previous one, or a list item starts. The path of every block is the title from the first page, for example "ІНСТРУКЦІЯ ... РЕТАБОЛІЛ". A paragraph that continues on the next page makes two blocks.
- **Alternatives:** one block per page; one block per line; layout analysis with coordinates or a neural model.
- **Why:** a page is too large for one block, and a line is a random piece of a sentence. The rule needs only text and no new dependency. Questions name the medicine or the sport, but most pages do not, so the title must go with every block. The page number is a part of the UNLP metric and must be exact.
- **Result:** 41,321 lines became 16,044 blocks without losing text. Of the 234 correct answers found verbatim on the right page, 232 are inside one block.
- **Known limits:** table cells are read as separate short blocks without their column headers: 4,711 blocks are shorter than 30 characters. The title is found by the words "ПРАВИЛА" and "ІНСТРУКЦІЯ"; another kind of document gets no title, because a wrong one would be repeated in every chunk.

## 26. PDF chunks are groups of paragraphs of one page

- **Date:** 2026-12-29
- **Decision:** neighbouring paragraphs of a page are packed into chunks up to the same limit as in laws. A page over the limit is divided evenly. The context has the title of the document, the phrase before a list that has not ended, and an unfinished sentence or heading from the end of the previous page. Long paragraphs are split by the same code as long points of a law.
- **Alternatives:** chunks across pages; one chunk per page; filling each chunk to the limit; repeating whole paragraphs as an overlap.
- **Why:** one page per chunk keeps the page number exact, and the context repairs most of the damage from this border. Filling to the limit leaves tiny chunks at the end of pages. Only the grouping is separate for PDF files; the limit, splitting, context rules and checks are shared, so UNLP tests the same method.
- **Result:** all 234 correct answers that are verbatim on the right page are inside one chunk with limits of 1000, 2000 and 3000. This does not yet show that search will find these chunks.
- **Known limits:** headings are not recognized, so the second chunk of a page does not know its section, such as "Побічна дія". To consider if evaluation shows a problem.

## 27. BM25 searches whole words, without merging word forms (changed by decision 38)

- **Date:** 2026-12-29
- **Decision:** `bm25s` with its usual parameters (`k1 = 1.5`, `b = 0.75`) searches the context and the text of a chunk. Numbers such as "291.4", "39-1" and "0,5" are single tokens. Documents and questions go through the same function, which also repairs mixed alphabets. "податок" and "податку" stay different words for now.
- **Alternatives:** merge word forms from the start with a stemmer or a dictionary; the full-text search of Postgres, which is not BM25 and has no Ukrainian configuration.
- **Why:** if word forms were merged at once, we would not know how much it helps. It will be a separate row in the results table of the evaluation stage.
- **Result:** an index of 4,124 law chunks is built in 2 s, and a question takes less than 1 ms. For 1,717 of the 1,719 point numbers of the Tax Code, the query "п. <number>" finds the point in the top 5, for 1,651 of them in the first place.
- **Known limits:** a chunk that mentions a point several times may rank above the point itself: for "п. 291.4" the point is only fourth. Everyday words such as "спрощенка" are not in the law, so BM25 cannot use them.

## 28. Exact vector search is the reference

- **Date:** 2026-12-29
- **Decision:** the in-memory store compares the question with every chunk by cosine similarity. It has the same interface as the future pgvector store. A store holds one collection of chunks with vectors of one model, and the collection is chosen when the store is created.
- **Alternatives:** start with an approximate index (HNSW); pass filters by document and revision to every search.
- **Why:** exact search never misses the nearest chunk, so pgvector and HNSW can be checked against it. BM25 depends on the whole collection and cannot be filtered later without changing its scores, so choosing the collection in advance keeps both parts of the hybrid search on the same chunks.
- **Result:** on random vectors of size 1536, a search takes about 2 ms for 5,716 chunks (all chunks we have now) and 16 ms for 50,000. Creating the vector of the question is not included.
- **Safety:** a zero or broken vector, a different vector size or a different number of chunks is an error. Two models with the same vector size cannot be told apart here, so the name of the model must be stored with the vectors (embeddings step).

## 29. Hybrid search joins ranks, not scores (settings changed by decision 39)

- **Date:** 2026-12-29
- **Decision:** Reciprocal Rank Fusion with the standard constant 60. Each search gives 50 candidates, and both have the same weight. For equal scores, the chunk that comes first in the first list wins.
- **Alternatives:** a weighted sum of scores; a different weight for each search; a ready retriever from LangChain.
- **Why:** BM25 scores have no upper limit, and the cosine similarity is at most 1, so a sum needs normalization and a weight to tune. RRF needs neither. Our own code is short, and fusion is a subject of the experiments.
- **Known limits:** RRF does not know how sure a search is: a first place with a weak match counts as much as a perfect one. The values 60 and 50 are starting points, to be checked on the development questions in the evaluation stage.
- **Result:** checked only on made-up lists. Whether the hybrid is better than each search alone will be measured in the evaluation stage.

## 30. Vectors are kept in Parquet files and paid for once

- **Date:** 2026-12-29
- **Decision:** the command `python -m tax_rag.embeddings` saves the vectors of each chunk file to `data/embeddings/<model>/<chunk file>.parquet`, with the hash of the text and the name of the model. Only texts without a vector are sent. Without `--pay` the command only counts tokens and shows the price. The price is set in `RAG_EMBEDDINGS_PRICE`.
- **Alternatives:** write directly to Postgres; JSON Lines; NumPy files; the Batch API.
- **Why:** files work without a database and can be made in a GPU notebook. The hash shows that a text has changed, and lets a new revision of a law reuse the vectors of unchanged points. The model name prevents a mix of two models with the same vector size. Batches are saved one by one, so a failure loses at most one. The whole corpus costs less than $0.08, so a slower Batch API is not worth it.
- **Result:** 5,716 chunks have 3,884,931 tokens, counted with the tokenizer of `text-embedding-3-small`: $0.0777 at $0.02 per million. The largest chunk has 1,353 tokens, and the limit of the model is 8,192.
- **Checked:** all 5,716 vectors have size 1,536 and length 1, and every tested chunk is the nearest to itself. A second run finds nothing to pay for.
- **First look, not an evaluation:** on five questions about the law, vector search found the exemptions from the social contribution (article 4, point 4), which were not in the top 5 of BM25. It did not help with "спрощенка", and for "п. 291.4" the hybrid lost the point that BM25 had fourth.

## 31. HTTPS works through the antivirus without turning anything off

- **Date:** 2026-12-30
- **Decision:** commands that use the network call `truststore.inject_into_ssl()`, so Python trusts the certificates of the operating system. On the development machine, the Python 3.12.16 build from `uv` replaced 3.12.12.
- **Alternatives:** an exception in the antivirus; removing `SSLKEYLOGFILE` for our process; turning off verification, which is never acceptable.
- **Why:** there were two separate problems. The antivirus replaces certificates with its own, and libraries with their own certificate list reject them. It also sets `SSLKEYLOGFILE`, which crashed `ssl.create_default_context()` in the 3.12.12 build, and `langchain_openai` calls this function on import. The newer build does not crash.
- **Result:** the real client connects, and sites with a wrong or self-signed certificate are still rejected.

## 32. One table for chunks, and a table of vectors for each model

- **Date:** 2026-12-30
- **Decision:** `chunks` keeps each chunk as JSON with its collection and position; `vectors_<model>` keeps its vector. A collection is one chunk file: a document revision cut with one configuration. A search is limited to the chosen collections. New libraries: `psycopg` (the PostgreSQL driver) and `pgvector` (passes vectors to it).
- **Alternatives:** one table with a column per model; a separate column for each metadata field; the ready vector store of LangChain.
- **Why:** vectors of different models have different sizes, and a new model must not touch the old vectors. Choosing the collection already filters by document and revision, so separate columns are not needed yet. If the chunks of a collection change, the old vectors of all models are deleted with them, and a search that needs them fails with a clear message.
- **Lesson:** the first query took 61 ms, because PostgreSQL prepared the text of all 4,124 chunks before sorting. Choosing the nearest first and reading only their texts takes 18 ms.

## 33. Exact search in PostgreSQL, without an HNSW index

- **Date:** 2026-12-30
- **Decision:** no index. PostgreSQL compares the question with every vector.
- **Alternatives:** HNSW, which was the first plan; IVFFlat, not tested.
- **Why:** HNSW saves about 15 ms, while the request that turns a question into a vector took 130-600 ms in a few trials. The user would not notice the difference, and an index has to be built, tuned and checked for losses.
- **Result:** 4,124 chunks of both laws, 200 questions, measured with `python -m tax_rag.store.hnsw_experiment`:

| Search | recall@10 | Median | 95% are faster than |
|---|---|---|---|
| in memory, exact | 1.0000 | 1.0 ms | 1.2 ms |
| pgvector, exact | 1.0000 | 17.6 ms | 22.8 ms |
| pgvector, HNSW, `ef_search=40` | 0.9995 | 2.8 ms | 3.8 ms |
| pgvector, HNSW, `ef_search=100` | 1.0000 | 3.5 ms | 4.9 ms |

- **Known limits:** vectors of random chunks served as questions, and real questions may give HNSW a lower recall. HNSW lost almost nothing here, so speed and simplicity decide, not quality. The time of exact search grows with the number of chunks: with about ten times more, or many users at once, the experiment should be repeated.

## 34. The search command shows the place of a chunk in every search

- **Date:** 2026-12-30
- **Decision:** `python -m tax_rag.retrieval "<question>"` prints one table: a row per chunk with its places in the hybrid, BM25 and vector search. Chunks that a single search had in its top results but the hybrid lost are shown below a line. The collections come from `RAG_COLLECTIONS`, and BM25 reads the same chunks from PostgreSQL.
- **Alternatives:** three separate lists; only the hybrid results.
- **Why:** the table shows at once which search found a chunk and what the fusion lost. One setting for the collections keeps one revision of each law in use.
- **Seen on five questions about the laws, not an evaluation:** the fusion can lose good results. For "п. 291.4", chunks that are only 37th and 7th in the two lists come first (1/97 + 1/67 = 0.025), above the best chunk of either search alone (1/61 = 0.016). An unrelated question about the weather also gets results, so a refusal needs its own rule.

## 35. Development and test questions come from different documents

- **Date:** 2026-12-30
- **Decision:** half of the documents of each UNLP domain, with all their questions, are used to choose settings (dev). The other half (test) is measured once at the end of the search stage. Documents are sorted by the number of questions and split pair by pair, with a hash of the name as the coin.
- **Alternatives:** split single questions; tune and report on all questions.
- **Why:** questions about one document are alike, so splitting them would show the test documents to the tuning. A hash gives the same split on every computer without a stored list, which could not be published anyway.
- **Result:** dev has 21 documents and 235 questions, test has 20 documents and 226 questions. Both domains are present in both halves in similar numbers.
- **Known limits:** all 461 questions were used earlier to check the PDF parser and chunks (decisions 23-26), so test is not completely unseen. No search setting was chosen with them. With about 230 questions, a recall of 0.80 has a 95% interval of about 0.05 on each side, so small differences prove nothing.

## 36. A right result is any chunk of the right page

- **Date:** 2026-12-30
- **Decision:** Recall@k and MRR look at the first chunk from the page named in the question file. The same metrics are also counted for the right document. Every run is measured twice: with the question only, and with the options A-F added to it.
- **Alternatives:** require the text of the correct answer inside the chunk.
- **Why:** the task names only the page, and 227 of 461 answers are worded differently from the document, so their text cannot be searched for. The document metric shows whether search confuses documents or only pages. A real user does not give options, but participants of the shared task had them.
- **Known limits:** a page usually has one or two chunks, and the found one may not contain the answer. The answer may also be on another page of the document, and this counts as an error.

## 37. The hybrid is the baseline for further experiments

- **Date:** 2026-12-30
- **Decision:** `python -m tax_rag.evals.search` measures BM25, vector and hybrid search. Each run is added to `results/search.jsonl` with the date, commit, settings, metrics, tokens and cost, but without questions, answers or file names. Vectors of the questions are saved, so repeated runs are free. Two methods are compared on the same questions, with a 95% interval from a bootstrap over documents.
- **Alternatives:** a ready evaluation library; an interval that treats every question as independent, which would look too certain, because questions about one document are alike.
- **Result:** 235 dev questions, chunks of 2,000 characters, the question without options. "Document" is recall@5 for any page of the right document.

| Search | recall@1 | recall@5 | recall@10 | recall@50 | MRR@10 | Document | Sport recall@5 | Medicine recall@5 |
|---|---|---|---|---|---|---|---|---|
| BM25 | 0.438 | 0.664 | 0.728 | 0.911 | 0.530 | 0.881 | 0.676 | 0.654 |
| vector | 0.464 | 0.766 | 0.830 | 0.953 | 0.592 | 0.970 | 0.581 | 0.915 |
| hybrid | 0.545 | 0.791 | 0.872 | 0.979 | 0.644 | 0.945 | 0.743 | 0.831 |

- **What it shows:** the hybrid is better than BM25 in recall@5 by 0.128 (interval 0.067 to 0.192). Its advantage over vector search, 0.026, may be an accident (-0.064 to 0.101). The domains disagree: BM25 is better on sport, vector search is better on medicine, where the hybrid loses to it.
- **Room to grow:** with recall@50 of 0.979, the right page is almost always among the candidates, so a reranker can help. Usually the right document is found and the page is not.
- **With options A-F in the query.** Participants of the shared task had the options, so every run is measured in both modes: with options to compare with them, and without options as for a real user.

| Search, with options | recall@1 | recall@5 | recall@10 | recall@50 | MRR@10 | Document | Sport recall@5 | Medicine recall@5 |
|---|---|---|---|---|---|---|---|---|
| BM25 | 0.562 | 0.770 | 0.834 | 0.953 | 0.656 | 0.932 | 0.733 | 0.800 |
| vector | 0.528 | 0.787 | 0.851 | 0.949 | 0.631 | 0.970 | 0.629 | 0.915 |
| hybrid | 0.630 | 0.838 | 0.894 | 0.979 | 0.721 | 0.970 | 0.733 | 0.923 |

- **Options help BM25 most,** because they often contain the words of the right page. With them, the hybrid is better than BM25 by 0.068 (0.016 to 0.125) and than vector search by 0.051 (0.010 to 0.090).
- **What the bootstrap draws:** documents, not questions. Each of 10,000 samples takes 21 of the 21 dev documents with repetition, together with all their questions, and compares the two methods on the same questions.
- **Checked:** recall@5 of BM25 and vector search was computed again by separate code, with the same values.
- **Cost:** 36,075 tokens for the dev questions in both modes, $0.0007. The run saved in `results/` was repeated from a clean commit with the saved vectors, so it shows no cost.

## 38. BM25 compares dictionary forms of words

- **Date:** 2026-12-30
- **Decision:** `pymorphy3` with its Ukrainian dictionary replaces each word with its dictionary form, in chunks and questions alike. Unknown words get the guess of the library. This replaces the choice of decision 27; the old way stays available for experiments (`words="forms"`).
- **Alternatives:** six variants were compared on 235 dev questions with a one-off script, recall@5:

| Words | BM25, question | Hybrid, question | BM25, with options | Hybrid, with options |
|---|---|---|---|---|
| as written | 0.664 | 0.791 | 0.770 | 0.838 |
| **first dictionary form, unknown words guessed** | **0.826** | **0.843** | **0.826** | **0.851** |
| first dictionary form, unknown words unchanged | 0.736 | 0.813 | 0.809 | 0.847 |
| all possible dictionary forms, unknown words unchanged | 0.732 | 0.809 | 0.800 | 0.847 |
| cut to 5 letters | 0.821 | 0.851 | 0.834 | 0.855 |
| cut to 6 letters | 0.826 | 0.847 | 0.817 | 0.847 |

- **Why the dictionary:** cutting words is as good on UNLP and needs no library, but it separates the main words of tax law: "внесок" and "внеску", "дохід" and "доходу", "група" and "групи". Their vowels change, and the dictionary joins them. This argument is based on examples; it will be measured on the tax questions.
- **Unexpected:** guessing unknown words was expected to harm names of medicines, but it helps. The guess is often no real word, yet it is the same for different forms of a name.
- **Result, all metrics:**

| Search | recall@1 | recall@3 | recall@5 | recall@10 | recall@50 | MRR@10 | Document recall@5 |
|---|---|---|---|---|---|---|---|
| BM25, question | 0.557 | 0.749 | 0.826 | 0.864 | 0.949 | 0.663 | 0.962 |
| hybrid, question | 0.617 | 0.796 | 0.843 | 0.889 | 0.983 | 0.713 | 0.975 |
| BM25, with options | 0.600 | 0.757 | 0.826 | 0.872 | 0.962 | 0.694 | 0.957 |
| hybrid, with options | 0.647 | 0.808 | 0.851 | 0.889 | 0.979 | 0.738 | 0.979 |

- **Change of recall@5 with 95% intervals:** BM25 +0.162 (0.109 to 0.221) with the question only and +0.055 (0.008 to 0.096) with options; hybrid +0.051 (0.004 to 0.110) and +0.013 (-0.015 to 0.038, may be an accident).
- **New picture:** the hybrid is now better than vector search (+0.077, 0.026 to 0.129), but its advantage over BM25 alone in recall@5 is not proven (+0.017, -0.026 to 0.059). By domain, the hybrid lost a little on sport (0.743 to 0.714) and gained on medicine (0.831 to 0.946), question only.
- **Known limits:** a form that belongs to several words gets the first one, so "спрощенці" becomes "спрощенець". Such forms are 11% of the words in the UNLP files. Search by point number in the Tax Code did not change.

## 39. Weighted fusion: 0.6 for BM25, constant 10

- **Date:** 2026-12-30
- **Decision:** `score = 0.6 / (10 + BM25 rank) + 0.4 / (10 + vector rank)`, with 50 candidates from each search. This replaces the equal weights and the constant 60 of decision 29. The setting is one for all questions; results by domain were used only to understand it.
- **Alternatives:** 165 combinations on 235 dev questions, each in both modes: 11 weights, constants 0, 5, 10, 20 and 60, and 20, 50 or 100 candidates. All 330 results are in `results/fusion_grid.csv`, made by `python -m tax_rag.evals.fusion_grid`.
- **Why this one:** recall@5 with the question only, the mode of a real user, was compared first. The best value of the grid is 0.885 (weight 0.7, constant 20, 100 candidates), but it is only one question better and has a lower MRR. The chosen setting is next to others with similar results, so it is less likely to be a lucky number. The number of candidates changes almost nothing.
- **Result on dev:**

| Search | recall@1 | recall@3 | recall@5 | recall@10 | recall@50 | MRR@10 | Sport recall@5 | Medicine recall@5 |
|---|---|---|---|---|---|---|---|---|
| equal weights, question | 0.617 | 0.796 | 0.843 | 0.889 | 0.983 | 0.713 | 0.714 | 0.946 |
| **weighted, question** | 0.609 | 0.830 | **0.881** | 0.898 | 0.979 | 0.719 | 0.800 | 0.946 |
| equal weights, with options | 0.647 | 0.808 | 0.851 | 0.889 | 0.979 | 0.738 | 0.752 | 0.931 |
| **weighted, with options** | 0.647 | 0.821 | **0.860** | 0.919 | 0.979 | 0.743 | 0.762 | 0.938 |

- **Change of recall@5 with 95% intervals:** +0.038 (0.008 to 0.069) with the question only, +0.009 (-0.011 to 0.028, may be an accident) with options. Now the hybrid is better than BM25 alone with the question only: +0.055 (0.030 to 0.082).
- **The gain is probably smaller than it looks,** because the best of many settings was chosen on the same questions. When the setting was chosen on a random half of the dev documents and checked on the other half, 200 times, the average gain was 0.022, positive in 90% of the trials. The test questions will give an honest number.
- **Known limits:** recall@1 did not improve. The best weight for tax law may be different.

## 40. Section headings are not added to PDF chunks

- **Date:** 2026-12-30
- **Decision:** keep the PDF chunks as they are.
- **Alternatives:** find section headings and add them to the context of each chunk.
- **Why:** the 37 dev questions that the hybrid with equal weights did not answer in the top 5 were read one by one. 30 are about sport and 7 about medicine. In 31 of them the right document was found, but another page came first; 17 of these are the page next to the right one. A word of the question that the right page lacks was found in an earlier short line or heading for only 6 of the 37, and in about half of them by chance. Headings would need a new parser rule and new vectors for a few questions at most.
- **Titles were checked too:** every chunk names its document in the context. In 62 chunks of one document the title is 304 characters long and is shortened to the limit, but the name of the medicine is kept. No page is lost because of a missing title.
- **What the errors look like:** sport rules are long (up to 100 pages and more) and repeat the same words on many pages, so the right page is hard to tell from its neighbours. A reranker reads the question and the chunk together and may help here. In a few cases another page may answer the question as well, but the task counts only one.

## 41. Chunks of 1,000 characters for UNLP

- **Date:** 2026-12-30
- **Decision:** the final UNLP run uses chunks of 1,000 characters with an overlap of 100. The laws stay at 2,000 until the tax questions show which size is better for them.
- **Alternatives:** 500 with 50, 2,000 with 200 and 3,000 with 300.
- **How it was measured:** `python -m tax_rag.evals.chunk_sizes`, 235 dev questions, hybrid with the settings of decision 39. The found chunks are taken in order while their total size, context included, stays within a budget (decision 17). "Page" needs a chunk of the right page. "Answer" also needs the correct answer in its text, and uses the 100 questions whose answer is on the page word for word.

| Chunk size | Query | Page, 2,000 chars | Page, 4,000 | Page, 8,000 | Page, 16,000 | Answer, 8,000 |
|---|---|---|---|---|---|---|
| 500 | question | 0.830 | 0.894 | 0.936 | 0.957 | 0.910 |
| **1,000** | question | 0.770 | 0.872 | 0.902 | 0.953 | **0.980** |
| 2,000 | question | 0.613 | 0.774 | 0.881 | 0.898 | 0.960 |
| 3,000 | question | 0.336 | 0.664 | 0.817 | 0.889 | 0.890 |
| 500 | with options | 0.868 | 0.902 | 0.945 | 0.966 | 0.990 |
| **1,000** | with options | 0.804 | 0.860 | 0.923 | 0.949 | 0.970 |
| 2,000 | with options | 0.651 | 0.787 | 0.860 | 0.923 | 0.930 |
| 3,000 | with options | 0.366 | 0.702 | 0.826 | 0.894 | 0.910 |

- **Change at 8,000 characters from 2,000 to 1,000, with 95% intervals:** page +0.021 (-0.009 to 0.055, may be an accident) with the question only and +0.064 (0.028 to 0.107) with options; answer +0.020 (0.000 to 0.049) and +0.040 (0.009 to 0.078). The size of 3,000 is worse than 1,000 in all four comparisons. BM25 and vector search alone show the same order of sizes; all numbers are in `results/chunk_sizes.jsonl`.
- **Why not 500:** it was tested after the other sizes, with a rule written before the numbers were seen: it replaces 1,000 only if it finds the page more often in both modes and at least one of the changes is proven. It finds the page more often (+0.034 and +0.021), but neither change is proven (-0.011 to 0.073 and -0.004 to 0.040). With the question only, it loses the answer more often than 1,000: 0.910 against 0.980 (interval of the loss 0.010 to 0.143). The right page is found, but the answer is in another piece of it.
- **Why smaller than 2,000 is better here:** the budget holds about 11 chunks of 1,000 but only 6 of 2,000, so more different places of the documents reach the model. The vector of a small chunk also describes one topic. At a fixed k of 5, the sizes look equal (0.877, 0.881 and 0.868), which shows why decision 17 was needed.
- **Known limits:** sizes between 500 and 1,000 were not tested. The questions are short and about one fact; a tax answer may need a whole point with its conditions, and small chunks would cut it. The fusion settings were chosen on chunks of 2,000, which could only favour that size.
- **Cost:** 1,000 and 3,000 took 1,874,153 tokens, $0.0375; 500 took 1,391,351 at most, $0.0278. Texts that are the same in several sizes were paid for once.

## 42. Result of the search stage on test

- **Date:** 2026-12-30
- **Decision:** the search for UNLP is the hybrid with dictionary forms, weights 0.6 / 0.4, constant 10 and chunks of 1,000 characters. All settings were fixed in commit `075c3a7`, then test was measured once with `python -m tax_rag.evals.final --split test`. Nothing is changed after it.
- **Result:** the right page is in the first 8,000 characters for 0.938 of the test questions and 0.951 with options (dev: 0.902 and 0.923). The simplest search, BM25 with words as written, gives 0.765 and 0.841. The gain is +0.173 (95% interval 0.116 to 0.229) and +0.111 (0.071 to 0.159). The full table is in `results/README.md`.
- **What each change gave on test, question only / with options:**

| Change | Question only | With options |
|---|---|---|
| BM25 -> hybrid with equal weights | +0.097 (0.035 to 0.162) | +0.058 (0.014 to 0.110) |
| dictionary forms | +0.031 (0.000 to 0.064) | +0.022 (-0.004 to 0.050) |
| weights and constant | +0.013 (0.000 to 0.027) | +0.022 (0.007 to 0.040) |
| chunks of 1,000 | +0.031 (0.011 to 0.052) | +0.009 (-0.017 to 0.032) |

- **What this proves:** the whole way is a clear gain in both modes. Each of the last three changes helps in both modes, but is proven in one mode at most. The hybrid is better than BM25 alone (+0.049 in both modes, both proven). It is not proven to be better than vector search alone: +0.035 (-0.005 to 0.073) and +0.009 (-0.025 to 0.047).
- **Test is higher than dev,** so there is no sign that the settings fit only the dev questions. The simplest search is also higher on test, so its documents are probably easier.
- **Recall@5 fell with the last change,** from 0.898 to 0.872 with the question only, because five small chunks hold less text. The final choice follows the rule of decision 17.
- **Check:** the two main test numbers were computed again by a separate script and are the same.
- **Known limits:** see decision 35: the test questions were seen when the parser was checked. The code of the final run was not committed yet when it ran, so the saved commit shows the settings, not the file `final.py`.
- **Cost:** 34,294 tokens for the test questions, $0.0007.

## 43. A reranker model only gives scores

- **Date:** 2026-12-30
- **Decision:** a reranker is a `PairScorer`: it gets a question and texts and returns one number per text. `RerankingRetriever` asks the search for 50 candidates, orders them by these numbers and returns the best `k`. It is a `Retriever` itself. `RAG_RERANKER=none` means no model, and the results of the search are not changed.
- **Alternatives:** the ready reranker classes of LangChain; an interface where each model returns an ordered list.
- **Why:** a local model, an API and scores saved in a file can replace each other, and the order, equal scores and broken scores are handled in one tested place. Ready classes would hide the part that we compare.
- **The model reads the context together with the text,** because a point often makes sense only with the name of its article or document.
- **Room for improvement on dev:** a perfect reranker, made from the right answers, shows the limit. The numbers are for the final search of decision 42.

| Order of candidates | Recall@1, question | Page at 8,000 chars, question | Recall@1, with options | Page at 8,000 chars, with options |
|---|---|---|---|---|
| search without a reranker | 0.609 | 0.902 | 0.694 | 0.923 |
| perfect, 20 candidates | 0.957 | 0.957 | 0.949 | 0.949 |
| perfect, 50 candidates | 0.974 | 0.974 | 0.974 | 0.974 |

- **Plan for the model:** its libraries will be an optional group of dependencies. The speed on the CPU of this computer is measured first; Kaggle is discussed only if the full run takes more than a few hours.

## 44. Two local rerankers are candidates, measured on the CPU first

- **Date:** 2026-12-30
- **Status:** the speed of both is measured. No model is chosen, because quality is not known yet.
- **Candidates:** `Alibaba-NLP/gte-multilingual-reranker-base` (306M parameters, 0.6 GB) and `BAAI/bge-reranker-v2-m3` (568M, 2.3 GB). Both have the Apache 2.0 license and accept about 8,000 tokens.
- **Left out:** `jina-reranker-v2-base-multilingual` has a non-commercial license. `mmarco-mMiniLMv2-L12` has room for only 514 tokens. `Qwen3-Reranker-0.6B` and `mxbai-rerank-base-v2` are decoder models, which are harder to use; they are kept in reserve.
- **Fixed versions (Hugging Face commits):** gte `9ba3cad4568fc0c9299265c963d1eb11df23840d`, bge `953dc6f6f85a1b2dbfca4c34a2796e7dde08d41e`.
- **No code from the model page is run:** gte needs `trust_remote_code` only with `transformers` older than 5.18. We have 5.27.1, and the model was loaded with `trust_remote_code=False`. The version is fixed anyway, so that results can be repeated.
- **Libraries:** `sentence-transformers` (with `torch`) is the optional group `rerank`: `uv sync --extra rerank`. The rest of the project works without it.
- **Input length:** 1,024 tokens, set explicitly. The largest pair of dev has 603 tokens and the largest chunk of the laws 853, so nothing is cut. The usual 512 from the model pages would cut about 0.1% of the pairs with options.
- **20 candidates first:** 235 questions in two modes make 9,400 pairs. 50 candidates are measured only if 20 are clearly worse with a real model.
- **Speed on the CPU** (Ryzen 7 260, 8 threads, 12 random questions with 20 real chunks each). The rows with free memory are the ones to compare:

| Model | Number format | Other programs | Seconds per question | Full run, 9,400 pairs |
|---|---|---|---|---|
| gte | bfloat16 | closed, 6.4 GB free | 2.6 | **20 min** |
| bge | bfloat16 | closed, 6.4 GB free | 6.1 | **47 min** (46 to 48) |
| bge | float32 | closed | 11.8 (7 questions) | 95 min (93 to 97) |
| gte | bfloat16 | Chrome and PyCharm open | 3.4 | 27 min (26 to 28) |
| gte | float32 | Chrome and PyCharm open | 6.3 | 49 min |

- **bfloat16 will be used for both:** it takes half of the memory, is about twice as fast and gave the same first place as float32 for all questions checked (12 for gte, 7 for bge). The largest difference of a score was 0.06.
- **Kaggle is not needed:** both full runs take about 67 minutes together. The estimate comes from about a minute of work, so a long run may be slower when the processor gets hot.

## 45. Scores of a local reranker are saved in a file

- **Date:** 2026-12-31
- **Decision:** `python -m tax_rag.evals.rerank_scores` lets a model read the candidates once and saves its scores in `data/rerank/`, one file per model and version. Comparisons then use the file (`SavedScores`), not the model. The model is named in `RAG_RERANKER` as `local:<model>@<revision>`; the revision is required.
- **Alternatives:** run the model again in each experiment.
- **Why:** one run takes from 15 to 40 minutes on this computer, and there will be several comparisons. A line is written after each query, so a stopped run continues from the same place. The file has hashes instead of texts, but it comes from UNLP data, so it is not committed.
- **Result:** gte and bge scored all 9,400 dev pairs (235 questions, two modes, 20 candidates), none is missing. It took 16 minutes for gte (2.0 s per query) and 37 for bge (4.8 s), less than the estimate of 20 and 47.
- **Check:** for one query the saved scores were compared with a plain calculation, one pair at a time: the difference is at most 0.016 and the first five places are the same.
- **Known limits:** bfloat16 rounds the scores, so some of them are equal, and then the order of the search decides. The first place is shared in 1.3% of the queries for gte and 0.4% for bge. For gte, the first two scores differ by less than 0.06, the largest rounding error seen, in 11% of the queries, so small differences in recall@1 should not be trusted.
- **Quality** is compared in decision 46.

## 46. bge with 20 candidates is the best reranker on dev

- **Date:** 2026-12-31
- **Status:** chosen on dev, confirmed on test in decision 49.
- **Setup:** the final search of decision 42 finds 50 chunks, the model orders the first 20, and the others follow in the old order. 235 dev questions, 21 documents. `python -m tax_rag.evals.rerankers`, all numbers in `results/rerankers.jsonl`.

| Reranker | Candidates | Recall@1 | Recall@5 | MRR@10 | Page at 8,000 chars | Answer at 8,000 chars |
|---|---|---|---|---|---|---|
| *question only* | | | | | | |
| none | - | 0.609 | 0.877 | 0.721 | 0.902 | 0.980 |
| gte | 20 | 0.706 | 0.906 | 0.796 | 0.928 | 0.980 |
| **bge** | **20** | **0.779** | **0.902** | **0.839** | **0.936** | **0.980** |
| gte | 10 | 0.698 | 0.889 | 0.784 | 0.911 | 0.980 |
| bge | 10 | 0.766 | 0.885 | 0.821 | 0.911 | 0.980 |
| *with options* | | | | | | |
| none | - | 0.694 | 0.860 | 0.774 | 0.923 | 0.970 |
| gte | 20 | 0.715 | 0.932 | 0.799 | 0.940 | 0.990 |
| **bge** | **20** | **0.817** | **0.923** | **0.864** | **0.945** | **0.990** |
| gte | 10 | 0.719 | 0.923 | 0.804 | 0.928 | 0.970 |
| bge | 10 | 0.791 | 0.915 | 0.845 | 0.928 | 0.970 |

- **Rule, set before the comparison:** a reranker stays only if MRR or page recall is better in both modes and the gain is proven in at least one, which means that the 95% interval over documents does not contain 0.

| Change, 20 candidates | MRR@10, question | MRR@10, with options | Page at 8,000 chars, question | Page at 8,000 chars, with options |
|---|---|---|---|---|
| none -> gte | +0.075 (+0.035 to +0.115) | +0.025 (-0.027 to +0.075) | +0.025 (+0.008 to +0.047) | +0.017 (0.000 to +0.035) |
| none -> bge | +0.118 (+0.079 to +0.154) | +0.090 (+0.047 to +0.129) | +0.034 (+0.005 to +0.064) | +0.021 (+0.008 to +0.036) |
| gte -> bge | +0.043 (+0.022 to +0.064) | +0.065 (+0.035 to +0.092) | +0.009 (-0.009 to +0.029) | +0.004 (0.000 to +0.013) |

- **Why bge:** both models pass the rule, but only bge is proven in both modes, and its MRR is proven better than that of gte. For page recall the two are not proven different.
- **It also makes mistakes:** with bge the right page moved to first place for 48 questions and lost it for 8 (with options 41 and 12). With gte the numbers are 41 and 18 (29 and 24).
- **50 candidates are not measured.** The right page is between places 21 and 50 for only 4 of 235 questions (6 with options), so page recall could grow by at most 0.017 (0.026), and the model would work 2.5 times longer. For another 6 questions the page is not among 50 at all.
- **10 candidates** are twice as fast, but bge loses 0.018-0.019 of MRR and 0.017-0.025 of page recall. bge with 10 candidates should take about as long as gte with 20 (2.4 and 2.0 s, an estimate) and has a higher MRR, which is proven only with options (question +0.024, -0.004 to +0.053; with options +0.046, +0.011 to +0.079). This pair was compared separately and is not in the results file.
- **Price of the choice:** about 5 seconds per question on this CPU. That is too slow for a pleasant demo, so the place where the model runs must be decided before stage 11.
- **Check:** recall@1, MRR and page recall were calculated again by separate code from the saved scores, with the same values.
- **Known limits:** the best model was picked on dev, so its result there is slightly optimistic. The questions are about sport rules and medicines, not about taxes.

## 47. No direct lookup of points named in a question, while bge is used

- **Date:** 2026-12-31
- **Question:** if someone asks about "п. 291.4", is ranking enough, or must the point be fetched by its number? The plan was to add the lookup only if fusion and the reranker do not put the point first.
- **Decision:** no direct lookup now. bge put a chunk of the named point, subpoint or article first in all 42 questions checked.
- **BM25 alone, all numbers of the Tax Code.** Generated questions like "Що передбачає п. 291.4 ПКУ?"; the share with a right chunk among the first k:

| What is named | Questions | First | In 5 | In 10 | In 20 |
|---|---|---|---|---|---|
| point ("п. 291.4") | 1,722 | 0.949 | 0.996 | 0.998 | 0.998 |
| subpoint ("пп. 291.4.2") | 2,075 | 0.313 | 0.615 | 0.966 | 0.990 |
| article ("ст. 291") | 302 | 0.762 | 0.911 | 0.957 | 0.974 |
| point of section XX ("п. 25 підрозділу 10 розділу XX") | 453 | 0.631 | 0.890 | 0.943 | 0.978 |

- **bge over the first 10 of BM25:**

| Questions | Number | First with BM25 | First with bge |
|---|---|---|---|
| written by hand, a topic and a point of articles 291-299 | 10 | 7 | 10 |
| generated, random points | 14 | 14 | 14 |
| generated, points and subpoints that BM25 does not put first | 10 | 0 | 10 |
| generated, points of subsection 10 of section XX | 5 | 3 | 5 |
| generated, articles that BM25 does not put first | 3 | 0 | 3 |

- **Why not add it anyway:** a lookup needs rules for ambiguous numbers ("п. 25" exists in many places, the Social Contribution Law has its own numbering) and for points of up to 189 chunks. None of the 461 UNLP questions and none of the 5 sample questions of ZIR name a point.
- **Known limits:** the candidates came from BM25, not from the hybrid, because vectors of new questions cost money and were not needed for a first answer. For one question ("ст. 1") no right chunk was among the 10, so one was added by hand; that checks the model, not the search. Only the first right chunk was checked: a long point has several, and all of them are among the first 5 of BM25 for 93% of points.
- **When to return to it:** if the final system runs without a reranker, or if tax questions that name a point fail at stage 9.

## 48. Errors of the search with bge on dev

- **Date:** 2026-12-31
- **What was checked:** the dev questions where the first chunk is not from the right page: 52 of 235 (43 with options). The 23 worst ones without options (right page after place 5 or outside 8,000 characters) were also read by hand.

| The first chunk is from | Question | With options |
|---|---|---|
| the right page | 183 | 192 |
| the next or the previous page | 27 | 23 |
| another page of the right document | 24 | 20 |
| another document | 1 | 0 |

- **The document is almost never the problem:** it is right for 234 of 235 questions, and for all of them with options.
- **Half of the errors are one page away.** If a neighbouring page counted as right, page recall at 8,000 characters would be 0.987 instead of 0.936 (with options 0.996 instead of 0.945). This is only a description of the errors, not a result: the neighbouring page does not always contain the answer.
- **Seen by hand:**
  - a list or a section continues on the next page, and its beginning, which names the topic, is on the page before;
  - some labels look debatable: the correct answer is written word for word in the first chunk, but the label names the neighbouring page. For 8 of the 52 errors the first chunk contains the text of the answer, though for short answers this can be a coincidence;
  - general questions fit many places of a document, for example questions about requirements for participants;
  - different parts of one document have similar rules, for example for different variants of one sport.
- **What follows:** nothing is changed in the search now. The idea with the best basis is to give the generator the neighbours of a found chunk; it belongs to stage 8 and is in the open questions. In the metric of the task a neighbouring page loses only 1/n_pages of the page score.

## 49. bge is kept: result of the reranking stage on test

- **Date:** 2026-12-31
- **Decision:** the final search is the hybrid of decision 42 followed by `BAAI/bge-reranker-v2-m3` over the first 20 chunks. The model and the number of candidates were fixed on dev (decision 46) before test was scored, and only this variant was measured on test.
- **Result on test** (226 questions, 20 documents), with 95% intervals of the change over documents:

| Metric | None, question | bge, question | Change | None, with options | bge, with options | Change |
|---|---|---|---|---|---|---|
| Recall@1 | 0.673 | 0.814 | +0.142 (+0.083 to +0.193) | 0.717 | 0.850 | +0.133 (+0.076 to +0.192) |
| Recall@5 | 0.872 | 0.947 | | 0.925 | 0.960 | |
| MRR@10 | 0.765 | 0.874 | +0.109 (+0.070 to +0.150) | 0.808 | 0.899 | +0.091 (+0.056 to +0.128) |
| Page at 8,000 chars | 0.938 | 0.965 | +0.026 (+0.004 to +0.056) | 0.951 | 0.969 | +0.018 (+0.004 to +0.034) |
| Answer at 8,000 chars (119 questions) | 0.958 | 0.983 | +0.025 (0.000 to +0.056) | 0.983 | 1.000 | +0.017 (0.000 to +0.043) |

- **The gain is like the one on dev** (MRR +0.118 and +0.090), so the choice was not an accident of the dev questions. The change of the answer metric is not proven.
- **Mistakes:** the right page moved to first place for 42 questions and lost it for 10 (with options 40 and 10).
- **By domain, question only:** all of the gain in page recall is in domain 2 (0.947 -> 0.993); domain 1 stays at 0.925. With options both grow a little.
- **Check:** recall@1, MRR and page recall were calculated again by separate code with the same values. The rows without a reranker repeat the numbers of decision 42.
- **Known limits:** this is the second look at test: the hybrid was measured on it in decision 42. No setting was changed after either look. The questions are not about taxes, so the reranker must be checked again at stage 9.
- **The default stays `RAG_RERANKER=none`,** because the model needs the optional group `rerank` and about 5 seconds per question on the CPU. Evaluation runs name the model explicitly. Where it runs in the demo is decided before stage 11.
- **The default number of candidates** in `RerankingRetriever` is now 20 instead of 50, as measured.

## 50. Plan of the generation stage: answer format, models, budget

- **Date:** 2027-01-01
- **Status:** agreed, nothing is measured yet.
- **The new revision of the Tax Code comes first,** because the assistant must cite the law in force. The old revision is kept.
- **Structured answer:** the model returns the answer, a list of citations (number of the chunk and a word for word quote) and a mark "no answer in the documents". Code checks each quote against the text of the chunk; an answer without a valid citation becomes a refusal.
  - Alternative: plain text with marks like [1]. It is easier to stream to the chat, but harder to check.
- **Full UNLP runs use an open model on a free Google Colab GPU (T4, 16 GB),** not the API and not Kaggle.
  - Why: it is free, and the task allowed only open models, so the comparison with the participants is fairer.
  - Answers are saved to Google Drive after each portion of questions, and a new session continues from the same place. A free session lasts at most 12 hours, and neither a GPU nor the time is guaranteed.
  - UNLP data stay on a private Google Drive and never get into git.
- **The API gets only 30 UNLP dev questions:** `gpt-5.4-mini` against `gpt-6-luna`, and 8,000 against 4,000 characters of context.
  - Why not `gpt-5.4-nano`: it is shut down on 2027-04-01, so the result could not be repeated later. `gpt-6-luna` is its replacement and costs half as much ($0.10 / $0.50 per million tokens against $0.20 / $1.25).
  - `gpt-6-luna` thinks before answering by default (effort "medium"), `gpt-5.4-mini` does not. The effort must be set explicitly, otherwise the comparison is unfair and the cost is higher than planned.
- **The judge of faithfulness reads about 50 answers,** not all of them.
- **Batch API** (half the price) is for full runs through the API. There are none at this stage any more, so its module is written when stage 9 needs it.
- **Cost limit in code:** each paid run writes its tokens and cost to one file, and a run stops before the total reaches a limit.
- **Expected cost:** about $0.75 for this stage: tax questions $0.31, UNLP $0.24, judge $0.20. For the whole project $2.1-2.4. The numbers of tokens are estimates until the first real answers.

## 51. Candidates for the local generator

- **Date:** 2027-01-01
- **Status:** three candidates, none has been run yet.

| Model | Size of the 4-bit file | License | Ukrainian |
|---|---|---|---|
| `INSAIT-Institute/MamayLM-Gemma-3-12B-IT-v2.0-GGUF` (Q4_K_M) | 7.3 GB | Gemma Terms of Use | made for Ukrainian |
| `google/gemma-4-12B-it-qat-q4_0-gguf` | 7.0 GB | Apache 2.0 | general multilingual model; trained with 4-bit use in mind |
| `Qwen/Qwen3.5-9B` (Q4_K_M made by `unsloth`) | 5.7 GB | Apache 2.0 | general multilingual model, 201 languages declared |

- **In reserve:** `lapa-llm/lapa-v0.1.2-instruct-GGUF` (12B, 7.3 GB, Gemma license), also made for Ukrainian.
- **Library:** `llama.cpp` with GGUF files for all three. T4 has no bfloat16, and Gemma 3 is known to be unstable in float16: numbers inside the model grow over the limit of the format. The second place of the task ran MamayLM 12B v1.0 in 4 bits with `llama.cpp` on one GPU. This must be checked on our side with a few questions first.
- **How one is chosen:** all three run on dev, which is free. Only the winner runs on test, once.
- **Published results** (private leaderboard of the task): 0.9598 first place, 0.9420 second, 0.9411 third, 0.8095 tenth. The first place used Qwen3-32B in 4 bits, a much larger model, and two T4 cards.
- **Our score cannot be compared with them directly:** the hidden test has about 2,100 questions and a third, military domain. We have only the 461 open questions. The Kaggle leaderboard is open for further submissions, so an exact comparison is possible later.
- **Source:** the papers of the task, [overview](https://aclanthology.org/2026.unlp-1.22/), [first place](https://aclanthology.org/2026.unlp-1.20/), [second place](https://arxiv.org/abs/2604.22095).

## 52. Code checks every quote, and the path comes from the chunk

- **Date:** 2027-01-01
- **Decision:** the model returns quotes, each with the number of its source, then the mark `has_answer`, then the answer. The code looks for each quote in the text of that source. What is not found is dropped together with its mark [n] in the answer. If nothing is left, the user gets a refusal.
- **Alternatives:** trust the model; ask a second model to check. The first finds no invented quotes, the second costs money and can be wrong too.
- **What may differ in a quote:** spaces, letter case, and the kind of quotation marks, apostrophes and dashes. A changed word or number, or words left out, mean that the quote is not valid. A quote needs at least three words. The user always sees the wording of the document, not the copy of the model.
- **Only `text` may be quoted,** not the context, because the context repeats words from another place of the law.
- **The path, the date and the link are taken from the chunk,** so the model cannot invent them in a citation. It can still name a wrong point inside the text of the answer; this is measured later.
- **Two kinds of refusal are kept apart:** the model found no answer, or it answered without a valid quote. The second kind is a fault of the model.
- **Quotes come before the answer in the format,** so the model looks for evidence first. This is a common practice; it was not measured here.
- **The prompt is in Ukrainian,** because it uses names of levels of the law and will also be given to Ukrainian local models. The instructions are always the same and come first, the question is last, so a repeated beginning can be cheaper.
- **Check on both laws:** one random piece of each of the 4,124 chunks, with other spaces, quotation marks, dashes and letter case, was found every time. In 1,449 of them one digit was changed, and all but one were rejected. In that one case the chunk really has the same sentence with the other number.
- **Known limits:** a real quote does not prove that the answer follows from it. That is the work of the judge of faithfulness. Nothing was sent to a model yet.
- **Size of a prompt:** 404 tokens of instructions and about 2,800 for 7,700 characters of sources (one example, tokenizer `o200k_base`), a little less than in the cost estimate.

## 53. Parts of articles are called "ч.", not "п."

- **Date:** 2027-01-01
- **Decision:** a number without a dot right under an article is a part: "Ст. 4 › ч. 1 › п. 4". Lawyers cite the Social Contribution Law in this way. Points of the Tax Code repeat the number of the article ("291.4") and stay "п.". Sections without articles, such as final provisions, keep points.
- **Alternatives:** a setting for each law; changing the label only when a citation is shown. With the second one the model and the search would see another name than the user.
- **Effect:** labels change in 148 of 202 chunks of the Social Contribution Law and in 3 of 3,922 chunks of the Tax Code (article 346-1, which has plain numbers too). Texts and ids stay the same.
- **Not applied to the data yet:** the chunks and vectors are made again together with the new revision of the Tax Code (step 1).

## 54. Sentences without a proof are counted

- **Date:** 2027-01-01
- **Problem:** when a quote is not valid, its mark is removed, but the sentence stays in the answer and may be invented.
- **Decision:** each sentence of an answer gets a status: `proven` (at least one of its marks has a valid quote), `failed` (it has marks, but no valid quote) or `unmarked` (no source is named). The metric is the share of sentences that are not proven, with both parts shown separately, and the share of answers that have such a sentence. Refusals are not counted.

      unproven sentences = (failed + unmarked) / all sentences

- **Why `unmarked` is counted too:** a statement without any source is as dangerous as one with an invented quote.
- **What the user sees:** the sentence stays, with the mark "(не підтверджено)".
  - Alternatives: remove the sentence; refuse the whole answer; ask the model once more; a format where each statement has its own quotes.
  - Why: removing is dangerous in law. If the lost sentence is an exception ("крім платників ПДВ"), the rest becomes wrong and still looks proven. One repeated request will be added only if the metric shows that it is needed.
- **Check:** the splitting was read by eye on five answers of ZIR with many references such as "п. 296.3 ст. 296 ПКУ"; no sentence was cut inside.
- **Known limits:** `proven` means that a real quote stands behind the sentence, not that the sentence follows from it. The number is a little too high for honest phrases such as "the sources do not say this" and for introductions of lists, which need no source.

## 55. Every paid request is written down and checked against a limit

- **Date:** 2027-01-01
- **Decision:** `results/costs.jsonl` gets one line for each paid request, at once. Before a request its largest possible cost is added to everything spent so far; if the sum is over `RAG_BUDGET`, nothing is sent. A run can also have its own limit (`--max-cost`). `python -m tax_rag.costs` shows the total.
- **Limit:** $2.50 for the whole project, a little above the estimate of $2.1-2.4. It can be changed in `.env`. Without `RAG_BUDGET` no paid run starts.
- **Alternatives:** count the money after a run; rely only on the limit in the account of the provider. The first notices a mistake too late, the second stops all projects of the account.
- **Why the largest cost and not the expected one:** several requests are on the way at the same time, and the length of an answer is not known before it comes.
- **Money spent earlier** ($0.1444, decisions 30, 35, 41 and 42) is the first line of the file.
- **Prices are settings** (`RAG_LLM_PRICES`), because model names must not be in the code.
- **Known limits:** the search command (`python -m tax_rag.retrieval`) is not counted: one question costs less than $0.000001. A request lost by the network may be charged by the provider and is not seen here, so the total must be compared with the account from time to time.

## 56. One set of prompts for the API and for the local model

- **Date:** 2027-01-01
- **Status:** the code is ready and was tried with a fake server. No real model has answered yet, and the notebook has not been run in Colab.
- **Three steps:** `unlp_tasks` does the search and writes ready prompts to a file, `unlp_answers` sends them to a model and saves raw answers, `unlp_scores` counts the metrics. Only the second step runs in Colab.
- **Why:** Colab needs no documents, vectors or database, both kinds of models get exactly the same text, and a new metric does not need new answers. The file with prompts has no right answers, so they cannot leak to a model.
- **Server:** the ready CUDA build of `llama.cpp` (version b13880) has the same interface as the API, so the same code talks to both.
- **Format:** the model returns quotes and one letter. It must always choose, because the task gives no points for a refusal.
- **Predicted page:** the page of the first valid quote, or of the best chunk if no quote is valid. The score for always taking the best chunk is shown next to it, to see whether the quotes help.
- **A cut answer is saved and counted as unreadable.** The library raised an error in this case, and the cost of the paid answer was lost; this was found with the fake server.
- **The sample of 30 questions** has the same share of domains as dev, is chosen by a hash of the id and never changes. With 30 questions one answer is 3.3 points of accuracy, so only large differences can be trusted.
- **Two search modes:** the API gets the query with options, as agreed; the local model, which is free, gets both modes. The prompt always has the options.

## 57. Two API models on 30 UNLP questions: no difference that can be trusted

- **Date:** 2027-01-01
- **Setting:** the fixed sample of 30 dev questions, query with options, bge reranker, both models without thinking.

| Model | Context, characters | Metric | Right letter | Page | Valid quotes | Cost |
|---|---|---|---|---|---|---|
| gpt-5.4-mini | 8,000 | 0.994 | 30 of 30 | 0.976 | 0.968 | $0.0857 |
| gpt-5.4-mini | 4,000 | 0.977 | 29 of 30 | 0.976 | 0.906 | $0.0545 |
| gpt-6-luna | 8,000 | 0.994 | 30 of 30 | 0.975 | 1.000 | $0.0116 |
| gpt-6-luna | 4,000 | 0.994 | 30 of 30 | 0.975 | 1.000 | $0.0070 |

- **What it shows:** one different answer is not a difference between models. The questions are too easy to choose a model with them. `gpt-6-luna` is not worse here and costs 7-8 times less.
- **Context stays at 8,000 characters.** The right page is in the prompt for 29 of 30 questions, and with 4,000 for 26 of 30. The only wrong answer was given without the right page.
- **Quotes improve the page:** 0.976 against 0.939 when the best chunk is always taken.
- **Quotes that were refused** (4 of 120 answers, all of gpt-5.4-mini): in two the model silently corrected a misprint of the document, in one the number of the source was wrong, in one the model completed a sentence that is cut at the edge of a chunk. The check worked as planned (D52).
- **Be careful with the number 1.000:**
  - 30 questions are few: with 30 right answers of 30 the real accuracy may still be as low as 0.88 (95% interval).
  - In 16 of 30 questions the right option is the longest one, while chance gives 5. A model can guess a part of the answers without documents. gpt-6-luna was right once without the page and without a quote.
  - It is dev, which was used to choose the search, and not the hidden test of the task. The scores of the participants cannot be compared with it.
- **Next:** the model for the tax assistant is chosen on the trial tax questions, where refusals matter too.

## 58. MamayLM on all dev questions: 0.964

- **Date:** 2027-01-01
- **Setting:** MamayLM-Gemma-3-12B v2.0, 4 bits (Q4_K_M), `llama.cpp` on the free T4 GPU of Colab, 235 dev questions, 8,000 characters of context after the bge reranker. About 85 minutes, free of charge.

| Query | Metric | Right letter | Document | Page | Page of the best chunk | Valid quotes |
|---|---|---|---|---|---|---|
| question | 0.964 | 0.953 | 0.992 | 0.957 | 0.950 | 0.792 |
| question + options | 0.958 | 0.949 | 0.983 | 0.949 | 0.965 | 0.777 |

- **The two modes are equal within the precision:** 224 and 223 right letters of 235.
- **Most errors are made by the model, not by the search.** With the question only, 10 of 11 errors had the right page in the prompt; the last answer was cut at 800 tokens.
- **Quotes are its weak side.** Of 337 quotes in the first mode 267 are valid, 43 have changed text, 25 have the number of another source, and 2 differ only in a line break before a hyphen. The API models had 97-100% on 30 questions.
- **The page from a quote is not always better:** with options the best chunk alone gives 0.965 against 0.949. The rule stays until all three models are measured.
- **Limits:** dev was used to choose the search. In 43% of the questions the right option is the longest one, so some answers can be guessed. The scores of the participants are on other questions.
- **Next:** Gemma 4 12B and Qwen3.5 9B on the same prompts, then the best one on test, once.

## Open questions

- **How much do UNLP answers depend on the documents?** Ask the local model the same questions without sources (free, in Colab). The difference shows what the search really gives (D57).
- **A right quote with a wrong source number** is refused now. The code could look for it in the other sources. Decide after the trial tax questions (D57).

- **Tax questions from ZIR (tax question stage).** The site returns 403 to scripts, so pages are saved by hand and only local files are parsed. The format of manually saved pages is not checked yet.
- **Neighbours of a found chunk (generation stage).** Half of the search errors on dev are one page away (decision 48). Check whether adding the chunks before and after a found one helps the answer more than the same number of characters of further results.
- **Everyday words (tax question stage).** Neither search connects "ФОП на спрощенці" with the simplified tax system: the top 5 of both has only excise rules and other sections. Consider rewriting a question into the words of the law.
- **Chunk size for the laws (tax question stage).** UNLP prefers 1,000 characters, but the laws use 2,000. Compare both sizes on the tax questions; the new vectors for both laws cost about $0.06.
