from tax_rag.evals.fusion_grid import try_all
from tax_rag.evals.unlp import UnlpQuestion


def test_weight_decides_which_search_is_trusted():
    question = UnlpQuestion(
        question_id="0", domain="d", text="?", options={}, answer="A", doc_id="x", page=1, n_pages=1
    )
    # BM25 has the right chunk first, vector search does not have it at all.
    rows = list(try_all([question], [(["right"], ["wrong"])], [{"right"}]))
    assert len(rows) == 3 * 5 * 11
    recall = {row["bm25_weight"]: row["recall@1"] for row in rows if row["rrf_k"] == 10}
    assert (recall[0.0], recall[0.4], recall[0.6], recall[1.0]) == (0, 0, 1, 1)
