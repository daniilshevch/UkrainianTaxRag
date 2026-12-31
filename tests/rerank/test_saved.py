import json

import pytest

from tax_rag.rerank.saved import SavedScores


class FakeModel:
    def __init__(self) -> None:
        self.asked: list[tuple[str, list[str]]] = []

    def score(self, query, texts):
        self.asked.append((query, list(texts)))
        return [len(text) for text in texts]


def test_model_is_asked_only_once_for_each_pair(tmp_path):
    path, model = tmp_path / "new" / "scores.jsonl", FakeModel()
    assert SavedScores(path, model).score("q", ["a", "bb", "a"]) == [1, 2, 1]
    # A new object reads the file, as after a restart.
    assert SavedScores(path, model).score("q", ["ccc", "bb"]) == [3, 2]
    assert model.asked == [("q", ["a", "bb"]), ("q", ["ccc"])]
    assert SavedScores(path).score("q", ["bb", "ccc", "a"]) == [2, 3, 1]


def test_another_question_is_another_pair(tmp_path):
    saved = SavedScores(tmp_path / "s.jsonl", FakeModel())
    saved.score("q", ["a"])
    assert saved.missing("other", ["a"]) == ["a"]


def test_missing_pair_without_a_model_is_an_error(tmp_path):
    with pytest.raises(KeyError, match="1 pairs have no saved score"):
        SavedScores(tmp_path / "s.jsonl").score("q", ["a"])


def test_stopped_run_continues_after_the_last_whole_line(tmp_path):
    path = tmp_path / "s.jsonl"
    SavedScores(path, FakeModel()).score("q", ["a"])
    with path.open("a", encoding="utf-8") as file:
        file.write('{"query": "abc", "sco')
    saved = SavedScores(path, FakeModel())
    assert len(saved) == 1
    saved.score("q", ["bb"])
    assert len(SavedScores(path)) == 2


def test_damage_in_the_middle_is_not_hidden(tmp_path):
    path = tmp_path / "s.jsonl"
    path.write_text('broken\n{"query": "q", "scores": {}}\n', encoding="utf-8")
    with pytest.raises(json.JSONDecodeError):
        SavedScores(path)


def test_file_has_no_texts(tmp_path):
    path = tmp_path / "s.jsonl"
    SavedScores(path, FakeModel()).score("питання", ["відповідь"])
    text = path.read_text(encoding="utf-8")
    assert "питання" not in text and "відповідь" not in text
