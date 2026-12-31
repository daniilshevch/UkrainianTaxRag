"""Keeps the scores of a reranker in a file, because a local model is slow."""

import json
from collections.abc import Sequence
from pathlib import Path

from tax_rag.embeddings.files import hash_text
from tax_rag.rerank.base import PairScorer


class SavedScores:
    """A `PairScorer` that asks the model only for pairs that are not in the file.

    The file has one line per call, written at once, so a stopped run continues from the
    same place. It has hashes instead of texts. Each model needs its own file.
    """

    def __init__(self, path: Path, scorer: PairScorer | None = None) -> None:
        """Without a `scorer` a missing pair is an error."""
        self._path = path
        self._scorer = scorer
        self._scores: dict[tuple[str, str], float] = {}
        if path.exists():
            self._read()

    def _read(self) -> None:
        good = []
        lines = self._path.read_text(encoding="utf-8").splitlines(keepends=True)
        for number, line in enumerate(lines, start=1):
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                if number < len(lines):
                    raise
                break  # The program was stopped while it wrote the last line
            good.append(line if line.endswith("\n") else line + "\n")
            for text, score in record["scores"].items():
                self._scores[record["query"], text] = score
        if good != lines:
            self._path.write_text("".join(good), encoding="utf-8", newline="\n")

    def __len__(self) -> int:
        return len(self._scores)

    def missing(self, query: str, texts: Sequence[str]) -> list[str]:
        key = hash_text(query)
        return [t for t in dict.fromkeys(texts) if (key, hash_text(t)) not in self._scores]

    def score(self, query: str, texts: Sequence[str]) -> list[float]:
        key = hash_text(query)
        if new := self.missing(query, texts):
            if self._scorer is None:
                raise KeyError(f"{len(new)} pairs have no saved score in {self._path}")
            values = [float(value) for value in self._scorer.score(query, new)]
            scores = {hash_text(t): value for t, value in zip(new, values, strict=True)}
            self._path.parent.mkdir(parents=True, exist_ok=True)
            with self._path.open("a", encoding="utf-8", newline="\n") as file:
                file.write(json.dumps({"query": key, "scores": scores}) + "\n")
            self._scores |= {(key, text): value for text, value in scores.items()}
        return [self._scores[key, hash_text(text)] for text in texts]
