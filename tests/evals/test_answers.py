import pytest

from tax_rag.evals.answers import unproven_sentences
from tax_rag.generation.answer import Answer, Refusal
from tax_rag.generation.sentences import Sentence, Support


def answer(*support):
    return Answer(text="t", sentences=tuple(Sentence(text="s", support=s) for s in support))


REFUSED = Answer(text="t", refusal=Refusal.NO_ANSWER)


def test_shares_over_all_sentences():
    answers = [
        answer(Support.PROVEN, Support.PROVEN, Support.FAILED),
        answer(Support.PROVEN),
        answer(Support.UNMARKED, Support.PROVEN, Support.PROVEN, Support.PROVEN),
        answer(Support.PROVEN, Support.PROVEN),
        REFUSED,
    ]
    assert unproven_sentences(answers) == {
        "unproven sentences": 0.2,
        "failed sentences": 0.1,
        "unmarked sentences": 0.1,
        "answers with an unproven sentence": 0.5,  # 2 of 4, the refusal is not counted
    }


def test_only_refusals_cannot_be_measured():
    with pytest.raises(ValueError, match="refusals"):
        unproven_sentences([REFUSED])
