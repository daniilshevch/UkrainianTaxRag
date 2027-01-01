"""Metrics of answers that need only the answers themselves, without a judge.

    unproven sentences = sentences without a valid quote / all sentences

Refusals have no sentences and are not counted. The share is split into two parts, because
their reasons differ: in `failed` the model invented or changed a quote, in `unmarked` it
named no source. A sentence such as "the sources do not say this" is unmarked too, although
there is nothing wrong with it.
"""

from collections import Counter
from collections.abc import Sequence

from tax_rag.generation.answer import Answer
from tax_rag.generation.sentences import Support


def unproven_sentences(answers: Sequence[Answer]) -> dict[str, float]:
    """Return the shares over all sentences, and the share of answers with such a sentence."""
    given = [answer for answer in answers if answer.refusal is None]
    counts = Counter(s.support for answer in given for s in answer.sentences)
    total = counts.total()
    if not total:
        raise ValueError("no answers to measure: all of them are refusals")
    failed, unmarked = counts[Support.FAILED] / total, counts[Support.UNMARKED] / total
    touched = sum(any(s.support is not Support.PROVEN for s in a.sentences) for a in given)
    return {
        "unproven sentences": failed + unmarked,
        "failed sentences": failed,
        "unmarked sentences": unmarked,
        "answers with an unproven sentence": touched / len(given),
    }
