"""Replaces each word with its dictionary form, so that "податку" finds "податок"."""

from functools import cache

import pymorphy3

from tax_rag.retrieval.tokens import tokenize


def lemmatize(text: str) -> list[str]:
    """Return the tokens of the text with words in their dictionary form.

    A word that is not in the dictionary gets a guess, for example "ретаболілий" for
    "ретаболілу". The guess may be no real word, but it is usually the same for all forms
    of a name, and that is what search needs. If a form belongs to several words, the
    first one is taken: "спрощенці" becomes "спрощенець", not "спрощенка".
    """
    return [_lemma(token) if token[0].isalpha() else token for token in tokenize(text)]


@cache
def _lemma(word: str) -> str:
    return _analyzer().parse(word)[0].normal_form


@cache
def _analyzer() -> pymorphy3.MorphAnalyzer:
    return pymorphy3.MorphAnalyzer(lang="uk")
