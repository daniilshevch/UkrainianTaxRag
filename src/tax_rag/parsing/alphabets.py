"""Repairs words that mix Latin and Cyrillic letters of the same shape.

Some documents contain "лiкування" with the Latin "i". It looks right on the screen, but
keyword search does not find it, and embedding models see an unknown word.
"""

import re

_LATIN = "aceiopxyABCEHIKMOPTX"
_CYRILLIC = "асеіорхуАВСЕНІКМОРТХ"
_TO_CYRILLIC = str.maketrans(_LATIN, _CYRILLIC)
_TO_LATIN = str.maketrans(_CYRILLIC, _LATIN)

_CYRILLIC_LETTER = "а-яіїєґА-ЯІЇЄҐ"
_WORD = re.compile(rf"[A-Za-z{_CYRILLIC_LETTER}’'ʼ]+")
_HAS_LATIN = re.compile(r"[A-Za-z]")
_HAS_CYRILLIC = re.compile(rf"[{_CYRILLIC_LETTER}]")
_ROMAN_NUMBER = re.compile(r"[IVXLCDM]+")
# The Latin "i" alone between Ukrainian words is the conjunction "і".
_LONELY_I = re.compile(rf"(?<=[{_CYRILLIC_LETTER},;)] )i(?= [{_CYRILLIC_LETTER}])")


def fix_mixed_alphabets(text: str) -> str:
    """Write each mixed word in one alphabet. Words that do not fit into one stay as they are."""
    return _LONELY_I.sub("і", _WORD.sub(lambda match: _fix_word(match[0]), text))


def _fix_word(word: str) -> str:
    if not (_HAS_LATIN.search(word) and _HAS_CYRILLIC.search(word)):
        return word
    latin = word.translate(_TO_LATIN)
    if _ROMAN_NUMBER.fullmatch(latin):  # "ХІV" with any of its letters in Cyrillic
        return latin
    cyrillic = word.translate(_TO_CYRILLIC)
    fits_latin = not _HAS_CYRILLIC.search(latin)
    fits_cyrillic = not _HAS_LATIN.search(cyrillic)
    if fits_latin and fits_cyrillic:
        # An ordinary word is Ukrainian ("усіх"), an abbreviation may be anything ("АСЕ").
        return word if word.isupper() else cyrillic
    if fits_latin:
        return latin
    return cyrillic if fits_cyrillic else word
