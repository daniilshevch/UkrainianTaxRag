"""Text cleanup for documents from the Verkhovna Rada API."""

import re

# Superscripts are lost in the source: article 39¹ is written as "39 - 1".
# Ranges, rates and product codes look similar and must stay as they are:
#   "2012 - 2015", "144 - 146"   the second number is longer than two digits
#   "0,1 - 1", "2204 29 - 2204"  the first number continues a decimal or a code
#   "Понад 1 - 10 (включно)"     a rate bracket
_INDEX = re.compile(
    r"(?<![\d,])(?<!\d )(?<!понад )(?P<left>\d+(?:\.\d+)*) - (?P<right>\d{1,2})(?!\d)(?!,\d)",
    re.IGNORECASE,
)
_ROMAN_INDEX = re.compile(r"\b([IVXLC]+) - (\d{1,2})\b")  # "Розділ XVIII - 1"
# "54.3.1 - 54.3.6": both sides are full point numbers with the same first part.
_POINT_RANGE_END = re.compile(r"\d+\.\d")

# Links in the source split words near the start: "п ункт", "С таттю".
_SPLIT_WORD = re.compile(
    r"\b(?:п (?=ункт|ідпункт|ідрозділ)|підп (?=ункт)|с (?=татт|татей)|а (?=бзац)|р (?=озділ)"
    r"|з (?=акон(?:у|ом|ами|ів)?\b))",
    re.IGNORECASE,
)

_SPACE_BEFORE_PUNCTUATION = re.compile(r"(?<=\w) (?=[.,;:)])")


def _join_index(match: re.Match[str]) -> str:
    left, right = match["left"], match["right"]
    rest = match.string[match.start("right") :]
    same_start = left.split(".")[0] == right
    if "." in left and same_start and _POINT_RANGE_END.match(rest):
        return match[0]
    return f"{left}-{right}"


def normalize_text(text: str) -> str:
    """Collapse whitespace, restore indexes ("39 - 1" -> "39-1") and split words."""
    text = " ".join(text.split())
    text = _SPLIT_WORD.sub(lambda m: m[0].rstrip(), text)
    text = _INDEX.sub(_join_index, text)
    text = _ROMAN_INDEX.sub(r"\1-\2", text)
    return _SPACE_BEFORE_PUNCTUATION.sub("", text)
