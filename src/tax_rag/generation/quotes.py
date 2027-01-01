"""Finds a quote in the text of a document, so that an invented quote is noticed."""

# A model often changes typographic signs and spaces. That is not a change of the wording.
_SAME = str.maketrans(
    {"’": "'", "ʼ": "'", "‘": "'", "`": "'", "«": '"', "»": '"', "“": '"', "”": '"', "„": '"'}
    | {"–": "-", "—": "-", "‑": "-", "−": "-"}
)
MIN_WORDS = 3  # A shorter quote is found almost anywhere and proves nothing


def find_quote(quote: str, text: str) -> str | None:
    """Return the quote as it is written in the text, or None if it is not there.

    Only spaces, letter case and the kind of quotation marks, apostrophes and dashes may
    differ. A changed word or number, or words left out, mean that there is no such quote.
    """
    wanted, _ = _simplify(quote)
    wanted = wanted.strip(" .,;:\"'…")
    if len(wanted.split()) < MIN_WORDS:
        return None
    plain, places = _simplify(text)
    start = plain.find(wanted)
    while start >= 0:
        end = start + len(wanted)
        if not (_inside_word(plain, start) or _inside_word(plain, end)):
            return text[places[start] : places[end - 1] + 1]
        start = plain.find(wanted, start + 1)
    return None


def _simplify(text: str) -> tuple[str, list[int]]:
    """Return the text without the allowed differences, and where each character was."""
    characters, places = [], []
    for place, character in enumerate(text):
        if character.isspace():
            if not characters or characters[-1] == " ":
                continue
            character = " "
        for letter in character.translate(_SAME).lower():
            characters.append(letter)
            places.append(place)
    return "".join(characters), places


def _inside_word(text: str, place: int) -> bool:
    """Is there no word border at this place? "10 000" in "110 000" is another number."""
    return 0 < place < len(text) and text[place - 1].isalnum() and text[place].isalnum()
