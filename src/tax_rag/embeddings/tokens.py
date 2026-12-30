"""Counts tokens before a paid request."""

from collections.abc import Callable

import tiktoken


def token_counter(model: str) -> Callable[[str], int]:
    """Use the tokenizer of the model, so that the price is exact and not a guess."""
    encoding = tiktoken.encoding_for_model(model.split(":", 1)[-1])
    # A text may contain a control phrase such as "<|endoftext|>": count it as plain text.
    return lambda text: len(encoding.encode(text, disallowed_special=()))
