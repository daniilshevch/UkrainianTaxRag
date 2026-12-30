"""Usage: python -m tax_rag.embeddings data/chunks/*.jsonl [--pay]

Without --pay it only counts tokens and shows the price.
"""

import argparse
import sys
from collections.abc import Callable
from pathlib import Path

import tiktoken
import truststore
from langchain.embeddings import init_embeddings

from tax_rag.chunking.chunks import Chunk
from tax_rag.config import load_settings
from tax_rag.embeddings.embed import embed_batch, make_batches, missing_texts
from tax_rag.embeddings.files import model_folder, read_known_vectors, write_vectors
from tax_rag.parsing.blocks import read_records


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        prog="python -m tax_rag.embeddings",
        description="Make vectors for chunks with the model from RAG_EMBEDDINGS.",
    )
    parser.add_argument("sources", type=Path, nargs="+", help="JSON Lines files with chunks")
    parser.add_argument("--pay", action="store_true", help="send the texts to the model")
    parser.add_argument("--batch-tokens", type=int, default=100_000)
    parser.add_argument("--output-dir", type=Path, default=Path("data/embeddings"))
    args = parser.parse_args(argv)

    # Trust the certificates of the operating system: an antivirus or a company proxy may
    # replace certificates with its own. Verification stays on.
    truststore.inject_into_ssl()
    settings = load_settings()
    model = settings.require("embeddings")
    price = float(settings.require("embeddings_price"))
    folder = model_folder(args.output_dir, model)
    known = read_known_vectors(folder, model)
    files = {source.stem: read_records(Chunk, source) for source in args.sources}
    count_tokens = _token_counter(model)

    def save() -> None:
        for name, chunks in files.items():
            write_vectors(folder / f"{name}.parquet", chunks, known, model)

    print(f"Model {model}, ${price} per million tokens\n")
    for name, chunks in files.items():
        print(f"  {name}: {len(chunks)} chunks")
    missing = missing_texts([c for chunks in files.values() for c in chunks], known, count_tokens)
    tokens = sum(text.tokens for text in missing)
    largest = max((text.tokens for text in missing), default=0)
    print(f"\nTexts without a vector: {len(missing)}, the largest has {largest} tokens")
    print(f"Tokens: {tokens:,}, price: ${tokens * price / 1e6:.4f}")

    if not missing:
        save()  # All vectors are known, but maybe from the files of another revision
    elif not args.pay:
        print("\nNothing was sent. Add --pay to make the vectors.")
        return
    else:
        embedder = init_embeddings(model)
        done = 0
        for batch in make_batches(missing, args.batch_tokens):
            known |= embed_batch(embedder, batch)
            save()  # After every batch: a failure loses at most one of them
            done += sum(text.tokens for text in batch)
            print(f"  {done:,} of {tokens:,} tokens, ${done * price / 1e6:.4f}")
    print(f"\nSaved to {folder}")


def _token_counter(model: str) -> Callable[[str], int]:
    """Use the tokenizer of the model, so that the price is exact and not a guess."""
    encoding = tiktoken.encoding_for_model(model.split(":", 1)[-1])
    # A text may contain a control phrase such as "<|endoftext|>": count it as plain text.
    return lambda text: len(encoding.encode(text, disallowed_special=()))


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
