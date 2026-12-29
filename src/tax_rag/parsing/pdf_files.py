"""Usage: python -m tax_rag.parsing.pdf_files archive.zip folder file.pdf --name unlp-dev"""

import argparse
import sys
from collections.abc import Iterable, Iterator
from pathlib import Path, PurePosixPath
from zipfile import ZipFile

from tax_rag.parsing.blocks import Block, write_blocks
from tax_rag.parsing.law import check_nothing_lost
from tax_rag.parsing.pdf import build_blocks
from tax_rag.parsing.pdf_pages import read_pages
from tax_rag.parsing.report import percentile


def find_pdfs(sources: Iterable[Path]) -> Iterator[tuple[str, bytes]]:
    """Yield the name and the content of every PDF. Archives are read without unpacking."""
    for source in sources:
        if source.is_dir():
            for path in sorted(source.rglob("*.pdf")):
                yield path.name, path.read_bytes()
        elif source.suffix.lower() == ".zip":
            with ZipFile(source) as archive:
                for member in sorted(archive.namelist()):
                    name = PurePosixPath(member).name
                    # macOS adds service files such as "._rules.pdf"
                    if name.lower().endswith(".pdf") and not name.startswith("."):
                        yield name, archive.read(member)
        else:
            yield source.name, source.read_bytes()


def parse_files(files: Iterable[tuple[str, bytes]]) -> tuple[list[Block], dict[str, list[str]]]:
    """Return the blocks of all documents and the pages of each one."""
    blocks: list[Block] = []
    documents: dict[str, list[str]] = {}
    for name, content in files:
        if name in documents:
            raise ValueError(f"Two files have the same name: {name}")
        try:
            documents[name] = read_pages(content)
        except Exception as error:
            error.add_note(f"File: {name}")
            raise
        document_blocks = build_blocks(documents[name], doc_id=name)
        check_nothing_lost("\n".join(documents[name]), document_blocks)
        blocks += document_blocks
    return blocks, documents


def summarize(blocks: list[Block], documents: dict[str, list[str]]) -> str:
    lengths = sorted(len(block.text) for block in blocks)
    counts = [
        ("Documents", len(documents)),
        ("  without a title", len(documents) - len({b.doc_id for b in blocks if b.path})),
        ("Pages", sum(len(pages) for pages in documents.values())),
        ("  without text", sum(not page for pages in documents.values() for page in pages)),
        ("Blocks", len(blocks)),
        ("Characters", sum(lengths)),
        ("  median per block", percentile(lengths, 50)),
        ("  90th percentile", percentile(lengths, 90)),
        ("  longest", lengths[-1]),
    ]
    return "\n".join(f"{name:<26}{value:>10,}" for name, value in counts)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        prog="python -m tax_rag.parsing.pdf_files",
        description="Parse PDF files into one JSON Lines file with blocks.",
    )
    parser.add_argument("sources", type=Path, nargs="+", help="PDF files, folders or ZIP archives")
    parser.add_argument("--name", required=True, help="name of the output file")
    parser.add_argument("--output-dir", type=Path, default=Path("data/parsed"))
    args = parser.parse_args(argv)

    blocks, documents = parse_files(find_pdfs(args.sources))
    if not documents:
        parser.error("no PDF files found")
    output = args.output_dir / f"{args.name}.jsonl"
    write_blocks(blocks, output)
    print(f"{args.name}\n")
    print(summarize(blocks, documents))
    print(f"\nNo text lost. Saved to {output}")


if __name__ == "__main__":
    # The Windows console may use an encoding without Ukrainian letters.
    sys.stdout.reconfigure(encoding="utf-8")
    main()
