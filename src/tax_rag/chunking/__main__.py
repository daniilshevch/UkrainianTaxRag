"""Usage: python -m tax_rag.chunking data/parsed/2755-17_2026-12-13.jsonl"""

import argparse
import sys
from pathlib import Path

from tax_rag.chunking.checks import check_chunks
from tax_rag.chunking.chunks import ChunkingConfig
from tax_rag.chunking.law_tree import chunk_law
from tax_rag.chunking.other_laws import separate_other_laws
from tax_rag.chunking.report import summarize
from tax_rag.parsing.blocks import read_blocks, write_records


def main(argv: list[str] | None = None) -> None:
    defaults = ChunkingConfig()
    parser = argparse.ArgumentParser(
        prog="python -m tax_rag.chunking",
        description="Split a parsed law into chunks and save them as JSON Lines.",
    )
    parser.add_argument("source", type=Path, help="JSON Lines file with blocks")
    parser.add_argument("--max-chars", type=int, default=defaults.max_chars)
    parser.add_argument("--overlap-chars", type=int, default=defaults.overlap_chars)
    parser.add_argument("--output-dir", type=Path, default=Path("data/chunks"))
    args = parser.parse_args(argv)

    config = ChunkingConfig(max_chars=args.max_chars, overlap_chars=args.overlap_chars)
    blocks, other_laws = separate_other_laws(read_blocks(args.source))
    chunks = chunk_law(blocks, config)
    check_chunks(blocks, chunks)
    output = args.output_dir / f"{args.source.stem}_{config.name}.jsonl"
    write_records(chunks, output)

    print(f"{args.source.stem}, {config.name}\n")
    print(summarize(blocks, chunks, config))
    print(f"\nLeft out as changes to other laws: {len(other_laws)} blocks")
    print(f"Every block in force is covered. Saved to {output}")


if __name__ == "__main__":
    # The Windows console may use an encoding without "›" or Ukrainian letters.
    sys.stdout.reconfigure(encoding="utf-8")
    main()
