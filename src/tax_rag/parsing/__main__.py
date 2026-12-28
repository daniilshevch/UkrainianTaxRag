"""Usage: python -m tax_rag.parsing research/raw/api_2755-17.html"""

import argparse
import sys
from pathlib import Path

from tax_rag.parsing.blocks import write_blocks
from tax_rag.parsing.law import parse_law
from tax_rag.parsing.report import summarize


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        prog="python -m tax_rag.parsing",
        description="Parse a law page saved from the Verkhovna Rada API into JSON Lines.",
    )
    parser.add_argument("source", type=Path, help="HTML file")
    parser.add_argument("--output-dir", type=Path, default=Path("data/parsed"))
    args = parser.parse_args(argv)

    law = parse_law(args.source.read_bytes())
    output = args.output_dir / f"{law.doc_id}_{law.revision_date}.jsonl"
    write_blocks(law.blocks, output)

    print(f"{law.doc_id}, revision {law.revision_date}\n")
    print(summarize(law.blocks))
    print(f"\nNo text lost. Saved to {output}")


if __name__ == "__main__":
    # The Windows console may use an encoding without "›" or Ukrainian letters.
    sys.stdout.reconfigure(encoding="utf-8")
    main()
