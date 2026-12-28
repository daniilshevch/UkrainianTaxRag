"""Usage: python -m tax_rag.sources 2464-17 --on 2027-01-01"""

import argparse
import sys
from datetime import date
from pathlib import Path

from tax_rag.sources.rada import RadaApiError, RadaClient


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        prog="python -m tax_rag.sources",
        description="Download laws from the open data API of the Verkhovna Rada.",
    )
    parser.add_argument("nreg", nargs="+", help="document number, for example 2755-17")
    parser.add_argument(
        "--on",
        type=date.fromisoformat,
        default=date.today(),
        help="take the revision in force on this day, YYYY-MM-DD (default: today)",
    )
    parser.add_argument("--cache-dir", type=Path, default=Path("data/raw/rada"))
    args = parser.parse_args(argv)

    client = RadaClient(args.cache_dir)
    for nreg in args.nreg:
        try:
            print(client.fetch_law(nreg, args.on))
        except (RadaApiError, OSError, ValueError) as error:
            sys.exit(f"{nreg}: {error}")


if __name__ == "__main__":
    main()
