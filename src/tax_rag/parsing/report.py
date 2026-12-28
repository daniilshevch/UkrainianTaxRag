"""A short text summary of parsed blocks, to compare with the source and between revisions."""

from collections import Counter
from collections.abc import Sequence

from tax_rag.parsing.blocks import Block


def summarize(blocks: Sequence[Block]) -> str:
    amendments = Counter(a.kind.value for b in blocks for n in b.notes for a in n.amendments)
    lengths = sorted(len(b.text) for b in blocks)
    counts = [
        ("Blocks", len(blocks)),
        ("Sections", len({b.section for b in blocks if b.section})),
        ("Subsections", len({(b.section, b.subsection) for b in blocks if b.subsection})),
        ("Articles", len({b.article for b in blocks if b.article})),
        ("Points", sum(b.point is not None and not b.subpoints for b in blocks)),
        ("Subpoints and list items", sum(bool(b.subpoints) for b in blocks)),
        ("Repealed blocks", sum(b.repealed for b in blocks)),
        ("Notes", sum(len(b.notes) for b in blocks)),
        ("Amendments", amendments.total()),
        *((f"  {kind}", count) for kind, count in amendments.most_common()),
        ("Characters", sum(lengths)),
        ("  median per block", _percentile(lengths, 50)),
        ("  90th percentile", _percentile(lengths, 90)),
        ("  99th percentile", _percentile(lengths, 99)),
        ("  longest", lengths[-1]),
    ]
    lines = [f"{name:<26}{value:>10,}" for name, value in counts]

    # An article, or a subsection where there are no articles, with everything inside it.
    groups: Counter[str] = Counter()
    for block in blocks:
        if block.article:
            groups[f"Ст. {block.article}"] += len(block.text)
        elif block.subsection:
            groups[f"Розділ {block.section} › Підрозділ {block.subsection}"] += len(block.text)
    lines += ["", "Largest articles and subsections, characters:"]
    lines += [f"  {name:<32}{size:>10,}" for name, size in groups.most_common(5)]
    lines += ["", "Longest blocks, characters:"]
    longest = sorted(blocks, key=lambda b: len(b.text), reverse=True)[:5]
    lines += [f"  {len(b.text):>7,}  {' › '.join(b.path)}" for b in longest]
    return "\n".join(lines)


def _percentile(ordered: Sequence[int], percent: int) -> int:
    """The smallest value that is not less than `percent` % of all values."""
    rank = -(-len(ordered) * percent // 100)  # Rounded up
    return ordered[max(rank, 1) - 1]
