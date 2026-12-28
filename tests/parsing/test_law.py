from datetime import date
from pathlib import Path

import pytest

from tax_rag.parsing.__main__ import main
from tax_rag.parsing.blocks import read_blocks, write_blocks
from tax_rag.parsing.law import LostTextError, check_nothing_lost, parse_law
from tax_rag.parsing.report import summarize

FULL_CODE = Path(__file__).parents[2] / "research/raw/api_2755-17.html"

PAGE = """<html><head>
<meta name="DocumentDate" content="Sun, 13 Dec 2026 17:16:00 GMT">
<meta name="Nreg" content="2755-17">
</head><body><div id=article>
<p><a name="n1"></a>
РОЗДІЛ XIV. СПЕЦІАЛЬНІ ПОДАТКОВІ РЕЖИМИ</p>
<p><a name="n2"></a>
Стаття 291. Загальні положення</p>
<p><a name="n3"></a>
291.4. Групи платників:</p>
<table><tr><td><p>Група</p></td><td><p>Ставка</p></td></tr></table>
<p><a name="n4"></a>
{Пункт 291.4 статті 291 в редакції Закону <a href="/go/71-19">№ 71-VIII від 28.12.2014</a> } </p>
</div></body></html>""".encode()


def test_parse_law_reads_metadata_and_blocks():
    law = parse_law(PAGE)
    assert (law.doc_id, law.revision_date) == ("2755-17", date(2026, 12, 13))
    point = law.blocks[-1]
    assert point.path == ("ПКУ", "Розділ XIV", "Ст. 291", "п. 291.4")
    assert point.text.endswith("\nГрупа | Ставка")
    assert point.last_amendment.law == "71-VIII"


def test_text_outside_paragraphs_is_reported_as_lost():
    # The reader takes only <p>, so other text must not disappear silently.
    broken = PAGE.replace(b"<table>", "<div>Важливо</div><table>".encode())
    with pytest.raises(LostTextError, match="lost: 7, added: 0"):
        parse_law(broken)


def test_page_without_metadata_is_rejected():
    with pytest.raises(ValueError, match="Nreg"):
        parse_law(b"<html><body><p>429 Too Many Requests</p></body></html>")


def test_check_counts_notes_as_text():
    blocks = parse_law(PAGE).blocks
    with pytest.raises(LostTextError):
        check_nothing_lost("інший текст", blocks)


def test_blocks_survive_saving(tmp_path):
    blocks = parse_law(PAGE).blocks
    path = tmp_path / "new" / "law.jsonl"
    write_blocks(blocks, path)
    assert read_blocks(path) == blocks


def test_command_saves_file_named_by_document_and_revision(tmp_path, capsys):
    source = tmp_path / "law.html"
    source.write_bytes(PAGE)
    main([str(source), "--output-dir", str(tmp_path)])
    assert len(read_blocks(tmp_path / "2755-17_2026-12-13.jsonl")) == 3
    assert "No text lost" in capsys.readouterr().out


def test_summary_counts():
    lines = [line.split() for line in summarize(parse_law(PAGE).blocks).splitlines()]
    assert ["Blocks", "3"] in lines
    assert ["Articles", "1"] in lines
    assert ["Points", "1"] in lines
    assert ["reworded", "1"] in lines


@pytest.mark.skipif(not FULL_CODE.exists(), reason="the full Tax Code is not in the repository")
def test_full_tax_code():
    law = parse_law(FULL_CODE.read_bytes())
    # Counted in the source with separate regular expressions, see research/REPORT.md.
    assert len({b.article for b in law.blocks if b.article}) == 315
    assert len({b.subsection for b in law.blocks if b.subsection}) == 14
    assert len({b.block_id for b in law.blocks}) == len(law.blocks)
    levy = [b for b in law.blocks if b.subsection == "10" and b.point == "16-1"]
    assert ("1.3", "2") in {b.subpoints for b in levy}
