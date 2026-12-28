import pytest

from tax_rag.parsing.rada_html import Paragraph, read_paragraphs

# Shortened fragments of the real page, including its unquoted attributes.
PAGE = """<html><body><h1>Податковий кодекс України</h1><p>поза документом</p>
<div id=article>
<p><a name="n9831"></a>
Стаття 39 - 1 . Особливості застосування валютних курсів</p>
<p><a name="n13515"></a>
{До п ункту 14.1 статті 14 включено підпункт згідно із Законом
<a href="/go/1797-19">№ 1797-VIII від 21.12.2016</a> } </p>
<p> </p>
<p><a name="n69"></a>
Законами<br><a href="/go/2856-17">№ 2856-VI</a></p>
<table><tr><td><p>Код</p></td><td><p>Ставка</p></td></tr>
<tr><td><p>2203</p></td><td><p></p></td></tr></table>
<table><tr><td><p>Інша таблиця</p></td></tr></table>
<p>Президент України</p>
</div></body></html>""".encode()


def test_reads_paragraphs_in_order_with_anchors_and_table_positions():
    assert read_paragraphs(PAGE) == [
        Paragraph("Стаття 39-1. Особливості застосування валютних курсів", "n9831"),
        Paragraph(
            "{До пункту 14.1 статті 14 включено підпункт згідно із Законом "
            "№ 1797-VIII від 21.12.2016 }",
            "n13515",
        ),
        Paragraph("Законами № 2856-VI", "n69"),
        Paragraph("Код", table=0, row=0, cell=0),
        Paragraph("Ставка", table=0, row=0, cell=1),
        Paragraph("2203", table=0, row=1, cell=0),
        Paragraph("Інша таблиця", table=1, row=0, cell=0),
        Paragraph("Президент України"),
    ]


def test_page_without_article_is_rejected():
    with pytest.raises(ValueError, match="article"):
        read_paragraphs(b"<html><body><p>429 Too Many Requests</p></body></html>")
