from zipfile import ZipFile

import pytest
from pdf_builder import make_pdf

from tax_rag.chunking.__main__ import main as chunk_main
from tax_rag.chunking.chunks import Chunk
from tax_rag.parsing.blocks import read_blocks, read_records
from tax_rag.parsing.pdf_files import find_pdfs, main, parse_files
from tax_rag.parsing.pdf_pages import NoTextError


@pytest.fixture
def archive(tmp_path):
    path = tmp_path / "docs.zip"
    with ZipFile(path, "w") as file:
        file.writestr("domain/b.pdf", make_pdf(["Second document."]))
        file.writestr("domain/a.pdf", make_pdf(["First page."], ["Second page."]))
        file.writestr("__MACOSX/._a.pdf", b"service data")
        file.writestr("readme.txt", b"text")
    return path


def test_pdfs_are_found_in_archives_folders_and_files(archive, tmp_path):
    folder = tmp_path / "folder"
    folder.mkdir()
    (folder / "c.pdf").write_bytes(b"c")
    (tmp_path / "d.pdf").write_bytes(b"d")
    found = find_pdfs([archive, folder, tmp_path / "d.pdf"])
    assert [name for name, _ in found] == ["a.pdf", "b.pdf", "c.pdf", "d.pdf"]


def test_both_commands_keep_documents_apart(archive, tmp_path, capsys):
    main([str(archive), "--name", "set", "--output-dir", str(tmp_path)])
    parsed = tmp_path / "set.jsonl"
    blocks = read_blocks(parsed)
    assert [(b.doc_id, b.page) for b in blocks] == [("a.pdf", 1), ("a.pdf", 2), ("b.pdf", 1)]

    chunk_main([str(parsed), "--output-dir", str(tmp_path)])
    chunks = read_records(Chunk, tmp_path / "set_tree-2000-200.jsonl")
    assert [c.chunk_id for c in chunks] == ["a.pdf#p1-1.0", "a.pdf#p2-1.0", "b.pdf#p1-1.0"]
    assert [c.text for c in chunks] == ["First page.", "Second page.", "Second document."]
    assert "No text lost" in capsys.readouterr().out


def test_same_file_name_twice_is_an_error():
    file = ("a.pdf", make_pdf(["Text"]))
    with pytest.raises(ValueError, match="same name: a.pdf"):
        parse_files([file, file])


def test_error_names_the_file():
    with pytest.raises(NoTextError) as error:
        parse_files([("scan.pdf", make_pdf([]))])
    assert "File: scan.pdf" in error.value.__notes__
