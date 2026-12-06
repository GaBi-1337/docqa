import pytest

from docqa.loaders import IngestError, expand, load
from docqa.loaders.pdf import fix_ocr_digits, strip_running
from tests.fixtures import (BAKERY_TXT, GARDEN_MD, LIBRARY_HTML, write_docx, write_encrypted_pdf, write_pdf,
                            write_scanned_pdf)


def test_markdown_sections_by_heading(tmp_path):
    p = tmp_path / "garden.md"
    p.write_text(GARDEN_MD)
    doc = load(p)
    assert doc.kind == "markdown" and doc.title == "Community Garden Handbook" and not doc.paged
    heads = [(u.heading, u.level) for u in doc.units]
    assert heads == [("Community Garden Handbook", 1), ("Plot Assignment", 2), ("Watering Rules", 2),
                     ("Rain Barrels", 3)]
    assert "author: test" not in doc.units[0].text                       # front matter dropped
    assert "# not a heading" in doc.units[2].text                        # fenced code stays in its section
    assert doc.units[1].text.startswith("Plot Assignment\n")             # heading line kept in the text
    assert all(u.page is None for u in doc.units)


def test_text_without_headings_splits_paragraphs(tmp_path):
    p = tmp_path / "bakery.txt"
    p.write_text(BAKERY_TXT)
    doc = load(p)
    assert doc.kind == "text" and doc.title == "bakery"
    assert len(doc.units) == 4 and all(u.heading is None for u in doc.units)
    assert doc.units[2].text.startswith("Sourdough starter")


def test_text_with_hash_headings_is_sectioned(tmp_path):
    p = tmp_path / "notes.txt"
    p.write_text("# Notes\nintro line\n## Part Two\nsecond part text\n")
    assert [u.heading for u in load(p).units] == ["Notes", "Part Two"]


def test_html_headings_tables_and_skipped_elements(tmp_path):
    p = tmp_path / "library.html"
    p.write_text(LIBRARY_HTML)
    doc = load(p)
    assert doc.title == "Tool Library Guide"
    text = "\n".join(u.text for u in doc.units)
    assert "never indexed" not in text and "color: red" not in text
    late = next(u for u in doc.units if u.heading == "Late Returns")
    assert late.level == 2 and "two dollars per day" in late.text
    assert "Tile saw | $40" in late.text
    borrow = next(u for u in doc.units if u.heading == "Borrowing Period")
    assert "borrowed for fourteen days; power tools" in borrow.text   # inline tags don't break the line


def test_docx_heading_styles_and_tables(tmp_path):
    doc = load(write_docx(tmp_path / "coop.docx"))
    assert doc.kind == "docx" and doc.title == "Bicycle Co-op Rules"
    assert [u.heading for u in doc.units] == ["Bicycle Co-op Rules", "Membership Fees", "Workshop Hours"]
    assert "Inner tube | $6" in doc.units[-1].text


def test_pdf_pages_and_running_lines(tmp_path):
    doc = load(write_pdf(tmp_path / "orchard.pdf"))
    assert doc.kind == "pdf" and doc.page_count == 3 and [u.page for u in doc.units] == [1, 2, 3]
    assert doc.units[0].text.startswith("Orchard Cooperative Guide")     # raw: the chunker strips it
    pages = strip_running(doc)
    assert pages[0][0] == "1. Purpose" and pages[1][-1].startswith("Wholesale buyers")
    assert not any("Orchard Cooperative Guide" in ln or ln.startswith("Page ") for p in pages for ln in p)


def test_scanned_pdf_is_read_with_ocr(tmp_path):
    doc = load(write_scanned_pdf(tmp_path / "notice.pdf"))
    assert doc.ocr_pages == [1]
    assert "cider press" in doc.units[0].text.lower()


def test_ocr_digit_fixes_only_touch_digit_neighbours():
    assert fix_ocr_digits("due by the l5th day of 2o26") == "due by the 15th day of 2026"
    assert fix_ocr_digits("Annual leave Policy") == "Annual leave Policy"


@pytest.mark.parametrize("make, message", [
    (lambda d: d / "missing.pdf", "File not found"),
    (lambda d: d, "is a directory"),
    (lambda d: (d / "a.xyz").write_text("hello") and d / "a.xyz", "unsupported file type"),
    (lambda d: (d / "bad.pdf").write_bytes(b"%PDF-1.7\n garbage") and d / "bad.pdf", "may be damaged"),
    (lambda d: (d / "fake.pdf").write_text("not a pdf at all") and d / "fake.pdf", "is not a PDF"),
    (lambda d: write_encrypted_pdf(d / "locked.pdf"), "password-protected"),
    (lambda d: (d / "bad.docx").write_bytes(b"PK\x03\x04 broken zip") and d / "bad.docx", "docx"),
    (lambda d: (d / "locked.docx").write_bytes(b"\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1" + b"\0" * 600) and d / "locked.docx",
     "password-protected"),
    (lambda d: (d / "empty.md").write_text("   \n") and d / "empty.md", "No text could be read"),
    (lambda d: (d / "bin.txt").write_bytes(b"\x00\x01\x02binary") and d / "bin.txt", "not a text file"),
])
def test_problem_files_raise_one_line_errors(tmp_path, make, message):
    with pytest.raises(IngestError) as e:
        load(make(tmp_path))
    assert message in str(e.value) and "\n" not in str(e.value)


def test_expand_folders_and_reports_empty_ones(tmp_path):
    (tmp_path / "docs" / "sub").mkdir(parents=True)
    (tmp_path / "docs" / "a.md").write_text("# A\ntext")
    (tmp_path / "docs" / "sub" / "b.txt").write_text("text")
    (tmp_path / "docs" / "skip.xyz").write_text("x")
    (tmp_path / "docs" / ".hidden.md").write_text("x")
    (tmp_path / "empty").mkdir()
    files, problems = expand([tmp_path / "docs", tmp_path / "empty", tmp_path / "nope.pdf"])
    assert [f.name for f in files] == ["a.md", "b.txt"]
    assert any("contains no supported files" in p for p in problems) and any("not found" in p for p in problems)
