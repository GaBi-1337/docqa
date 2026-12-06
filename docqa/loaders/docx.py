"""Word .docx via python-docx: sections start at paragraphs styled "Heading n" (or "Title"); tables are read
row by row, cells separated by " | "."""
from __future__ import annotations

import re
import zipfile
from pathlib import Path

from . import Document, IngestError, Unit, register

_OLE = b"\xd0\xcf\x11\xe0"   # Compound File: an encrypted .docx, or an old binary .doc


def _blocks(document):
    """Paragraphs and tables in body order, as (style name, text) pairs."""
    from docx.table import Table
    from docx.text.paragraph import Paragraph

    for child in document.element.body.iterchildren():
        tag = child.tag.rsplit("}", 1)[-1]
        if tag == "p":
            p = Paragraph(child, document)
            yield (p.style.name if p.style is not None else ""), p.text
        elif tag == "tbl":
            for row in Table(child, document).rows:
                cells = []
                for cell in row.cells:
                    t = " ".join(cell.text.split())
                    if t and (not cells or cells[-1] != t):    # merged cells repeat their text
                        cells.append(t)
                if cells:
                    yield "", " | ".join(cells)


@register(".docx")
def load(path: Path, ocr_fix=None, progress=None) -> Document:
    try:
        import docx
    except ImportError as e:
        raise IngestError("Reading .docx files needs python-docx: pip install python-docx") from e
    with open(path, "rb") as fh:
        head = fh.read(8)
    if head.startswith(_OLE):
        raise IngestError(f"{path} is password-protected or an old binary .doc; "
                          "remove the password or save it as .docx and try again")
    if not zipfile.is_zipfile(path):
        raise IngestError(f"{path} is not a .docx file (it may be damaged)")
    try:
        document = docx.Document(str(path))
    except Exception as e:
        raise IngestError(f"{path} could not be opened as a .docx (it may be damaged): {e}") from e

    units: list[Unit] = []
    cur: list[str] = []
    head, level = None, 0
    title = (document.core_properties.title or "").strip()

    def flush():
        if any(t.strip() for t in cur):
            units.append(Unit(text="\n".join(cur).strip("\n"), heading=head, level=level))

    for style, text in _blocks(document):
        m = re.match(r"Heading\s*(\d)", style or "")
        if (m or style == "Title") and text.strip():
            flush()
            head, level = text.strip(), (int(m.group(1)) if m else 1)
            cur = [head]
            if style == "Title" and not title:
                title = head
        elif text.strip():
            cur.append(text)
    flush()
    if not title:
        title = next((u.heading for u in units if u.level == 1), None) or path.stem
    return Document(source=path, title=title, kind="docx", units=units)
