"""PDF: text pages via PyMuPDF; image-only pages via RapidOCR.

The loader returns each page's raw text. Removing running headers and footers is left to the chunker
(`strip_running`, or a profile's own rule), because a running header can carry information a profile
uses, such as the section label printed at the top of every page.
"""
from __future__ import annotations

import logging
import re
from collections import Counter
from pathlib import Path

import numpy as np
import pymupdf

from . import Document, IngestError, Unit, register

log = logging.getLogger(__name__)

OCR_MIN_CHARS = 100   # a page with less extractable text than this is treated as an image
OCR_DPI = 300         # 200 dpi dropped a whole line on a scanned page; 300 reads it

FOOTER = re.compile(r"^\s*Page\s+\d+\s*$", re.I)
_PAGE_NO = re.compile(r"^\s*(?:Page\s+)?\d+(?:\s*(?:of|/)\s*\d+)?\s*$", re.I)


def fix_ocr_digits(text: str) -> str:
    """Fix the OCR's letter-for-digit confusions only where a digit is adjacent: l5th -> 15th, 2o30 -> 2030."""
    table = str.maketrans({"l": "1", "I": "1", "o": "0", "O": "0"})

    def fix(m: re.Match) -> str:
        return m.group(0).translate(table)

    # letters l/I/o/O that touch a digit on at least one side, inside a token
    return re.sub(r"(?<=\d)[lIoO]+|[lIoO]+(?=\d)", fix, text)


_ocr_engine = None


def _ocr(page: pymupdf.Page) -> str:
    global _ocr_engine
    if _ocr_engine is None:
        from rapidocr_onnxruntime import RapidOCR
        _ocr_engine = RapidOCR()
    pix = page.get_pixmap(dpi=OCR_DPI)
    img = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.h, pix.w, pix.n)
    if pix.n == 4:
        img = img[:, :, :3]
    result, _ = _ocr_engine(img)
    lines = [r[1] for r in (result or [])]
    return fix_ocr_digits("\n".join(lines))


def open_pdf(path: str | Path) -> pymupdf.Document:
    path = Path(path)
    if not path.exists():
        raise IngestError(f"File not found: {path}")
    if path.is_dir():
        raise IngestError(f"{path} is a directory, not a PDF file")
    try:
        with open(path, "rb") as fh:
            head = fh.read(1024)
    except OSError as e:
        raise IngestError(f"Cannot read {path}: {e.strerror}") from e
    if b"%PDF" not in head:
        raise IngestError(f"{path} is not a PDF file")
    try:
        doc = pymupdf.open(path)
    except Exception as e:  # pymupdf raises several types for damaged files
        raise IngestError(f"{path} could not be opened as a PDF (it may be damaged): {e}") from e
    if doc.needs_pass and not doc.authenticate(""):
        raise IngestError(f"{path} is password-protected; remove the password and try again")
    if doc.page_count == 0:
        raise IngestError(f"{path} has no pages")
    return doc


@register(".pdf")
def load(path: Path, ocr_fix=None, progress=None) -> Document:
    doc = open_pdf(path)
    units: list[Unit] = []
    ocr_failures = []
    for i, p in enumerate(doc):
        raw = p.get_text()
        used_ocr = False
        if len(raw.strip()) < OCR_MIN_CHARS and p.get_images():
            try:
                raw = _ocr(p)
                if ocr_fix:
                    raw = ocr_fix(raw)
                used_ocr = True
            except Exception as e:
                log.warning("OCR failed on page %d of %s: %s", i + 1, path.name, e)
                ocr_failures.append(i + 1)
        units.append(Unit(text=raw, page=i + 1, ocr=used_ocr))
        if progress:
            progress(i + 1, doc.page_count)
    if ocr_failures:
        log.warning("Could not read pages %s of %s; they are left out", ocr_failures, path.name)
    title = (doc.metadata or {}).get("title", "").strip() or path.stem
    return Document(source=path, title=title, kind="pdf", units=units, page_count=doc.page_count)


def _shape(line: str) -> str:
    return re.sub(r"\d+", "#", " ".join(line.split())).lower()


def strip_running(doc: Document, edge: int = 2) -> list[list[str]]:
    """Each page's lines without its running header and footer.

    A line within `edge` lines of the top or bottom of a page is running text when the same line (digits
    ignored, so "Page 3" matches "Page 4") sits at the top or bottom of at least half the pages, and of
    three or more. Bare page numbers ("7", "Page 7", "7 of 20") at the edges are dropped on any page."""
    pages = [[ln for ln in u.text.splitlines()] for u in doc.units]
    counts: Counter[str] = Counter()
    for lines in pages:
        nonblank = [ln for ln in lines if ln.strip()]
        counts.update({_shape(ln) for ln in nonblank[:edge] + nonblank[-edge:]})
    need = max(3, (len(pages) + 1) // 2)
    running = {s for s, n in counts.items() if n >= need}
    out = []
    for lines in pages:
        lines = list(lines)
        for _ in range(edge + 1):                       # top
            while lines and not lines[0].strip():
                lines.pop(0)
            if lines and (_shape(lines[0]) in running or _PAGE_NO.match(lines[0])):
                lines.pop(0)
        for _ in range(edge + 1):                       # bottom
            while lines and not lines[-1].strip():
                lines.pop()
            if lines and (_shape(lines[-1]) in running or _PAGE_NO.match(lines[-1])):
                lines.pop()
        out.append(lines)
    return out
