"""Write the cited pages of an answer to a PDF with each quoted passage highlighted (PDF sources only)."""
from __future__ import annotations

import logging
import re
from pathlib import Path

import pymupdf

from .answer import Answer

log = logging.getLogger(__name__)


def _find(page: pymupdf.Page, quote: str) -> list[pymupdf.Quad]:
    """Quads covering the quote on the page. Tries the whole quote, then its ellipsis-separated pieces,
    then the opening and closing words of each piece (search_for can miss a long quote across odd breaks)."""
    pieces = [p.strip(" .,;:") for p in re.split(r"\.\.\.|…", quote) if p.strip(" .,;:")]
    quads: list[pymupdf.Quad] = []
    for piece in pieces:
        found = page.search_for(piece, quads=True)
        if not found:
            words = piece.split()
            if len(words) >= 8:
                found = page.search_for(" ".join(words[:6]), quads=True) + page.search_for(" ".join(words[-6:]), quads=True)
        quads.extend(found)
    return quads


def write(answer: Answer, out: Path, question: str) -> tuple[list[tuple[Path, list[int]]], list[str]]:
    """Write each cited PDF's cited pages, quotes highlighted. Returns ([(output path, pages whose passage
    could not be highlighted)], [names of cited non-PDF sources, which can't be highlighted]).
    With citations from several PDFs, each gets its own file: out-<file stem>.pdf."""
    by_source: dict[str, list] = {}
    for c in answer.citations:
        by_source.setdefault(c.chunk.source, []).append(c)
    pdfs = [s for s in by_source if s.lower().endswith(".pdf")]
    others = [Path(s).name for s in by_source if s not in pdfs]
    written = []
    for source in pdfs:
        dest = out if len(pdfs) == 1 else out.with_name(f"{out.stem}-{Path(source).stem}{out.suffix}")
        done = _write_one(by_source[source], source, dest, question)
        if done:
            written.append(done)
    return written, others


def _write_one(citations, pdf: str | Path, out: Path, question: str) -> tuple[Path, list[int]] | None:
    cites = [c for c in citations if c.page is not None]
    if not cites:
        return None
    src = pymupdf.open(pdf)
    pages = sorted({c.page for c in cites})
    missed = []
    for pno in pages:
        page = src[pno - 1]
        quads = [q for c in cites if c.page == pno for q in _find(page, c.quote)]
        if quads:
            annot = page.add_highlight_annot(quads)
            annot.set_info(title="docqa", content=question)
            annot.update()
        else:
            missed.append(pno)
            # scanned page (no text layer) or a quote split oddly: say so on the page instead of failing
            note = page.add_text_annot(pymupdf.Point(36, 36), "Cited passage (not highlightable on this page):\n"
                                       + "\n".join(c.quote for c in cites if c.page == pno))
            note.update()
    src.select([p - 1 for p in pages])          # keep only the cited pages
    out.parent.mkdir(parents=True, exist_ok=True)
    src.save(out, garbage=3, deflate=True)
    log.info("highlighted %s %s -> %s (missed %s)", Path(pdf).name, pages, out, missed)
    return out, missed
