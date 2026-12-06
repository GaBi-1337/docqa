"""Markdown: sections start at ATX headings (`# Title`, `## Section`); fenced code is never a heading."""
from __future__ import annotations

import re
from pathlib import Path

from . import Document, Unit, register
from .text import read_text

_ATX = re.compile(r"^(#{1,6})\s+(.+?)\s*#*\s*$")
_FENCE = re.compile(r"^\s*(```|~~~)")


def split_headings(text: str) -> list[Unit]:
    """Units for text with `#` headings: one per heading (heading line included), plus any text before
    the first heading."""
    units: list[Unit] = []
    cur: list[str] = []
    head, level = None, 0
    fenced = False

    def flush():
        body = "\n".join(cur).strip("\n")
        if body.strip():
            units.append(Unit(text=body, heading=head, level=level))

    for line in text.splitlines():
        if _FENCE.match(line):
            fenced = not fenced
        m = None if fenced else _ATX.match(line)
        if m:
            flush()
            cur = [m.group(2).strip()]
            head, level = m.group(2).strip(), len(m.group(1))
        else:
            cur.append(line)
    flush()
    return units


def _strip_front_matter(text: str) -> str:
    if text.startswith("---\n"):
        end = text.find("\n---", 4)
        if end > 0:
            return text[end + 4:].lstrip("\n")
    return text


@register(".md", ".markdown")
def load(path: Path, ocr_fix=None, progress=None) -> Document:
    text = _strip_front_matter(read_text(path))
    units = split_headings(text)
    title = next((u.heading for u in units if u.level == 1), None) or path.stem
    return Document(source=path, title=title, kind="markdown", units=units)
