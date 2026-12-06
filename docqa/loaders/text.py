"""Plain text: `#` headings when the file has them (as in Markdown), otherwise blank-line paragraphs."""
from __future__ import annotations

import re
from pathlib import Path

from . import Document, IngestError, Unit, register


def read_text(path: Path) -> str:
    data = path.read_bytes()
    if b"\x00" in data[:4096]:
        raise IngestError(f"{path} is not a text file (it contains binary data)")
    for enc in ("utf-8-sig", "cp1252"):
        try:
            return data.decode(enc).replace("\r\n", "\n").replace("\r", "\n")
        except UnicodeDecodeError:
            continue
    return data.decode("latin-1").replace("\r\n", "\n")


@register(".txt", ".text")
def load(path: Path, ocr_fix=None, progress=None) -> Document:
    from .markdown import split_headings

    text = read_text(path)
    if re.search(r"^#{1,6}\s+\S", text, re.M):
        units = split_headings(text)
        title = next((u.heading for u in units if u.level == 1), None) or path.stem
    else:
        units = [Unit(text=p.strip("\n")) for p in re.split(r"\n\s*\n", text) if p.strip()]
        title = path.stem
    return Document(source=path, title=title, kind="text", units=units)
