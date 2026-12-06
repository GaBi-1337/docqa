"""HTML via the standard library's html.parser: sections start at h1-h6; script, style and similar
non-content elements are skipped."""
from __future__ import annotations

from html.parser import HTMLParser
from pathlib import Path

from . import Document, Unit, register
from .text import read_text

_SKIP = {"script", "style", "noscript", "template", "svg", "head"}
_BLOCK = {"p", "div", "li", "tr", "br", "section", "article", "header", "footer", "main", "aside", "blockquote",
          "pre", "table", "ul", "ol", "dl", "dt", "dd", "hr", "nav", "form", "figure", "figcaption", "caption"}
_HEADINGS = {f"h{i}": i for i in range(1, 7)}


class _Parser(HTMLParser):
    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.units: list[Unit] = []
        self.lines: list[str] = []
        self.buf: list[str] = []
        self.head: str | None = None
        self.level = 0
        self.skip = 0
        self.in_title = False
        self.title = ""
        self.heading_level = 0       # inside an h1-h6: its level
        self.heading_buf: list[str] = []

    def _line(self):
        text = " ".join("".join(self.buf).split())
        if text:
            self.lines.append(text)
        self.buf = []

    def _flush(self):
        self._line()
        if any(ln.strip() for ln in self.lines):
            self.units.append(Unit(text="\n".join(self.lines), heading=self.head, level=self.level))
        self.lines = []

    def handle_starttag(self, tag, attrs):
        if tag == "title":
            self.in_title = True
        if tag in _SKIP:
            self.skip += 1
        elif tag in _HEADINGS and not self.skip:
            self._flush()
            self.heading_level, self.heading_buf = _HEADINGS[tag], []
        elif tag in ("td", "th"):
            self.buf.append(" | " if "".join(self.buf).strip() else "")
        elif tag in _BLOCK:
            self._line()

    def handle_endtag(self, tag):
        if tag == "title":
            self.in_title = False
        if tag in _SKIP:
            self.skip = max(0, self.skip - 1)
        elif tag in _HEADINGS and self.heading_level and not self.skip:
            text = " ".join("".join(self.heading_buf).split())
            if text:
                self.head, self.level = text, self.heading_level
                self.lines = [text]
            self.heading_level = 0
        elif tag in _BLOCK:
            self._line()

    def handle_data(self, data):
        if self.in_title:
            self.title += data
        if self.skip:
            return
        (self.heading_buf if self.heading_level else self.buf).append(data)


@register(".html", ".htm")
def load(path: Path, ocr_fix=None, progress=None) -> Document:
    p = _Parser()
    p.feed(read_text(path))
    p.close()
    p._flush()
    title = " ".join(p.title.split()) or next((u.heading for u in p.units if u.level == 1), None) or path.stem
    return Document(source=path, title=title, kind="html", units=p.units)
