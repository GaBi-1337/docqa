"""Documents -> chunks that keep their source file, citation label, section and page spans.

Generic structure, for any document:
  * headings from the loader (Markdown `#`, DOCX heading styles, HTML h1-h6) -> one section per heading
  * numbered headings in a PDF ("3. Sales", "3.1 Farm Stand Prices")      -> one section per heading
  * no structure                                                         -> ~300-word windows
A section longer than ~300 words is split into overlapping windows; a near-empty heading ("4. Provisions"
directly followed by "4.1 ...") is folded into the next section. A profile can replace the split of a
document into labelled sub-documents (`Profile.doc_units`), e.g. one per policy, memo or glossary term.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

from .loaders import Document

CHUNKER_VERSION = "2"
MAX_WORDS = 300       # about 400 tokens
OVERLAP_WORDS = 40
MIN_WORDS = 12        # sections shorter than this are folded into the next one

HEADING = re.compile(r"^(\d+(?:\.\d+)*)\.?\s+([A-Z][^.:;]{0,60})$")

Span = tuple[int | None, int, int]   # (page or None, start, end) offsets into the chunk text
Line = tuple[int | None, str]        # (page or None, text)


@dataclass
class Chunk:
    chunk_id: str        # unique within its source file
    doc_id: str          # citation label: a profile's id ("GO-123"), else the file name; "" = cite by page only
    title: str
    section: str
    text: str
    spans: list[Span]
    refs: list[str] = field(default_factory=list)   # ids this chunk names (a profile hook), e.g. ["GO-123"]
    fallback: bool = False                           # no structure found: fixed-size window
    source: str = ""                                 # the file it came from (absolute path)

    @property
    def uid(self) -> str:
        """Unique across the corpus."""
        return f"{self.source}::{self.chunk_id}"

    @property
    def source_name(self) -> str:
        return Path(self.source).name if self.source else ""

    @property
    def pages(self) -> list[int]:
        return sorted({p for p, _, _ in self.spans if p is not None})

    def page_at(self, offset: int) -> int | None:
        for p, s, e in self.spans:
            if s <= offset < e:
                return p
        return self.spans[-1][0]

    def embed_text(self) -> str:
        head = f"{self.doc_id} {self.title}".strip()
        if self.section:
            head += f" - {self.section}"
        return f"title: {head} | text: {self.text}"

    def search_text(self) -> str:
        # what full-text search sees: IDs and headings as well as the body, so "GO-123" or a heading matches
        return f"{self.doc_id} {self.title} {self.section}\n{self.text}"

    def to_row(self) -> dict:
        return {
            "uid": self.uid, "source": self.source,
            "chunk_id": self.chunk_id, "doc_id": self.doc_id, "title": self.title, "section": self.section,
            "text": self.text, "spans": json.dumps(self.spans), "refs": json.dumps(self.refs),
            "pages": json.dumps(self.pages), "fallback": self.fallback,
        }

    @classmethod
    def from_row(cls, row: dict) -> "Chunk":
        return cls(chunk_id=row["chunk_id"], doc_id=row["doc_id"], title=row["title"], section=row["section"],
                   text=row["text"], spans=[tuple(s) for s in json.loads(row["spans"])],
                   refs=json.loads(row["refs"]), fallback=bool(row["fallback"]), source=row.get("source", ""))


@dataclass
class SubDoc:
    """A labelled part of a document, chunked as one unit of citation.

    split: "numbered"  split at numbered headings (HEADING), folding near-empty ones
           "sections"  `sections` already holds (section, lines) pairs; near-empty ones are folded
           "none"      one section (`section`), windowed if long
           "windows"   no structure: fixed-size windows, cited by page
    """
    doc_id: str
    title: str
    lines: list[Line] = field(default_factory=list)
    split: str = "none"
    section: str = ""
    own_id: str | None = None          # left out of the chunk's refs (a document doesn't refer to itself)
    sections: list[tuple[str, list[Line]]] = field(default_factory=list)


def _assemble(lines: list[Line]) -> tuple[str, list[Span]]:
    parts, spans, pos = [], [], 0
    for page, text in lines:
        start = pos
        parts.append(text)
        pos += len(text) + 1
        if spans and spans[-1][0] == page:
            spans[-1] = (page, spans[-1][1], pos - 1)
        else:
            spans.append((page, start, pos - 1))
    return "\n".join(parts), spans


def _windows(lines: list[Line]) -> list[list[Line]]:
    """Split a list of lines into ~MAX_WORDS windows with OVERLAP_WORDS overlap, at line boundaries."""
    lines = _split_long_lines(lines)
    counts = [len(t.split()) for _, t in lines]
    if sum(counts) <= MAX_WORDS:
        return [lines]
    out, start = [], 0
    while start < len(lines):
        end, words = start, 0
        while end < len(lines) and (words + counts[end] <= MAX_WORDS or end == start):
            words += counts[end]
            end += 1
        out.append(lines[start:end])
        if end >= len(lines):
            break
        back, ov = end, 0
        while back > start + 1 and ov < OVERLAP_WORDS:
            back -= 1
            ov += counts[back]
        start = back if back > start else end
    return out


def _split_long_lines(lines: list[Line], limit: int = 100) -> list[Line]:
    """Text without line breaks (some PDFs, some OCR output) would otherwise make one giant window."""
    out: list[Line] = []
    for page, text in lines:
        words = text.split()
        if len(words) <= limit:
            out.append((page, text))
        else:
            out.extend((page, " ".join(words[i:i + limit])) for i in range(0, len(words), limit))
    return out


def _no_refs(text: str) -> list[str]:
    return []


class Builder:
    def __init__(self, refs: Callable[[str], list[str]] = _no_refs):
        self.chunks: list[Chunk] = []
        self.ids: dict[str, int] = {}
        self.refs = refs

    def add(self, doc_id: str, title: str, section: str, lines: list[Line], fallback=False, own_id: str | None = None):
        lines = [(p, t) for p, t in lines if t.strip()]
        if sum(len(t.split()) for _, t in lines) < 3:   # a bare heading
            return
        for part in _windows(lines):
            text, spans = _assemble(part)
            base = f"{doc_id}#{section.split(' ')[0] if section else 'top'}"
            n = self.ids.get(base, 0)
            self.ids[base] = n + 1
            refs = [r for r in self.refs(text) if r != own_id]
            self.chunks.append(Chunk(f"{base}.{n}", doc_id, title, section, text, spans, refs, fallback))

    def windows(self, doc_id: str, title: str, lines: list[Line]):
        """No recognised structure: fixed-size windows, cited by page (or by file, without pages)."""
        for part in _windows([(p, t) for p, t in lines if t.strip()]):
            if not part:
                continue
            text, spans = _assemble(part)
            first = spans[0][0]
            cid = f"p{first}#{len(self.chunks)}" if not doc_id else f"{doc_id}#p{first or 0}.{len(self.chunks)}"
            self.chunks.append(Chunk(cid, doc_id, title, "", text, spans, self.refs(text), True))


def fold(sections: list[tuple[str, list[Line]]]) -> list[tuple[str, list[Line]]]:
    """A heading with almost no text of its own ("4. Provisions" directly followed by "4.1 ...") is folded
    into the next section rather than kept as a near-empty chunk."""
    merged: list[tuple[str, list[Line]]] = []
    carry: list[Line] = []
    for i, (section, sec_lines) in enumerate(sections):
        sec_lines = carry + sec_lines
        carry = []
        words = sum(len(t.split()) for _, t in sec_lines)
        if section and words < MIN_WORDS and i + 1 < len(sections):
            carry = sec_lines
            continue
        merged.append((section, sec_lines))
    return merged


def numbered_sections(lines: list[Line]) -> list[tuple[str, list[Line]]]:
    sections: list[tuple[str, list[Line]]] = [("", [])]
    parent = ""
    for page, text in lines:
        m = HEADING.match(text.strip())
        if m:
            num, name = m.groups()
            label = f"{num} {name.strip()}"
            if "." not in num:
                parent = label
                sections.append((label, [(page, text)]))
            else:
                sections.append((f"{label} (in {parent})" if parent else label, [(page, text)]))
        else:
            sections[-1][1].append((page, text))
    return sections


def has_numbered_headings(lines: list[Line]) -> bool:
    return any(HEADING.match(t.strip()) for _, t in lines)


def emit(b: Builder, sd: SubDoc) -> None:
    if sd.split == "numbered":
        for section, sec_lines in fold(numbered_sections(sd.lines)):
            b.add(sd.doc_id, sd.title, section, sec_lines, own_id=sd.own_id)
    elif sd.split == "sections":
        for section, sec_lines in fold(sd.sections):
            b.add(sd.doc_id, sd.title, section, sec_lines, own_id=sd.own_id)
    elif sd.split == "windows":
        b.windows(sd.doc_id, sd.title, sd.lines)
    else:
        b.add(sd.doc_id, sd.title, sd.section, sd.lines, own_id=sd.own_id)


def generic_units(doc: Document) -> list[SubDoc]:
    """The default split: the whole file is one sub-document, labelled with the file name."""
    name = doc.source.name
    if doc.kind == "pdf":
        from .loaders.pdf import strip_running

        lines = [(u.page, ln) for u, page_lines in zip(doc.units, strip_running(doc)) for ln in page_lines]
        if has_numbered_headings(lines):
            return [SubDoc(name, doc.title, lines, "numbered")]
        return [SubDoc(name, doc.title, lines, "windows")]
    if not any(u.heading for u in doc.units):
        return [SubDoc(name, doc.title, [(u.page, ln) for u in doc.units for ln in u.text.splitlines()], "none")]
    sections: list[tuple[str, list[Line]]] = []
    stack: list[tuple[int, str]] = []      # open headings (level, text)
    for u in doc.units:
        lines = [(u.page, ln) for ln in u.text.splitlines()]
        if not u.heading:
            sections.append(("", lines))
            continue
        while stack and stack[-1][0] >= u.level:
            stack.pop()
        parent = next((h for lvl, h in reversed(stack) if not (lvl == 1 and h == doc.title)), None)
        stack.append((u.level, u.heading))
        sections.append((f"{u.heading} (in {parent})" if parent else u.heading, lines))
    return [SubDoc(name, doc.title, split="sections", sections=sections)]


def chunk_document(doc: Document, profile=None) -> list[Chunk]:
    from .profiles import get_profile

    profile = profile or get_profile(None)
    subdocs = profile.doc_units(doc)
    if subdocs is None:
        subdocs = generic_units(doc)
    b = Builder(profile.refs)
    for sd in subdocs:
        emit(b, sd)
    src = str(Path(doc.source).resolve())
    for c in b.chunks:
        c.source = src
    return b.chunks
