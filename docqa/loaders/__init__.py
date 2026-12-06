"""File loaders, one module per format, registered by file extension.

Every loader returns a `Document`: the file's units of text in reading order. A unit is a page (PDF) or a
section under a heading (Markdown, DOCX, HTML) or a paragraph (plain text). Formats without pages cite by
section instead.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable


class IngestError(Exception):
    """A document problem to report to the user in one line."""


@dataclass
class Unit:
    text: str
    page: int | None = None       # 1-based page number; None for formats without pages
    heading: str | None = None    # the heading this unit starts with, if any
    level: int = 0                # heading level (1 = top), 0 when there is no heading
    ocr: bool = False             # the text came from OCR


@dataclass
class Document:
    source: Path
    title: str
    kind: str                     # pdf | markdown | text | docx | html
    units: list[Unit] = field(default_factory=list)
    page_count: int | None = None

    @property
    def paged(self) -> bool:
        return self.page_count is not None

    @property
    def ocr_pages(self) -> list[int]:
        return [u.page for u in self.units if u.ocr and u.page is not None]


Loader = Callable[..., Document]
_LOADERS: dict[str, Loader] = {}


def register(*extensions: str):
    def wrap(fn: Loader) -> Loader:
        for ext in extensions:
            _LOADERS[ext.lower()] = fn
        return fn
    return wrap


def supported() -> list[str]:
    _ensure_loaded()
    return sorted(_LOADERS)


def is_supported(path: str | Path) -> bool:
    _ensure_loaded()
    return Path(path).suffix.lower() in _LOADERS


_loaded = False


def _ensure_loaded():
    global _loaded
    if not _loaded:
        _loaded = True
        from . import docx, html, markdown, pdf, text  # noqa: F401  (each registers itself)


def check_file(path: str | Path) -> Path:
    """The checks every format shares: the path exists, is a file, is readable, has a supported type."""
    _ensure_loaded()
    path = Path(path)
    if not path.exists():
        raise IngestError(f"File not found: {path}")
    if path.is_dir():
        raise IngestError(f"{path} is a directory, not a file")
    try:
        with open(path, "rb"):
            pass
    except OSError as e:
        raise IngestError(f"Cannot read {path}: {e.strerror}") from e
    if path.suffix.lower() not in _LOADERS:
        raise IngestError(f"{path} has an unsupported file type ({path.suffix or 'no extension'}); "
                          f"supported: {', '.join(supported())}")
    return path


def load(path: str | Path, ocr_fix: Callable[[str], str] | None = None, progress=None) -> Document:
    """Load one file. `ocr_fix` post-processes OCR text (a profile hook); `progress(done, total)` reports pages."""
    path = check_file(path)
    doc = _LOADERS[path.suffix.lower()](path, ocr_fix=ocr_fix, progress=progress)
    if not any(u.text.strip() for u in doc.units):
        raise IngestError(f"No text could be read from {path}" + (", even with OCR" if doc.kind == "pdf" else ""))
    return doc


def expand(paths: list[str | Path]) -> tuple[list[Path], list[str]]:
    """Files to ingest from files and directories (recursively), plus a problem line for each path that
    gives nothing: a missing path, or a directory with no supported files. Hidden files are skipped."""
    _ensure_loaded()
    files: list[Path] = []
    problems: list[str] = []
    for p in map(Path, paths):
        if p.is_dir():
            found = sorted(f for f in p.rglob("*") if f.is_file() and f.suffix.lower() in _LOADERS
                           and not any(part.startswith(".") for part in f.relative_to(p).parts))
            if not found:
                problems.append(f"{p} contains no supported files ({', '.join(supported())})")
            files.extend(found)
        elif not p.exists():
            problems.append(f"File not found: {p}")
        else:
            files.append(p)
    seen, out = set(), []
    for f in files:
        key = f.resolve()
        if key not in seen:
            seen.add(key)
            out.append(f)
    return out, problems
