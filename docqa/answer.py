"""Answer a question from retrieved chunks; every quote the model cites must appear verbatim in its chunk."""
from __future__ import annotations

import datetime
import logging
import os
import re
import uuid
from dataclasses import dataclass, field

from .chunk import Chunk
from .llm import LLM, LLMError, LLMUnavailable

log = logging.getLogger(__name__)

IDK = "I don't know."
OUT_OF_SCOPE = "I can't help with that request."
IDK_UNVERIFIED = (f"{IDK} I found a possible answer but couldn't match it to the document's text, so I'm not "
                  "giving it. Try rephrasing, or check the document directly.")

INTRO = "You answer questions about {subject} using only the numbered excerpts provided. You never use outside knowledge."
RULES = [
    '- If the excerpts do not state the answer, set "answerable" to false. In "answer", say in one sentence what the excerpts do say on the topic, if anything (for example, that the amount is set elsewhere). Do not guess.',
    "- Check that the rule you use applies to the exact situation asked about. Similar rules often cover different situations, and rules often have exceptions; apply any exception that fits.",
    "- For a calculation, show the working in one line.",
    '- Keep "answer" short: one to three sentences.',
    '- Support the answer with "citations". Each citation gives the excerpt "id" and a "quote" copied word for word from that excerpt: one sentence or phrase, exactly as written, no paraphrasing. Cite every excerpt your answer relies on.',
]
REPLY = """Reply with JSON only:
{"answerable": true or false, "answer": "...", "citations": [{"id": "...", "quote": "..."}]}"""


def system_prompt(profile=None) -> str:
    """The answering prompt without the date line. A profile names the documents and adds rule lines after
    the first rule; the policy-manual profile reproduces the original prompt byte for byte."""
    from .profiles import get_profile

    profile = profile or get_profile(None)
    rules = RULES[:1] + list(profile.prompt_rules) + RULES[1:]
    return INTRO.format(subject=profile.subject) + "\n\nRules:\n" + "\n".join(rules) + "\n\n" + REPLY


def date_line(profile=None) -> str:
    from .profiles import get_profile

    profile = profile or get_profile(None)
    return f"Today's date is {today()}.{profile.date_note}"


SYSTEM = system_prompt()


@dataclass
class Citation:
    chunk: Chunk
    page: int | None            # None for a source without pages: it is cited by section
    quote: str


@dataclass
class Answer:
    status: str                 # answered | not_in_document | unverified | error | out_of_scope | model_unavailable
    text: str                   # what the user sees, citations included
    answer: str = ""            # the model's answer text, without citations
    citations: list[Citation] = field(default_factory=list)
    detail: str = ""            # why it was rejected, for logs and the eval
    raw: dict | None = None
    question: str = ""          # the question as searched (a follow-up rewritten to stand alone)
    chunks: list[Chunk] = field(default_factory=list)   # what the model was shown
    cached: object | None = None                        # cache.Hit when the answer came from the cache

    def to_dict(self) -> dict:
        return {
            "question": self.question, "status": self.status, "text": self.text, "answer": self.answer,
            "citations": [{"source": c.chunk.source, "label": label(c.chunk), "page": c.page,
                           "section": c.chunk.section or None, "chunk_id": c.chunk.chunk_id, "quote": c.quote}
                          for c in self.citations],
            "retrieved": [{"source": c.source, "chunk_id": c.chunk_id, "pages": c.pages} for c in self.chunks],
            "cached": self.cached is not None, "detail": self.detail,
        }


_DASHES = str.maketrans({"‐": "-", "‑": "-", "‒": "-", "–": "-", "—": "-", "−": "-",
                         "‘": "'", "’": "'", "“": '"', "”": '"', " ": " "})


# OCR confuses these glyphs (a scanned "1. Return the form" reads "l. Return the form"). Folding them on both sides
# lets a quote that fixes the OCR still match; it can't admit a paraphrase, since the words must still match.
_OCR_FOLD = str.maketrans({"l": "1", "i": "1", "|": "1", "o": "0"})


def _normalise(text: str) -> tuple[str, list[int]]:
    """Lower-case, unify dashes/quotes, collapse whitespace, join words hyphenated across a line break.
    Returns the normalised text and, for each of its characters, the offset in the original."""
    out, idx = [], []
    i, n = 0, len(text)
    while i < n:
        ch = text[i].translate(_DASHES)
        if ch == "-" and i + 1 < n and text[i + 1] == "\n" and i > 0 and text[i - 1].isalpha():
            i += 2                      # "superse-\nded" -> "superseded"
            continue
        if ch.isspace():
            if out and out[-1] != " ":
                out.append(" ")
                idx.append(i)
            i += 1
            continue
        out.append(ch.lower().translate(_OCR_FOLD))
        idx.append(i)
        i += 1
    return "".join(out).strip(), idx


def locate(quote: str, chunk: Chunk) -> int | None:
    """Offset in chunk.text where the quote starts, or None if it isn't there verbatim.
    A quote may skip text with an ellipsis; each piece must then appear, in order, and be 3+ words."""
    hay, idx = _normalise(chunk.text)
    pieces = [p.strip(" .,;:") for p in re.split(r"\.\.\.|…", quote)]
    pieces = [p for p in pieces if p]
    if not pieces:
        return None
    pos, start = 0, None
    for piece in pieces:
        needle, _ = _normalise(piece)
        if len(pieces) > 1 and len(needle.split()) < 3:
            return None
        at = hay.find(needle, pos)
        if at < 0:
            return None
        if start is None:
            start = at
        pos = at + len(needle)
    return idx[start] if idx else 0


def label(chunk: Chunk, multi: bool = False) -> str:
    """The citation label: the chunk's doc_id (a profile's id, or the file name). In a corpus of several
    files, a profile id is prefixed by its file name, since the same id can occur in two files."""
    name = chunk.doc_id or ""
    if multi and chunk.source_name and name != chunk.source_name:
        name = f"{chunk.source_name} {name}".strip()
    return name


def _section_name(chunk: Chunk) -> str:
    return chunk.section


def format_citations(cites: list[Citation], multi: bool = False) -> str:
    """[label, p. N] for paged sources, [label, section S] for others; several pages or sections of one
    label are merged: [GO-120, pp. 11, 12; Memorandum 2030-01, p. 40]."""
    groups: dict[str, tuple[list[int], list[str]]] = {}
    for c in cites:
        pages, sections = groups.setdefault(label(c.chunk, multi), ([], []))
        if c.page is not None:
            if c.page not in pages:
                pages.append(c.page)
        elif c.chunk.section and _section_name(c.chunk) not in sections:
            sections.append(_section_name(c.chunk))
    parts = []
    for name, (pages, sections) in groups.items():
        pages.sort()
        where = []
        if pages:
            where.append(f"p. {pages[0]}" if len(pages) == 1 else "pp. " + ", ".join(map(str, pages)))
        if sections:
            where.append(("section " if len(sections) == 1 else "sections ") + "; ".join(sections))
        loc = ", ".join(where)
        parts.append(", ".join(x for x in (name, loc) if x))
    return "[" + "; ".join(parts) + "]"


def excerpt_ids(chunks: list[Chunk]) -> dict[str, Chunk]:
    """The id each excerpt is shown with: its chunk id, or "<file>:<chunk id>" when two files in the
    prompt share a chunk id."""
    counts: dict[str, int] = {}
    for c in chunks:
        counts[c.chunk_id] = counts.get(c.chunk_id, 0) + 1
    return {(c.chunk_id if counts[c.chunk_id] == 1 else f"{c.source_name}:{c.chunk_id}"): c for c in chunks}


def excerpts(chunks: list[Chunk], multi: bool = False) -> str:
    blocks = []
    for xid, c in excerpt_ids(chunks).items():
        pages = c.pages
        where = "" if not pages else f" (p. {pages[0]})" if len(pages) == 1 else f" (pp. {pages[0]}-{pages[-1]})"
        head = " ".join(x for x in (label(c, multi) or c.doc_id, c.title, f"- {c.section}" if c.section else "") if x)
        blocks.append(f"<excerpt id=\"{xid}\">\n{head}{where}\n{c.text}\n</excerpt>")
    return "\n\n".join(blocks)


def verify(data: dict, chunks: list[Chunk]) -> tuple[list[Citation], str]:
    by_id = excerpt_ids(chunks)
    cites, problems = [], []
    raw = data.get("citations") or []
    if not isinstance(raw, list):
        return [], "citations is not a list"
    for item in raw:
        if not isinstance(item, dict):
            problems.append(f"bad citation {item!r}")
            continue
        cid, quote = str(item.get("id", "")).strip(), str(item.get("quote", "")).strip()
        chunk = by_id.get(cid)
        if chunk is None:
            problems.append(f"unknown excerpt id {cid!r}")
            continue
        at = locate(quote, chunk)
        if at is None:
            problems.append(f"quote not found in {cid}: {quote!r}")
            continue
        cites.append(Citation(chunk, chunk.page_at(at), quote))
    return cites, "; ".join(problems)


def today() -> str:
    """Today's date for the prompt; DOCQA_TODAY pins it so eval runs are reproducible."""
    return os.environ.get("DOCQA_TODAY") or datetime.date.today().isoformat()


MAX_ATTEMPTS = 3   # a malformed reply (invalid JSON, cut off, empty answer) is retried this many times in all

UNAVAILABLE = ("Service temporarily unavailable: the answering service can't be reached right now. "
               "Please try again later.")
FAILED = ("Service temporarily unavailable: something went wrong while answering your question. "
          "Please try again later. (Reference: {ref}, in the log)")


def build_messages(question: str, chunks: list[Chunk], profile=None, multi: bool = False) -> list[dict]:
    return [
        {"role": "system", "content": system_prompt(profile) + "\n\n" + date_line(profile)},
        {"role": "user", "content": f"Excerpts:\n\n{excerpts(chunks, multi)}\n\nQuestion: {question}"},
    ]


def answer(llm: LLM, question: str, chunks: list[Chunk], profile=None, multi: bool = False) -> Answer:
    messages = build_messages(question, chunks, profile, multi)
    failures = []
    for attempt in range(1, MAX_ATTEMPTS + 1):
        try:
            # a reply cut off at the token limit gets a bigger budget next time; other failures get a plain retry
            data = llm.chat_json(messages, max_tokens=llm.max_tokens * attempt)
        except LLMUnavailable:
            raise
        except LLMError as e:
            failures.append(str(e))
            log.warning("malformed reply (attempt %d/%d): %s", attempt, MAX_ATTEMPTS, e)
            continue
        if not str(data.get("answer") or "").strip() and data.get("answerable") is not False:
            failures.append(f"empty answer: {str(data)[:200]}")
            log.warning("malformed reply (attempt %d/%d): empty answer", attempt, MAX_ATTEMPTS)
            continue
        return _judge_reply(data, chunks, multi)
    ref = uuid.uuid4().hex[:6]
    log.error("no usable reply after %d attempts [ref %s] for %r: %s", MAX_ATTEMPTS, ref, question, " | ".join(failures))
    return Answer("error", FAILED.format(ref=ref), detail=f"ref {ref}: " + " | ".join(failures))


def _judge_reply(data: dict, chunks: list[Chunk], multi: bool = False) -> Answer:
    text = str(data.get("answer") or "").strip()
    answerable = data.get("answerable")
    cites, problems = verify(data, chunks)

    if answerable is False or answerable == "false":
        # A plain "I don't know": no citation, since nothing cited supports an answer. The model's note on
        # what the document does say is kept in `answer` (log and follow-up context), not shown.
        return Answer("not_in_document", IDK, text, [], detail=problems, raw=data)
    if not cites:
        return Answer("unverified", IDK_UNVERIFIED, text, detail=problems or "no citations", raw=data)
    if problems:
        return Answer("unverified", IDK_UNVERIFIED, text, cites, detail=problems, raw=data)
    return Answer("answered", f"{text} {format_citations(cites, multi)}", text, cites, raw=data)
