"""When the model is unreachable and nothing is cached: show the most relevant retrieved passages instead.

They are not an answer, and the output says so. Chunks the profile marks as priority come first (in the
policy-manual profile, memoranda that override an order, since the order shown alone can be out of date).
The sentences most similar to the question are shown, each with its citation.
"""
from __future__ import annotations

import re

from .answer import UNAVAILABLE
from .chunk import Chunk

MAX_CHUNKS = 3
SENTENCES_PER_CHUNK = 2

_STOP = set("""a an the of to in on for and or is are was were be been do does did can could may might must shall
should will would what when where who whom which why how if it its this that these those i my me we our you your
they their he she his her them about at by from with as into than then there not no any all each per after
before have has had""".split())
_WORD = re.compile(r"[a-z0-9$%][a-z0-9$%.,-]*")
_SPLIT = re.compile(r"(?<=[.;:])\s+|\n(?=[A-Z0-9])")


def _terms(text: str) -> set[str]:
    # crude stemming by 5-letter prefix: alcohol/alcoholic, carry/carrying, retain/retained
    return {w.strip(".,")[:5] for w in _WORD.findall(text.lower()) if w.strip(".,") not in _STOP and len(w) > 2}


def _sentences(chunk: Chunk) -> list[tuple[str, int]]:
    """(sentence, start offset) pairs, with the glued-on section heading blanked out."""
    flat = chunk.text.replace("\n", " ")
    if chunk.section:
        head = chunk.section.split(" (in ")[0].split(" ", 1)[-1]
        at = flat.find(head)
        if 0 <= at < 20:
            flat = " " * (at + len(head)) + flat[at + len(head):]
    out = []
    for m in re.finditer(r"[^.;]+(?:[.;]|$)", flat):
        sent = " ".join(m.group(0).split())
        if len(sent.split()) >= 4:
            out.append((sent, m.start()))
    return out


def _best_by_embedding(qvec, chunk: Chunk, embedder) -> list[tuple[str, int]]:
    sents = _sentences(chunk)
    if not sents:
        return []
    vecs = embedder.documents([f"title: none | text: {s}" for s, _ in sents])
    sims = vecs @ qvec
    order = sorted(range(len(sents)), key=lambda i: -sims[i])[:SENTENCES_PER_CHUNK]
    return [(sents[i][0], chunk.page_at(sents[i][1])) for i in sorted(order)]


def _best_sentences(question: str, chunk: Chunk) -> list[tuple[str, int]]:
    q = _terms(question)
    flat = chunk.text.replace("\n", " ")      # same length, so offsets still map to pages
    if chunk.section:                         # blank out the glued-on heading ("4.2 Conditions of ...")
        head = chunk.section.split(" (in ")[0]
        at = flat.find(head.split(" ", 1)[-1])
        if 0 <= at < 20:
            end = at + len(head.split(" ", 1)[-1])
            flat = " " * end + flat[end:]
    scored = []
    for m in re.finditer(r"[^.;]+(?:[.;]|$)", flat):
        sent = " ".join(m.group(0).split())
        if len(sent.split()) < 4:
            continue
        overlap = len(q & _terms(sent))
        if overlap >= 2:
            scored.append((overlap, m.start(), sent))
    scored.sort(key=lambda x: (-x[0], x[1]))
    return [(s, chunk.page_at(start)) for _, start, s in scored[:SENTENCES_PER_CHUNK]]


def _label(c: Chunk, page: int | None, multi: bool = False) -> str:
    from .answer import Citation, format_citations

    return format_citations([Citation(c, page, "")], multi)


def passages(question: str, hits: list[Chunk], superseding: list[Chunk], embedder=None, qvec=None,
             max_sentences: int = 5, priority=None, multi: bool = False) -> str:
    """The best sentences across all retrieved chunks (not just the top few: an answer can sit in the 10th
    chunk, behind a look-alike). Priority sentences (`priority(chunk)`, a profile hook) come first.
    Scored by embedding similarity when an embedder is given, otherwise by shared content words."""
    memo = priority or (lambda c: False)
    pool = superseding + [c for c in hits if c not in superseding]
    cands = []   # (is_memo, score, chunk, sentence, page)
    if embedder is not None and qvec is not None:
        flat = [(c, sent, start) for c in pool for sent, start in _sentences(c)]
        if flat:
            vecs = embedder.documents([f"title: none | text: {sent}" for _, sent, _ in flat])
            for (c, sent, start), v in zip(flat, vecs):
                cands.append((memo(c), float(v @ qvec), c, sent, c.page_at(start)))
    else:
        q = _terms(question)
        for c in pool:
            for sent, start in _sentences(c):
                overlap = len(q & _terms(sent))
                if overlap >= 2:
                    cands.append((memo(c), float(overlap), c, sent, c.page_at(start)))
    if not cands:
        return UNAVAILABLE
    cands.sort(key=lambda x: -x[1])
    best = [x for x in cands if x[0]][:2] + [x for x in cands if not x[0]][:max_sentences]
    best = sorted(best[:max_sentences], key=lambda x: (not x[0], -x[1]))
    lines = ["I can't reach the model, so I can't answer. These passages look most relevant; "
             "read them yourself, they are not an answer:"]
    for _, _, c, sent, page in best:
        lines.append(f"- \"{sent}\" {_label(c, page, multi)}")
    return "\n".join(lines)
