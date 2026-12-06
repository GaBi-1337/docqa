"""Shared by the eval scripts: open the corpus to evaluate, and read gold locations.

Questions file: one JSON object per line with `id`, `question`, `answerable`, `reference_answer`, and gold
locations as either
    "gold": [{"source": "handbook.pdf", "page": 12}, {"source": "notes.md", "section": "Rain Barrels"}]
or, for a corpus of one document,
    "pages": [12, 13]
A gold location is matched by file name and page, or by file name and section heading (a chunk's section
"Rain Barrels (in Watering Rules)" matches the heading "Rain Barrels").
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

Key = tuple[str, str, object]   # (file name, "p" | "s", page or section)


def add_corpus_args(ap) -> None:
    ap.add_argument("--corpus", nargs="+", metavar="PATH",
                    help="files or folders to evaluate on; indexed into --index (default: a cached index under "
                         ".cache/eval-index/ keyed by the paths and profile), unchanged files are reused")
    ap.add_argument("--index", help="an existing index folder (from docqa ingest), or where to build --corpus")
    ap.add_argument("--profile", help="document profile, e.g. policy_manual")
    ap.add_argument("--doc", help=argparse.SUPPRESS)   # the old flag: one document, same as --corpus DOC


def open_corpus(args, llm=None):
    from docqa import config
    from docqa.corpus import Corpus

    paths = list(args.corpus or []) + ([args.doc] if getattr(args, "doc", None) else [])
    if not paths and not args.index:
        raise SystemExit("give --corpus PATH... or --index DIR")
    index = args.index
    if not index:
        key = "|".join(sorted(str(Path(p).resolve()) for p in paths)) + f"|{args.profile or 'default'}"
        index = config.CACHE_DIR / "eval-index" / hashlib.sha256(key.encode()).hexdigest()[:16]
    corpus = Corpus.open(index, profile=args.profile, llm=llm)
    if paths:
        for r in corpus.sync(paths):
            if r.status == "error":
                raise SystemExit(f"Error: {r.detail}")
            if r.status in ("added", "updated"):
                print(f"indexed {Path(r.path).name}: {r.chunks} chunks", file=sys.stderr)
    if corpus.is_empty:
        raise SystemExit(f"the index at {index} is empty")
    return corpus


def load_questions(path: str, only: list[str] | None = None) -> list[dict]:
    qs = [json.loads(line) for line in open(path) if line.strip()]
    return [q for q in qs if not only or q["id"] in only]


def gold_keys(q: dict, corpus=None) -> set[Key]:
    if q.get("gold"):
        return {(g["source"], "p", g["page"]) if g.get("page") is not None else (g["source"], "s", g["section"])
                for g in q["gold"]}
    only = ""
    if corpus is not None:
        names = {Path(s["path"]).name for s in corpus.sources()}
        if len(names) > 1 and q.get("pages"):
            raise SystemExit(f"{q['id']}: 'pages' gold needs a one-document corpus; use 'gold' with a source")
        only = next(iter(names), "")
    return {(only, "p", p) for p in q.get("pages", [])}


def _section(s: str) -> str:
    return (s or "").split(" (in ")[0]


def chunk_keys(chunk) -> set[Key]:
    if chunk.pages:
        return {(chunk.source_name, "p", p) for p in chunk.pages}
    return {(chunk.source_name, "s", _section(chunk.section))}


def citation_key(c) -> Key:
    if c.page is not None:
        return (c.chunk.source_name, "p", c.page)
    return (c.chunk.source_name, "s", _section(c.chunk.section))


def key_str(k: Key) -> str:
    name, kind, where = k
    loc = f"p. {where}" if kind == "p" else f"section {where}"
    return f"{name} {loc}".strip()
