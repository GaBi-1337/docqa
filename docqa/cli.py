"""The command line.

    docqa ingest PATH... [--index DIR] [--profile P] [--sync] [--rebuild]
    docqa remove PATH... [--index DIR]
    docqa sources [--index DIR]
    docqa chat [--index DIR] [--highlight] [--debug]
    docqa ask "question" [--index DIR] [--json]

The index defaults to ./.docqa (or DOCQA_INDEX); the profile to the index's own (or DOCQA_PROFILE for a new
index). Every error is one line on stderr and a non-zero exit; full traces go to the log in the index folder.
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import uuid
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")

from . import config  # noqa: E402,F401  (loads .env before anything reads the environment)

log = logging.getLogger("docqa.cli")


def setup_logging(log_dir: Path, debug: bool, name: str = "docqa.log") -> Path:
    log_dir.mkdir(parents=True, exist_ok=True)
    log_file = log_dir / name
    root = logging.getLogger()
    root.setLevel(logging.DEBUG)
    fh = logging.FileHandler(log_file, encoding="utf-8")
    fh.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s"))
    fh.setLevel(logging.DEBUG)
    root.addHandler(fh)
    console = logging.StreamHandler(sys.stderr)
    console.setFormatter(logging.Formatter("%(levelname)s: %(message)s"))
    console.setLevel(logging.DEBUG if debug else logging.WARNING)
    console.addFilter(lambda r: r.name.startswith(("docqa", "__main__")) or r.levelno >= logging.ERROR)
    root.addHandler(console)
    for noisy in ("httpx", "httpcore", "openai", "urllib3", "sentence_transformers", "transformers", "filelock"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
    return log_file


def fail(msg: str) -> int:
    print(f"Error: {msg}", file=sys.stderr)
    return 1


def progress(path: Path, done: int, total: int) -> None:
    if sys.stderr.isatty():
        print(f"\rReading {path.name}: page {done}/{total}", end="" if done < total else "\n", file=sys.stderr,
              flush=True)


def describe(r, ocr: bool = True) -> str:
    """'garden.md (4 chunks)' / 'manual.pdf (172 pages)' for an ingest result."""
    name = Path(r.path).name
    size = (f"{r.pages} page{'s' if r.pages != 1 else ''}" if r.pages is not None
            else f"{r.chunks} chunk{'s' if r.chunks != 1 else ''}")
    ocr = f", {len(r.ocr_pages)} read with OCR" if ocr and r.ocr_pages else ""
    return f"{name} ({size}{ocr})"


def report(results) -> int:
    """Print one line per file; exit status 1 if any file failed."""
    verbs = {"added": "Ingested", "updated": "Re-ingested", "unchanged": "Unchanged", "removed": "Removed"}
    bad = 0
    for r in results:
        if r.status == "error":
            bad += 1
            print(f"Error: {r.detail}", file=sys.stderr)
        elif r.status == "removed":
            print(f"Removed {Path(r.path).name}")
        else:
            print(f"{verbs[r.status]} {describe(r)}")
    return 1 if bad else 0


def open_corpus(args, rebuild: bool = False):
    from .corpus import Corpus
    profile = args.profile or None
    index = Path(args.index)
    if profile is None and not (index / "manifest.json").exists():
        profile = os.environ.get("DOCQA_PROFILE") or None     # only for a new index
    return Corpus.open(index, profile=profile, rebuild=rebuild)


def check_llm():
    from .llm import LLM
    llm = LLM(config.llm_settings())
    llm.check()                         # before anything slow
    return llm


# ------------------------------------------------------------------ the interactive loop

def chat_loop(corpus, banner: str, highlight: bool = False, debug: bool = False) -> int:
    from .answer import FAILED, UNAVAILABLE
    from .llm import LLMUnavailable

    history: list[tuple[str, str]] = []
    answered = 0
    print(banner)
    while True:
        try:
            question = input(">>> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return 0
        if not question:
            continue
        if question.lower() in ("exit", "quit"):
            return 0
        try:
            a = corpus.ask(question, history=history, use_cache=True, offline_fallback=True)
        except LLMUnavailable as e:
            log.warning("model unavailable: %s", e)
            print(UNAVAILABLE)
            continue
        except KeyboardInterrupt:
            print("(cancelled)")
            continue
        except Exception:
            ref = uuid.uuid4().hex[:6]
            log.exception("question failed [ref %s]", ref)
            print(FAILED.format(ref=ref))      # the trace goes to the log, the reference ties the two together
            continue
        if a.question != question:
            log.info("standalone question: %s", a.question)
        if debug:
            for c in a.chunks:
                print(f"  [retrieved] {c.source_name} {c.chunk_id} pp. {c.pages}", file=sys.stderr)
            if a.detail:
                print(f"  [{a.status}] {a.detail}", file=sys.stderr)
        log.info("Q: %s | status=%s | %s | %s", a.question, a.status, a.text, a.detail)
        print(a.text)
        if highlight and a.citations:
            answered += 1
            show_highlight(a, Path("out") / f"answer-{answered}.pdf")
        if a.status not in ("model_unavailable", "out_of_scope"):
            history.append((a.question, a.answer or a.text))
            history = history[-10:]


def show_highlight(a, out: Path) -> None:
    try:
        from .highlight import write
        written, others = write(a, out, a.question)
        for path, missed in written:
            note = (f" (pages {', '.join(map(str, missed))} are scanned or couldn't be matched; the passage is "
                    "noted instead)") if missed else ""
            print(f"  Highlighted: {path}{note}")
        if others:
            print(f"  (Not highlighted: {', '.join(others)}; highlighting is PDF-only)")
    except Exception as e:
        log.exception("highlighting failed")
        print(f"  (Could not write the highlighted PDF: {e})")


def corpus_banner(corpus) -> str:
    files = corpus.sources()
    pages = sum(f.get("pages") or 0 for f in files)
    what = f"{len(files)} document{'s' if len(files) != 1 else ''}" + (f", {pages} pages" if pages else "")
    return f'Ready: {what} in {corpus.path}. Ask a question, or type "exit".'


# ------------------------------------------------------------------ commands

def cmd_ingest(args) -> int:
    corpus = open_corpus(args, rebuild=args.rebuild)
    fn = corpus.sync if args.sync else corpus.add
    return report(fn(args.paths, progress=progress))


def cmd_remove(args) -> int:
    return report(open_corpus(args).remove(args.paths))


def cmd_sources(args) -> int:
    corpus = open_corpus(args)
    files = corpus.sources()
    if not files:
        print(f"The index at {corpus.path} is empty.")
        return 0
    print(f"{len(files)} documents in {corpus.path} (profile {corpus.profile.name}, embeddings {corpus.manifest['embed_model']}):")
    for f in files:
        size = f"{f['pages']} pages" if f.get("pages") is not None else f"{f['chunks']} chunks"
        print(f"  {f['path']}  [{f['kind']}, {size}]")
    return 0


def cmd_chat(args) -> int:
    corpus = open_corpus(args)
    corpus._require()
    corpus.llm = check_llm()
    corpus.embedder.query("warm-up")          # load the embedding model now, not on the first question
    return chat_loop(corpus, corpus_banner(corpus), args.highlight, args.debug)


def cmd_ask(args) -> int:
    from .answer import FAILED, UNAVAILABLE
    from .llm import LLMUnavailable

    corpus = open_corpus(args)
    corpus._require()
    try:
        a = corpus.ask(args.question, use_cache=not args.no_cache, offline_fallback=True)
    except LLMUnavailable as e:
        log.warning("model unavailable: %s", e)
        return fail(UNAVAILABLE)
    except Exception:
        ref = uuid.uuid4().hex[:6]
        log.exception("question failed [ref %s]", ref)
        return fail(FAILED.format(ref=ref))
    if args.json:
        print(json.dumps(a.to_dict(), indent=1))
    else:
        print(a.text)
        if args.highlight and a.citations:
            show_highlight(a, Path("out") / "answer.pdf")
    return 0 if a.status not in ("error", "model_unavailable") else 1


def build_parser() -> argparse.ArgumentParser:
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--index", default=os.environ.get("DOCQA_INDEX") or ".docqa",
                        help="index folder (default: ./.docqa, or DOCQA_INDEX)")
    common.add_argument("--profile", help="document profile, e.g. policy_manual (default: the index's own; "
                                          "DOCQA_PROFILE for a new index)")
    common.add_argument("--debug", action="store_true", help="show retrieval and model details")

    ap = argparse.ArgumentParser(prog="docqa", description="Ask questions about a folder of documents; "
                                 "answers quote and cite their sources, or say \"I don't know\".")
    sub = ap.add_subparsers(dest="command", required=True)
    p = sub.add_parser("ingest", parents=[common], help="index files and folders (unchanged files are skipped)")
    p.add_argument("paths", nargs="+")
    p.add_argument("--sync", action="store_true", help="also drop indexed files under these paths that no longer exist")
    p.add_argument("--rebuild", action="store_true", help="empty the index first (needed to change profile or embedding model)")
    p.set_defaults(fn=cmd_ingest)
    p = sub.add_parser("remove", parents=[common], help="drop files or folders from the index")
    p.add_argument("paths", nargs="+")
    p.set_defaults(fn=cmd_remove)
    p = sub.add_parser("sources", parents=[common], help="list the indexed files")
    p.set_defaults(fn=cmd_sources)
    p = sub.add_parser("chat", parents=[common], help="interactive questions, with follow-ups")
    p.add_argument("--highlight", action="store_true",
                   help="write each answer's cited PDF pages, passages highlighted, to out/answer-<n>.pdf")
    p.set_defaults(fn=cmd_chat)
    p = sub.add_parser("ask", parents=[common], help="answer one question")
    p.add_argument("question")
    p.add_argument("--json", action="store_true", help="print the answer, citations and retrieved chunks as JSON")
    p.add_argument("--no-cache", action="store_true", help="don't reuse or store cached answers")
    p.add_argument("--highlight", action="store_true", help="write the cited PDF pages to out/answer.pdf")
    p.set_defaults(fn=cmd_ask)
    return ap


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    log_file = setup_logging(Path(args.index), args.debug)
    from .corpus import CorpusError
    from .llm import LLMUnavailable
    from .loaders import IngestError

    try:
        return args.fn(args)
    except (CorpusError, IngestError) as e:
        return fail(str(e))
    except LLMUnavailable as e:
        return fail(f"{e}. Start the server or fix .env, then try again.")
    except KeyboardInterrupt:
        print(file=sys.stderr)
        return 130
    except Exception as e:                  # anything unexpected: one line here, the trace in the log
        log.exception("%s failed", args.command)
        return fail(f"{e} (details in {log_file})")


if __name__ == "__main__":
    sys.exit(main())
