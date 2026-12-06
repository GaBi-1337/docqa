"""Ask questions about one document (or one folder); answers cite their source, or say "I don't know".

    python chatbot.py handbook.pdf [--profile policy_manual] [--debug] [--highlight]

The original single-document interface, kept as a thin shim over the docqa CLI: it ingests the document
into its own index (under .cache/chatbot/, keyed by the path and profile) and starts a chat. For a corpus of
many documents, use `docqa ingest` and `docqa chat`.
"""
from __future__ import annotations

import argparse
import hashlib
import os
import sys
from pathlib import Path


def main(argv: list[str] | None = None) -> int:
    from docqa import config
    from docqa.cli import chat_loop, check_llm, describe, fail, progress, setup_logging

    ap = argparse.ArgumentParser(description="Ask questions about a document.")
    ap.add_argument("doc", help="path to the document (PDF, Markdown, text, DOCX or HTML), or a folder of them")
    ap.add_argument("--profile", default=os.environ.get("DOCQA_PROFILE") or None,
                    help="document profile, e.g. policy_manual (default: DOCQA_PROFILE, else none)")
    ap.add_argument("--debug", action="store_true", help="show retrieval and model details")
    ap.add_argument("--highlight", action="store_true",
                    help="write each answer's cited pages, passages highlighted, to out/answer-<n>.pdf")
    args = ap.parse_args(argv)
    log_file = setup_logging(config.CACHE_DIR / "logs", args.debug, "chatbot.log")

    import logging

    from docqa.corpus import Corpus, CorpusError
    from docqa.llm import LLMUnavailable
    from docqa.loaders import IngestError, check_file
    from docqa.loaders.pdf import open_pdf

    log = logging.getLogger("__main__")
    doc = Path(args.doc)
    try:
        if not doc.is_dir():
            check_file(doc)                     # cheap checks first: a bad path shouldn't wait for the model
            if doc.suffix.lower() == ".pdf":
                open_pdf(doc)
        llm = check_llm()                       # before a long ingestion, not after
        key = hashlib.sha256(f"{doc.resolve()}|{args.profile or 'default'}".encode()).hexdigest()[:16]
        corpus = Corpus.open(config.CACHE_DIR / "chatbot" / key, profile=args.profile, llm=llm)
        results = corpus.sync([doc], progress=progress)
        errors = [r for r in results if r.status == "error"]
        if errors:
            for r in errors[1:]:
                print(f"Error: {r.detail}", file=sys.stderr)
            return fail(errors[0].detail)
        corpus.embedder.query("warm-up")        # load the embedding model now, not on the first question
    except (IngestError, CorpusError) as e:
        return fail(str(e))
    except LLMUnavailable as e:
        return fail(f"{e}. Start the server or fix .env, then try again.")
    except KeyboardInterrupt:
        print(file=sys.stderr)
        return 130
    except Exception as e:                      # anything unexpected: one line here, the trace in the log
        log.exception("startup failed")
        return fail(f"{e} (details in {log_file})")

    ingested = [r for r in results if r.status != "removed"]
    what = describe(ingested[0], ocr=False) if len(ingested) == 1 else f"{len(ingested)} documents from {doc.name}"
    return chat_loop(corpus, f'Ingested {what}. Ask a question, or type "exit".', args.highlight, args.debug)


if __name__ == "__main__":
    sys.exit(main())
