"""Scale check: build a ~1,000-page PDF by repeating a source PDF, then time ingestion and retrieval.
No LLM calls.

    python eval/scale_test.py --doc handbook.pdf --copies 6 --question "What does section 4.2 require?"
"""
from __future__ import annotations

import argparse
import resource
import sys
import tempfile
import time
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pymupdf  # noqa: E402

from docqa.corpus import Corpus  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--doc", required=True)
    ap.add_argument("--copies", type=int, default=6)
    ap.add_argument("--profile")
    ap.add_argument("--question", default="What are the requirements in section 4.2?")
    args = ap.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        big = Path(tmp) / "big.pdf"
        out = pymupdf.open()
        src = pymupdf.open(args.doc)
        for _ in range(args.copies):
            out.insert_pdf(src)
        out.save(big)
        print(f"built {big.name}: {out.page_count} pages")
        t = time.time()
        corpus = Corpus.open(Path(tmp) / "index", profile=args.profile)
        res = corpus.add([big])
        build = time.time() - t
        t = time.time()
        corpus = Corpus.open(Path(tmp) / "index")
        reload = time.time() - t
        corpus.retrieve("warm-up")
        t = time.time()
        for _ in range(10):
            corpus.retrieve(args.question)
        query = (time.time() - t) / 10
        rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
        print(f"pages {res[0].pages}, chunks {len(corpus.chunks)}, device {corpus.embedder.device}")
        print(f"first ingestion {build:.0f}s, reopen {reload:.1f}s, retrieval {query * 1000:.0f} ms/question, "
              f"peak RSS {rss:.0f} MB")


if __name__ == "__main__":
    main()
