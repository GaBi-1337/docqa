"""Does the answer cache reuse only answers it should? No LLM calls.

    python eval/cache_check.py --corpus docs/ --cases cache-cases.json

The cases file is JSON: {"stored": [...], "must_miss": [...], "may_hit": [...]}. The stored questions are
cached, then the must-miss variants (same wording, different answer: another role, another number, another
kind of record) and the may-hit rephrasings are looked up. A wrong hit would hand back a cited answer to a
different question, so the exit status is 1 if any must-miss question hits.
"""
from __future__ import annotations

import argparse
import json
import sys
import tempfile
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")

from common import add_corpus_args, open_corpus  # noqa: E402

import numpy as np  # noqa: E402

from docqa.cache import AnswerCache  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    add_corpus_args(ap)
    ap.add_argument("--cases", required=True, help="JSON file with stored, must_miss and may_hit question lists")
    args = ap.parse_args()
    cases = json.loads(Path(args.cases).read_text())
    corpus = open_corpus(args)
    e = corpus.embedder
    top = lambda q: [c.uid for c in corpus.search(q)]  # noqa: E731
    with tempfile.TemporaryDirectory() as tmp:
        cache = AnswerCache("check", "check", "check", semantic=getattr(e, "calibrated", True), directory=Path(tmp))
        for q in cases["stored"]:
            cache.store(q, e.query(q), top(q), "answered", q, [])
        wrong = 0
        for label, qs in (("must miss", cases["must_miss"]), ("may hit", cases["may_hit"])):
            print(f"## {label}")
            for q in qs:
                v = e.query(q)
                hit = cache.lookup(q, v, top(q))
                sim = max(float(v @ np.asarray(x["vector"])) for x in cache.entries)
                if hit and label == "must miss":
                    wrong += 1
                print(f"  {'HIT ' if hit else 'miss'}  max similarity {sim:.3f}  {q}")
    print(f"wrong hits: {wrong}/{len(cases['must_miss'])}")
    sys.exit(1 if wrong else 0)


if __name__ == "__main__":
    main()
