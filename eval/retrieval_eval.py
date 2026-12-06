"""Retrieval-only eval: do the top-k chunks cover the gold locations? No LLM involved.

    python eval/retrieval_eval.py --corpus docs/ --questions questions.jsonl --out eval/results/retrieval.md

For each answerable question and each retrieval setup, reports two counts out of the answerable questions:
  any@k  at least one gold location is in the top-k chunks
  all@k  every gold location is (questions whose answer spans two places need both)
"+related" adds the profile's related chunks to the top-k, as answering does (with the policy_manual
profile: memoranda naming a retrieved order).
"""
from __future__ import annotations

import argparse
from pathlib import Path

from common import add_corpus_args, chunk_keys, gold_keys, load_questions, open_corpus

KS = (3, 5, 10)
SETUPS = [  # (name, mode, query prompt, related lookup)
    ("bm25", "fts", None, False),
    ("dense/QA", "vector", "QuestionAnswering", False),
    ("dense/Search", "vector", "SearchQuery", False),
    ("hybrid/QA", "hybrid", "QuestionAnswering", False),
    ("hybrid/Search", "hybrid", "SearchQuery", False),
    ("hybrid/QA+related", "hybrid", "QuestionAnswering", True),
]


def main():
    ap = argparse.ArgumentParser()
    add_corpus_args(ap)
    ap.add_argument("--questions", required=True)
    ap.add_argument("--out", default="eval/results/retrieval.md")
    args = ap.parse_args()

    answerable = [q for q in load_questions(args.questions) if q["answerable"]]
    corpus = open_corpus(args)
    api = corpus.embedder.__class__.__name__ == "ApiEmbedder"   # no query prompts on the API path
    setups = [s for s in SETUPS if not (api and s[2] == "SearchQuery")]

    table, misses = [], {}
    for name, mode, prompt, related in setups:
        row = {"setup": name}
        for k in KS:
            any_hits = all_hits = 0
            for q in answerable:
                hits = corpus.search(q["question"], k=k, mode=mode, prompt_name=None if api else prompt)
                if related:
                    hits = hits + corpus.related(hits)
                found = set().union(*(chunk_keys(c) for c in hits)) if hits else set()
                gold = gold_keys(q, corpus)
                any_hits += bool(gold & found)
                ok = gold <= found
                all_hits += ok
                if not ok:
                    misses.setdefault((name, k), []).append(q["id"])
            row[f"any@{k}"] = any_hits
            row[f"all@{k}"] = all_hits
        table.append(row)

    n = len(answerable)
    cols = ["setup"] + [f"{m}@{k}" for k in KS for m in ("any", "all")]
    names = ", ".join(Path(s["path"]).name for s in corpus.sources())
    lines = [f"Retrieval on {names}: {len(corpus.chunks)} chunks; counts out of {n} answerable questions.", "",
             "| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for row in table:
        lines.append("| " + " | ".join(str(row[c]) for c in cols) + " |")
    lines += ["", "Questions missing a gold location (all@k):", ""]
    for (name, k), ids in misses.items():
        lines.append(f"- {name} @{k}: {', '.join(ids)}")
    report = "\n".join(lines)
    print(report)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(report + "\n")


if __name__ == "__main__":
    main()
