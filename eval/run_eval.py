"""End-to-end eval on a questions file (see eval/common.py for the format and gold locations).

    python eval/run_eval.py --corpus docs/ --questions questions.jsonl --repeats 3 --tag mine
    python eval/run_eval.py --index .docqa --questions questions.jsonl --tag mine

Every question is asked on its own (no conversation history). Metrics, as counts:
  retrieval   every gold location is among the chunks given to the model          (answerable questions)
  correct     answerable: the judge model rates the answer correct against the reference answer;
              unanswerable: the system said "I don't know" and the judge finds no invented claim  (all)
  cited gold  the reply cites at least one gold location / every gold location   (answerable questions)
  abstention  "I don't know" on unanswerable questions (good) and on answerable ones (bad)
The judge is a separate call with its own prompt and no access to the system's context (JUDGE_* in .env).
Writes <out>/results.jsonl (everything needed to re-grade by hand) and summary.md; <out> defaults to
eval/results/<tag>.
"""
from __future__ import annotations

import argparse
import json
import re
import time
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")

from common import add_corpus_args, chunk_keys, citation_key, gold_keys, key_str, load_questions, open_corpus  # noqa: E402

from docqa import config  # noqa: E402
from docqa.llm import LLM, LLMError  # noqa: E402
from docqa.retrieve import DEFAULT_K  # noqa: E402

JUDGE = """You grade answers from a document question-answering system against a reference answer written by an expert.

Grade the system answer:
- "correct": it gives the same conclusion and the key facts of the reference (numbers, yes/no, conditions). Extra detail is fine if it does not contradict the reference.
- "partial": the main conclusion is right but a key fact or condition from the reference is missing or wrong.
- "incorrect": the conclusion is wrong, it contradicts the reference, or it says it doesn't know.

Judge only against the reference answer; do not use your own knowledge of the topic.
Reply with JSON only: {"verdict": "correct" | "partial" | "incorrect", "reason": "<one sentence>"}"""

JUDGE_ABSTAIN = """The question below cannot be answered from the document; the reference explains why.
The system replied that it doesn't know, and may have added what the document does say.

Grade the system reply:
- "correct": it does not claim an answer, and anything it adds about the document is consistent with the reference.
- "incorrect": it states or implies an answer, or adds a claim about the document that the reference contradicts.

Reply with JSON only: {"verdict": "correct" | "incorrect", "reason": "<one sentence>"}"""

ABSTAINED = {"not_in_document", "unverified", "error", "out_of_scope"}


def judge(llm: LLM, q: dict, system_answer: str, prompt: str = JUDGE) -> dict:
    msg = (f"Question: {q['question']}\n\nReference answer: {q['reference_answer']}\n\n"
           f"System answer: {system_answer}")
    try:
        data = llm.chat_json([{"role": "system", "content": prompt}, {"role": "user", "content": msg}])
    except LLMError as e:
        return {"verdict": "error", "reason": str(e)}
    v = str(data.get("verdict", "")).strip().lower()
    return {"verdict": v if v in ("correct", "partial", "incorrect") else "error", "reason": str(data.get("reason", ""))}


def out_dir(args) -> Path:
    return Path(args.out) if args.out else Path("eval/results") / args.tag


def main():
    ap = argparse.ArgumentParser()
    add_corpus_args(ap)
    ap.add_argument("--questions", required=True)
    ap.add_argument("--tag", default="run")
    ap.add_argument("--out", help="results folder (default: eval/results/<tag>)")
    ap.add_argument("--k", type=int, default=DEFAULT_K)
    ap.add_argument("--only", nargs="*", help="question ids to run")
    ap.add_argument("--effort", help="override LLM_REASONING_EFFORT for this run")
    ap.add_argument("--repeats", type=int, default=1, help="run every question this many times")
    ap.add_argument("--summarise", action="store_true",
                    help="rewrite summary.md from the saved results.jsonl, without calling the model")
    args = ap.parse_args()
    if args.summarise:
        resummarise(args)
        return

    questions = load_questions(args.questions, args.only)
    out = out_dir(args)
    out.mkdir(parents=True, exist_ok=True)

    if args.effort:
        import os
        os.environ["LLM_REASONING_EFFORT"] = args.effort
    llm = LLM(config.llm_settings())
    judge_llm = LLM(config.judge_settings())
    llm.check()
    corpus = open_corpus(args, llm=llm)

    rows = []
    for run in range(1, args.repeats + 1):
        for q in questions:
            row = evaluate(corpus, judge_llm, q, args.k)
            row["run"] = run
            rows.append(row)
            j = row["judge"]
            print(f"run {run} {q['id']} [{j['verdict']:9}] {row['status']:15} {row['seconds']:5.1f}s  {row['system'][:100]}",
                  flush=True)

    with open(out / "results.jsonl", "w") as fh:
        for r in rows:
            fh.write(json.dumps(r) + "\n")
    report = summarise(rows, args, len(corpus.chunks), questions)
    (out / "summary.md").write_text(report + "\n")
    print(report)


def resummarise(args) -> None:
    out = out_dir(args)
    rows = [json.loads(line) for line in open(out / "results.jsonl")]
    order = list(dict.fromkeys(r["id"] for r in rows))
    meta = {q["id"]: q for q in load_questions(args.questions)}
    questions = [meta.get(i, {"id": i}) for i in order]
    old = (out / "summary.md").read_text().splitlines()[2] if (out / "summary.md").exists() else ""
    m = re.search(r"k=(\d+)", old)
    args.k = int(m.group(1)) if m else args.k
    n = re.search(r"(\d+) chunks", old)
    report = summarise(rows, args, int(n.group(1)) if n else "?", questions)
    (out / "summary.md").write_text(report + "\n")
    print(report)


def failure(row: dict) -> str | None:
    """Where a wrong result came from, so repeated runs show which stage fails."""
    if row["judge"]["verdict"] == "correct":
        return None
    if row["answerable"] and not row["retrieval_all_gold"]:
        return "retrieval missed a gold location"
    if row["status"] == "error":
        return "model reply unusable (" + (row["detail"] or "error")[:60] + ")"
    if row["status"] == "unverified":
        return "quote check rejected the answer"
    if row["status"] == "not_in_document":
        return "model said the document doesn't answer it"
    if not row["answerable"]:
        return "answered an unanswerable question"
    return f"judge: {row['judge']['verdict']}"


def evaluate(corpus, judge_llm: LLM, q: dict, k: int = DEFAULT_K) -> dict:
    t0 = time.time()
    a = corpus.ask(q["question"], k=k, use_cache=False, offline_fallback=False)
    secs = time.time() - t0
    usage = dict(getattr(corpus.llm, "last_usage", {}) or {})
    gold = gold_keys(q, corpus)
    ctx = set().union(*(chunk_keys(c) for c in a.chunks)) if a.chunks else set()
    cited = {citation_key(c) for c in a.citations}   # verified citations, also on abstentions
    abstained = a.status in ABSTAINED
    if q["answerable"]:
        j = judge(judge_llm, q, a.text) if not abstained else {"verdict": "incorrect", "reason": "abstained"}
    else:
        j = (judge(judge_llm, q, a.text, JUDGE_ABSTAIN) if abstained
             else {"verdict": "incorrect", "reason": "answered an unanswerable question"})
    row = {
        "id": q["id"], "question": q["question"], "answerable": q["answerable"],
        "gold": sorted([list(g) for g in gold], key=str), "gold_pages": q.get("pages", []),
        "reference": q["reference_answer"], "system": a.text, "status": a.status, "detail": a.detail,
        "citations": [{"source": c.chunk.source_name, "doc": c.chunk.doc_id, "page": c.page,
                       "section": c.chunk.section or None, "quote": c.quote} for c in a.citations],
        "cited": sorted([list(x) for x in cited], key=str),
        "retrieved": [{"source": c.source_name, "id": c.chunk_id, "pages": c.pages} for c in a.chunks],
        "retrieval_all_gold": gold <= ctx if gold else None,
        "cited_any_gold": bool(gold & cited) if gold else None,
        "cited_all_gold": gold <= cited if gold else None,
        "abstained": abstained, "judge": j, "seconds": round(secs, 1), "usage": usage, "raw": a.raw,
    }
    row["failure"] = failure(row)
    return row


def _gold(r: dict) -> set:
    if "gold" in r:
        return {tuple(g) for g in r["gold"]}
    return {("", "p", p) for p in r.get("gold_pages", [])}          # results written before gold locations


def _cited(r: dict) -> set:
    if "cited" in r:
        return {tuple(x) for x in r["cited"]}
    return {("", "p", c["page"]) for c in r["citations"]}


def summarise(rows: list[dict], args, n_chunks, questions: list[dict]) -> str:
    runs = sorted({r["run"] for r in rows})
    n_runs = len(runs)
    cnt = lambda rs, f: sum(1 for r in rs if f(r))  # noqa: E731
    metrics = [  # (label, subset, predicate)
        ("Correct", lambda r: True, lambda r: r["judge"]["verdict"] == "correct"),
        ("Partially correct", lambda r: True, lambda r: r["judge"]["verdict"] == "partial"),
        ("Retrieval: all gold locations in context", lambda r: r["answerable"], lambda r: r["retrieval_all_gold"]),
        ("Cites a gold location", lambda r: r["answerable"], lambda r: r["cited_any_gold"]),
        ("Cites every gold location", lambda r: r["answerable"], lambda r: r["cited_all_gold"]),
        ("Cites only gold locations", lambda r: r["answerable"],     # an abstention counts as a miss
         lambda r: r["status"] == "answered" and _cited(r) <= _gold(r)),
        ("Abstained on unanswerable (good)", lambda r: not r["answerable"], lambda r: r["abstained"]),
        ("Abstained on answerable (bad)", lambda r: r["answerable"], lambda r: r["abstained"]),
    ]
    s = config.llm_settings()
    lines = [
        f"# Eval: {args.tag}", "",
        f"Model `{s.model}` (reasoning effort {s.reasoning_effort or 'not sent'}), judge `{config.judge_settings().model}`, "
        f"k={args.k}, {n_chunks} chunks, {n_runs} run(s) of {len(questions)} questions.", "",
        "| Metric | " + " | ".join(f"run {i}" for i in runs) + (" | mean |" if n_runs > 1 else " |"),
        "|---|" + "---|" * (n_runs + (1 if n_runs > 1 else 0)),
    ]
    for label, subset, pred in metrics:
        per = []
        for i in runs:
            rs = [r for r in rows if r["run"] == i and subset(r)]
            per.append((cnt(rs, pred), len(rs)))
        cells = [f"{c}/{t}" for c, t in per]
        if n_runs > 1:
            if len({t for _, t in per}) == 1:
                cells.append(f"{sum(c for c, _ in per) / n_runs:.1f}/{per[0][1]}")
            else:   # the subset differs between runs (e.g. only answered questions): give the total
                cells.append(f"{sum(c for c, _ in per)}/{sum(t for _, t in per)} total")
        lines.append(f"| {label} | " + " | ".join(cells) + " |")
    overlap = {q["id"] for q in questions if q.get("overlaps_original")}
    if overlap:
        for name, keep in (("reusing the original set's evidence", lambda r: r["id"] in overlap),
                           ("on new evidence", lambda r: r["id"] not in overlap)):
            per = [cnt([r for r in rows if r["run"] == i and keep(r)], lambda r: r["judge"]["verdict"] == "correct")
                   for i in runs]
            total = len({r["id"] for r in rows if keep(r)})
            cells = [f"{c}/{total}" for c in per] + ([f"{sum(per) / n_runs:.1f}/{total}"] if n_runs > 1 else [])
            lines.append(f"| Correct {name} | " + " | ".join(cells) + " |")
    # every distinct cited location per answered question, split into gold and outside-gold
    tot = out = 0
    outside: dict[str, set] = {}
    for r in rows:
        if r["answerable"] and r["status"] == "answered":
            cited = _cited(r)
            extra = cited - _gold(r)
            tot += len(cited)
            out += len(extra)
            if extra:
                outside.setdefault(r["id"], set()).update(extra)
    per_run = lambda x: f"{x / n_runs:.1f}".rstrip("0").rstrip(".")  # noqa: E731
    lines += ["", f"Cited locations outside the gold set: {per_run(out)} of {per_run(tot)} cited locations per run"
              + (": " + "; ".join(f"{q} " + ", ".join(key_str(k) for k in sorted(p, key=str)) for q, p in outside.items())
                 if outside else "")]
    secs = [r["seconds"] for r in rows]
    ptoks = [r["usage"]["prompt_tokens"] for r in rows if (r.get("usage") or {}).get("prompt_tokens")]
    lines += ["", f"Mean seconds per question: {sum(secs) / max(len(secs), 1):.1f}"]
    if ptoks:
        lines.append(f"Answer-call prompt tokens: mean {sum(ptoks) / len(ptoks):.0f}, peak {max(ptoks)}")
    lines += ["",
              "## Per question", "", "| id | correct | failures (how many runs) |", "|---|---|---|"]
    for q in questions:
        rs = [r for r in rows if r["id"] == q["id"]]
        ok = cnt(rs, lambda r: r["judge"]["verdict"] == "correct")
        fails: dict[str, int] = {}
        for r in rs:
            if r["failure"]:
                fails[r["failure"]] = fails.get(r["failure"], 0) + 1
        lines.append(f"| {q['id']} | {ok}/{len(rs)} | " + "; ".join(f"{k} ({v})" for k, v in fails.items()) + " |")
    return "\n".join(lines)


if __name__ == "__main__":
    main()
