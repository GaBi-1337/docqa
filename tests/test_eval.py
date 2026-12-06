import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "eval"))

import run_eval  # noqa: E402
from common import gold_keys  # noqa: E402

from docqa.corpus import Corpus  # noqa: E402
from tests.fakes import HashEmbedder, QuoteTopChunkLLM  # noqa: E402
from tests.fixtures import write_corpus  # noqa: E402


class Judge:
    def chat_json(self, messages, max_tokens=None):
        return {"verdict": "correct", "reason": "stub"}


QUESTIONS = [
    {"id": "t1", "question": "What does a half-peck bag of apples sell for at the farm stand?", "answerable": True,
     "gold": [{"source": "orchard.pdf", "page": 2}], "reference_answer": "Nine dollars."},
    {"id": "t2", "question": "How big is the rain barrel members may install beside their plot?", "answerable": True,
     "gold": [{"source": "garden.md", "section": "Rain Barrels"}], "reference_answer": "Up to 50 gallons."},
]


@pytest.fixture
def corpus(tmp_path):
    c = Corpus.open(tmp_path / "index", embedder=HashEmbedder(), llm=QuoteTopChunkLLM())
    c.add([write_corpus(tmp_path / "docs", scanned=False)])
    return c


def test_gold_by_page_and_by_section(corpus):
    rows = [run_eval.evaluate(corpus, Judge(), q) for q in QUESTIONS]
    for r in rows:
        r["run"] = 1
    assert all(r["retrieval_all_gold"] and r["cited_any_gold"] and r["cited_all_gold"] for r in rows)
    report = run_eval.summarise(rows, SimpleNamespace(tag="t", k=10), len(corpus.chunks), QUESTIONS)
    assert "| Correct | 2/2 |" in report and "| Cites a gold location | 2/2 |" in report
    json.dumps(rows)


def test_pages_gold_needs_a_single_document(corpus, tmp_path):
    with pytest.raises(SystemExit):
        gold_keys({"id": "x", "pages": [2]}, corpus)
    one = Corpus.open(tmp_path / "one", embedder=HashEmbedder())
    one.add([tmp_path / "docs" / "orchard.pdf"])
    assert gold_keys({"id": "x", "pages": [2]}, one) == {("orchard.pdf", "p", 2)}


def test_old_results_still_summarise(tmp_path):
    """Results written before gold locations existed (gold_pages, citations with page only)."""
    row = {"id": "q1", "run": 1, "answerable": True, "gold_pages": [5], "status": "answered", "abstained": False,
           "citations": [{"doc": "X", "page": 5, "quote": "q"}, {"doc": "X", "page": 6, "quote": "q"}],
           "retrieval_all_gold": True, "cited_any_gold": True, "cited_all_gold": True,
           "judge": {"verdict": "correct"}, "seconds": 1.0, "usage": {}, "failure": None}
    report = run_eval.summarise([row], SimpleNamespace(tag="t", k=10), 3, [{"id": "q1"}])
    assert "1 of 2 cited locations per run: q1 p. 6" in report


def test_retrieval_eval_runs_on_a_mixed_corpus(tmp_path, corpus):
    qfile = tmp_path / "q.jsonl"
    qfile.write_text("\n".join(json.dumps(q) for q in QUESTIONS))
    code = f"""
import sys; sys.path.insert(0, {str(ROOT)!r}); sys.path.insert(0, {str(ROOT / 'eval')!r})
import docqa.embed
from tests.fakes import HashEmbedder
docqa.embed.Embedder = lambda *a, **k: HashEmbedder()
sys.argv = ["retrieval_eval.py", "--index", {str(tmp_path / 'index')!r}, "--questions", {str(qfile)!r},
            "--out", {str(tmp_path / 'r.md')!r}]
import retrieval_eval; retrieval_eval.main()
"""
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, cwd=tmp_path)
    assert out.returncode == 0, out.stderr
    assert "| hybrid/QA+related |" in (tmp_path / "r.md").read_text()
