"""Generic smoke test with the real embedding model and a stub LLM (no model server needed).

    DOCQA_SMOKE=1 EMBED_DEVICE=cpu python -m pytest -q tests/test_smoke.py

A synthetic mixed corpus (Markdown, text, DOCX, HTML, a text PDF and a scanned PDF) goes through the real
CLI: ingest, ask --json, chat, an edit that must be re-indexed incrementally, and the chatbot.py shim. The
stub model quotes the first full line of the top excerpt, so the checks are on retrieval and citations.
Skipped unless DOCQA_SMOKE=1, since it downloads (once) and runs the embedding model.
"""
import json
import os
import sys
from pathlib import Path

import pytest

from docqa import cli, config
from docqa.corpus import Corpus
from tests.fakes import QuoteTopChunkLLM
from tests.fixtures import write_corpus

pytestmark = pytest.mark.skipif(os.environ.get("DOCQA_SMOKE") != "1", reason="set DOCQA_SMOKE=1 to run")
ROOT = Path(__file__).resolve().parents[1]

QUESTIONS = [  # (question, expected citation suffix)
    ("How big a rain barrel may members install beside their plot?", "[garden.md, section Rain Barrels (in Watering Rules)]"),
    ("How often is the sourdough starter fed?", "[bakery.txt]"),
    ("What is the fine for returning a tool late?", "[library.html, section Late Returns]"),
    ("How much is the student membership at the bicycle co-op?", "[coop.docx, section Membership Fees]"),
    ("What does a half-peck bag of apples cost at the farm stand?", "[orchard.pdf, p. 2]"),
    ("When is the cider press cleaned?", "[notice.pdf, p. 1]"),
]


@pytest.fixture(scope="module")
def env(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("smoke")
    docs = write_corpus(tmp / "docs", scanned=True)
    return tmp, docs


@pytest.fixture(autouse=True)
def stub_llm(monkeypatch, env):
    stub = QuoteTopChunkLLM()
    monkeypatch.setattr(Corpus, "_llm", lambda self: self.llm or stub)
    monkeypatch.setattr(cli, "check_llm", lambda: stub)
    monkeypatch.delenv("DOCQA_PROFILE", raising=False)
    monkeypatch.setattr(config, "CACHE_DIR", env[0] / "cache")
    monkeypatch.chdir(env[0])
    return stub


def run(capsys, *argv):
    code = cli.main(list(argv))
    out, err = capsys.readouterr()
    return code, out, err


def test_1_ingest_mixed_corpus(env, capsys):
    tmp, docs = env
    code, out, err = run(capsys, "ingest", str(docs), "--index", "idx")
    assert code == 0, err
    for name in ("bakery.txt", "coop.docx", "garden.md", "library.html", "orchard.pdf (3 pages)",
                 "notice.pdf (1 pages, 1 read with OCR)"):
        assert f"Ingested {name}" in out, out


@pytest.mark.parametrize("question, cite", QUESTIONS)
def test_2_ask_json_cites_the_right_file(env, capsys, question, cite):
    code, out, err = run(capsys, "ask", question, "--index", "idx", "--json", "--no-cache")
    d = json.loads(out)
    assert code == 0 and d["status"] == "answered", (d["text"], d["retrieved"][:3])
    assert d["text"].endswith(cite), d["text"]


def test_3_edit_is_reindexed_incrementally(env, capsys):
    tmp, docs = env
    (docs / "bakery.txt").write_text("Bakery notes\n\nThe croissant dough rests for exactly eighteen hours "
                                     "in the walk-in fridge before it is shaped.\n")
    code, out, _ = run(capsys, "ingest", str(docs), "--index", "idx")
    assert code == 0 and "Re-ingested bakery.txt" in out and out.count("Unchanged") == 5
    code, out, _ = run(capsys, "ask", "How long does the croissant dough rest?", "--index", "idx", "--json")
    d = json.loads(out)
    assert "eighteen hours" in d["text"] and d["text"].endswith("[bakery.txt]")
    (docs / "library.html").unlink()
    code, out, _ = run(capsys, "ingest", str(docs), "--index", "idx", "--sync")
    assert "Removed library.html" in out
    code, out, _ = run(capsys, "sources", "--index", "idx")
    assert "5 documents" in out and "library.html" not in out


def test_4_chat_and_highlight(env, capsys, monkeypatch):
    lines = iter(["What does a half-peck bag of apples cost at the farm stand?", "exit"])
    monkeypatch.setattr("builtins.input", lambda prompt="": next(lines))
    code, out, _ = run(capsys, "chat", "--index", "idx", "--highlight")
    assert code == 0 and "[orchard.pdf, p. 2]" in out and "Highlighted: out/answer-1.pdf" in out


def test_5_chatbot_shim(env, capsys, monkeypatch):
    tmp, docs = env
    sys.path.insert(0, str(ROOT))
    import chatbot
    lines = iter(["When is the cider press cleaned?", "exit"])
    monkeypatch.setattr("builtins.input", lambda prompt="": next(lines))
    assert chatbot.main([str(docs / "notice.pdf")]) == 0
    out = capsys.readouterr().out
    assert out.startswith("Ingested notice.pdf (1 pages)") and "[notice.pdf, p. 1]" in out
