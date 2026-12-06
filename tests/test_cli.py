import json
import sys
from pathlib import Path

import pytest

import docqa.embed
from docqa import cli, config
from docqa.corpus import Corpus
from tests.fakes import HashEmbedder, QuoteTopChunkLLM
from tests.fixtures import write_corpus

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(autouse=True)
def offline(monkeypatch, tmp_path):
    """No model downloads and no LLM server: a hash embedder and a stub that quotes the top excerpt."""
    monkeypatch.setattr(docqa.embed, "Embedder", lambda *a, **k: HashEmbedder())
    stub = QuoteTopChunkLLM()
    monkeypatch.setattr(Corpus, "_llm", lambda self: self.llm or stub)
    monkeypatch.setattr(cli, "check_llm", lambda: stub)
    monkeypatch.delenv("DOCQA_PROFILE", raising=False)
    monkeypatch.setenv("DOCQA_CACHE_DIR", str(tmp_path / "cache"))
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(config, "CACHE_DIR", tmp_path / "cache")


def run(capsys, *argv):
    code = cli.main(list(argv))
    out, err = capsys.readouterr()
    return code, out, err


def test_ingest_ask_json_sources_remove(tmp_path, capsys):
    docs = write_corpus(tmp_path / "docs", scanned=False)
    code, out, err = run(capsys, "ingest", str(docs), "--index", "idx")
    assert code == 0 and "Ingested orchard.pdf (3 pages)" in out and "Ingested garden.md (" in out
    code, out, _ = run(capsys, "ingest", str(docs), "--index", "idx")
    assert code == 0 and out.count("Unchanged") == 5

    code, out, _ = run(capsys, "ask", "What does a half-peck bag of apples sell for at the farm stand?",
                       "--index", "idx", "--json")
    d = json.loads(out)
    assert code == 0 and d["status"] == "answered" and d["citations"][0]["label"] == "orchard.pdf"
    assert d["citations"][0]["page"] == 2 and d["text"].endswith("[orchard.pdf, p. 2]")

    code, out, _ = run(capsys, "sources", "--index", "idx")
    assert code == 0 and "5 documents" in out and "orchard.pdf  [pdf, 3 pages]" in out
    code, out, _ = run(capsys, "remove", str(docs / "orchard.pdf"), "--index", "idx")
    assert code == 0 and "Removed orchard.pdf" in out
    code, out, _ = run(capsys, "sources", "--index", "idx")
    assert "4 documents" in out


@pytest.mark.parametrize("make, message", [
    (lambda d: d / "nope.pdf", "File not found"),
    (lambda d: (d / "empty").mkdir() or d / "empty", "contains no supported files"),
    (lambda d: (d / "x.xyz").write_text("x") and d / "x.xyz", "unsupported file type"),
    (lambda d: (d / "bad.pdf").write_bytes(b"%PDF-1.4 junk") and d / "bad.pdf", "may be damaged"),
])
def test_ingest_errors_are_one_line_and_nonzero(tmp_path, capsys, make, message):
    code, out, err = run(capsys, "ingest", str(make(tmp_path)), "--index", "idx")
    assert code == 1 and message in err and err.count("\n") == 1 and err.startswith("Error: ")


def test_ingest_encrypted_pdf(tmp_path, capsys):
    from tests.fixtures import write_encrypted_pdf
    code, _, err = run(capsys, "ingest", str(write_encrypted_pdf(tmp_path / "locked.pdf")), "--index", "idx")
    assert code == 1 and "password-protected" in err


def test_one_bad_file_does_not_stop_the_rest(tmp_path, capsys):
    docs = write_corpus(tmp_path / "docs", scanned=False)
    (docs / "bad.pdf").write_bytes(b"%PDF-1.4 junk")
    code, out, err = run(capsys, "ingest", str(docs), "--index", "idx")
    assert code == 1 and "bad.pdf" in err and out.count("Ingested") == 5


def test_chat_and_ask_on_an_empty_index_say_so(tmp_path, capsys):
    for cmd in (["chat"], ["ask", "anything"]):
        code, _, err = run(capsys, *cmd, "--index", "idx")
        assert code == 1 and "is empty" in err


def test_profile_change_needs_rebuild(tmp_path, capsys):
    docs = write_corpus(tmp_path / "docs", scanned=False)
    run(capsys, "ingest", str(docs / "garden.md"), "--index", "idx")
    code, _, err = run(capsys, "ingest", str(docs / "garden.md"), "--index", "idx", "--profile", "policy_manual")
    assert code == 1 and "--rebuild" in err
    code, out, _ = run(capsys, "ingest", str(docs / "garden.md"), "--index", "idx", "--profile", "policy_manual",
                       "--rebuild")
    assert code == 0 and "Ingested garden.md" in out
    code, _, err = run(capsys, "ingest", "x.md", "--index", "idx2", "--profile", "nope")
    assert code == 1 and "unknown profile" in err


def test_chat_session(tmp_path, capsys, monkeypatch):
    docs = write_corpus(tmp_path / "docs", scanned=False)
    run(capsys, "ingest", str(docs), "--index", "idx")
    answers = iter(["What does a half-peck bag of apples sell for at the farm stand?", "", "exit"])
    monkeypatch.setattr("builtins.input", lambda prompt="": next(answers))
    code, out, _ = run(capsys, "chat", "--index", "idx", "--highlight")
    assert code == 0 and out.startswith("Ready: 5 documents, 3 pages in idx.")
    assert "[orchard.pdf, p. 2]" in out and "Highlighted: out/answer-1.pdf" in out
    assert (tmp_path / "out" / "answer-1.pdf").exists()


def test_chatbot_shim(tmp_path, capsys, monkeypatch):
    sys.path.insert(0, str(ROOT))
    import chatbot
    docs = write_corpus(tmp_path / "docs", scanned=False)
    answers = iter(["How big is the rain barrel members may install beside their plot?", "exit"])
    monkeypatch.setattr("builtins.input", lambda prompt="": next(answers))
    assert chatbot.main([str(docs / "garden.md")]) == 0
    out = capsys.readouterr().out
    assert out.startswith('Ingested garden.md (') and '"exit"' in out
    assert "[garden.md, section Rain Barrels (in Watering Rules)]" in out
    assert chatbot.main([str(tmp_path / "missing.pdf")]) == 1
    assert "File not found" in capsys.readouterr().err
    (tmp_path / "plain.pdf").write_text("not a pdf")
    assert chatbot.main([str(tmp_path / "plain.pdf")]) == 1
    assert "is not a PDF file" in capsys.readouterr().err
