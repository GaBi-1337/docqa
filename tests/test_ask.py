from pathlib import Path

import pytest

from docqa.answer import Citation, build_messages, excerpts, format_citations, system_prompt, verify
from docqa.chunk import Chunk
from docqa.corpus import Corpus
from docqa.llm import LLMUnavailable
from docqa.profiles import get_profile
from tests.fakes import DownLLM, HashEmbedder, QuoteTopChunkLLM
from tests.fixtures import write_corpus


@pytest.fixture
def corpus(tmp_path):
    c = Corpus.open(tmp_path / "index", embedder=HashEmbedder(), llm=QuoteTopChunkLLM())
    c.add([write_corpus(tmp_path / "docs", scanned=False)])
    return c


def test_answers_cite_the_right_file_and_section_or_page(corpus):
    a = corpus.ask("How big is the rain barrel members may install beside their plot?")
    assert a.status == "answered"
    assert a.text.endswith("[garden.md, section Rain Barrels (in Watering Rules)]")
    assert a.citations[0].page is None and a.citations[0].chunk.source_name == "garden.md"

    a = corpus.ask("What does a half-peck bag of apples sell for at the farm stand?")
    assert a.status == "answered" and a.text.endswith("[orchard.pdf, p. 2]")

    a = corpus.ask("What is the late fine per day for a tool at the tool library?")
    assert a.text.endswith("[library.html, section Late Returns]")

    a = corpus.ask("How much does annual membership cost for students at the bicycle co-op?")
    assert a.text.endswith("[coop.docx, section Membership Fees]")


def test_generic_prompt_has_no_profile_rules_and_a_plain_date(corpus, monkeypatch):
    monkeypatch.setenv("DOCQA_TODAY", "2030-01-02")
    corpus.ask("When is the sourdough starter fed?")
    system = corpus.llm.calls[-1][0]["content"]
    assert "memorandum" not in system.lower() and system.endswith("Today's date is 2030-01-02.")
    assert system.startswith("You answer questions about documents ")


OLD_SYSTEM_SOURCE = Path(__file__).with_name("policy_prompt.txt")


def test_policy_profile_prompt_is_the_original_prompt(monkeypatch):
    monkeypatch.setenv("DOCQA_TODAY", "2026-11-20")
    original = OLD_SYSTEM_SOURCE.read_text()
    c = Chunk("GO-120#1.0", "GO-120", "Equipment Loans", "1 Purpose", "Some text here.", [(3, 0, 15)])
    msgs = build_messages("q?", [c], get_profile("policy_manual"))
    assert msgs[0]["content"] == original.rstrip("\n")
    assert msgs[1]["content"] == ('Excerpts:\n\n<excerpt id="GO-120#1.0">\nGO-120 Equipment Loans - 1 Purpose (p. 3)\n'
                                  'Some text here.\n</excerpt>\n\nQuestion: q?')


def test_same_chunk_id_in_two_files_gets_distinct_excerpt_ids():
    a = Chunk("GO-1#top.0", "GO-1", "T", "", "Alpha rule text applies here.", [(1, 0, 28)], source="/x/one.pdf")
    b = Chunk("GO-1#top.0", "GO-1", "T", "", "Beta rule text applies here.", [(4, 0, 27)], source="/x/two.pdf")
    text = excerpts([a, b], multi=True)
    assert 'id="one.pdf:GO-1#top.0"' in text and 'id="two.pdf:GO-1#top.0"' in text
    assert "one.pdf GO-1 T (p. 1)" in text
    cites, problems = verify({"citations": [{"id": "two.pdf:GO-1#top.0", "quote": "Beta rule"}]}, [a, b])
    assert not problems and cites[0].chunk is b
    assert format_citations(cites, multi=True) == "[two.pdf GO-1, p. 4]"


def test_gate_is_off_by_default_and_on_in_the_policy_profile(corpus, monkeypatch):
    monkeypatch.delenv("DOCQA_SCOPE_THRESHOLD", raising=False)
    assert corpus.scope_threshold() == 0.0
    assert get_profile("policy_manual").scope_threshold == 0.67
    monkeypatch.setenv("DOCQA_SCOPE_THRESHOLD", "0.99")
    a = corpus.ask("Quantum chromodynamics lattice gauge theory?")
    assert a.status == "out_of_scope" and not corpus.llm.calls


def test_cache_reuses_exact_repeats_only_with_an_uncalibrated_embedder(corpus):
    q = "When is the sourdough starter fed?"
    first = corpus.ask(q, use_cache=True)
    again = corpus.ask(q.lower() + "  ", use_cache=True)
    assert again.cached is not None and again.text.startswith(first.text) and "(cached answer from" in again.text
    assert len(corpus.llm.calls) == 1
    other = corpus.ask("When is the sourdough starter fed at night?", use_cache=True)
    assert other.cached is None and len(corpus.llm.calls) == 2


def test_cache_is_dropped_when_the_corpus_changes(corpus, tmp_path):
    q = "When is the sourdough starter fed?"
    corpus.ask(q, use_cache=True)
    (tmp_path / "docs" / "extra.md").write_text("# Extra\nA brand new document about something else entirely.\n")
    corpus.add([tmp_path / "docs"])
    assert corpus.ask(q, use_cache=True).cached is None


def test_offline_fallback_shows_cited_passages(corpus):
    corpus.llm = DownLLM()
    with pytest.raises(LLMUnavailable):
        corpus.ask("When is the sourdough starter fed?")
    a = corpus.ask("When is the sourdough starter fed?", offline_fallback=True)
    assert a.status == "model_unavailable" and "they are not an answer" in a.text
    assert "[bakery.txt]" in a.text


def test_follow_up_is_rewritten_with_history(corpus):
    class Rewriting(QuoteTopChunkLLM):
        def chat_json(self, messages, max_tokens=None):
            if "Latest question" in messages[-1]["content"]:
                return {"question": "How much does annual membership cost for students at the bicycle co-op?"}
            return super().chat_json(messages, max_tokens)

    corpus.llm = Rewriting()
    a = corpus.ask("and for students?", history=[("How much is membership at the co-op?", "Thirty-five dollars.")])
    assert a.question.endswith("bicycle co-op?") and a.text.endswith("[coop.docx, section Membership Fees]")


def test_highlight_writes_pdf_sources_and_reports_others(corpus, tmp_path):
    from docqa.highlight import write

    a = corpus.ask("What does a half-peck bag of apples sell for at the farm stand?")
    written, others = write(a, tmp_path / "out" / "answer-1.pdf", "q")
    assert [p.name for p, missed in written] == ["answer-1.pdf"] and written[0][1] == []
    b = corpus.ask("How big is the rain barrel members may install beside their plot?")
    assert write(b, tmp_path / "out" / "answer-2.pdf", "q") == ([], ["garden.md"])


def test_answer_to_dict_is_json_ready(corpus):
    import json
    d = corpus.ask("What does a half-peck bag of apples sell for at the farm stand?").to_dict()
    json.dumps(d)
    assert d["citations"][0]["page"] == 2 and d["citations"][0]["label"] == "orchard.pdf"
