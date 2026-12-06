from docqa.answer import answer, format_citations, locate, verify
from docqa.chunk import Chunk


def make_chunk(text, spans=None, cid="GO-120#4.2.0", doc="GO-120"):
    return Chunk(cid, doc, "Equipment Loans", "4.2 Approval", text, spans or [(103, 0, len(text))])


TEXT = ("4.2 Approval\nA volunteer may borrow a trailer for a group outing only with the approval of a coordinator.\n"
        "Loans shall be cancelled when the forecast calls for winds that outweigh the need for immediate transpor-\ntation.")
SPANS = [(103, 0, 100), (104, 101, len(TEXT))]


def test_exact_quote_found_and_paged():
    c = make_chunk(TEXT, SPANS)
    at = locate("only with the approval of a coordinator", c)
    assert at is not None and c.page_at(at) == 103


def test_quote_tolerates_whitespace_case_dashes_and_line_hyphenation():
    c = make_chunk(TEXT, SPANS)
    at = locate("the need for immediate  TRANSPORTATION", c)   # hyphenated across a line break in the source
    assert at is not None and c.page_at(at) == 104


def test_paraphrase_is_rejected():
    c = make_chunk(TEXT, SPANS)
    assert locate("a coordinator must approve trailer loans", c) is None


def test_ellipsis_joins_verbatim_pieces_in_order():
    c = make_chunk(TEXT, SPANS)
    assert locate("A volunteer may borrow a trailer ... approval of a coordinator", c) is not None
    assert locate("approval of a coordinator ... A volunteer may borrow", c) is None


def test_verify_rejects_unknown_ids_and_bad_quotes():
    c = make_chunk(TEXT, SPANS)
    cites, problems = verify({"citations": [{"id": "nope", "quote": "x"},
                                            {"id": c.chunk_id, "quote": "made up words here"}]}, [c])
    assert cites == [] and "unknown excerpt id" in problems and "quote not found" in problems


def test_format_citations_merges_pages_per_document():
    from docqa.answer import Citation
    a = make_chunk(TEXT, SPANS)
    m = make_chunk("Memo text", cid="Memorandum 2030-01#top.0", doc="Memorandum 2030-01")
    s = format_citations([Citation(a, 104, "q"), Citation(a, 103, "q"), Citation(m, 165, "q")])
    assert s == "[GO-120, pp. 103, 104; Memorandum 2030-01, p. 165]"


class FakeLLM:
    max_tokens = 100

    def __init__(self, reply):
        self.reply = reply

    def chat_json(self, messages, max_tokens=None):
        return self.reply


def test_unverified_quote_means_i_dont_know():
    c = make_chunk(TEXT, SPANS)
    a = answer(FakeLLM({"answerable": True, "answer": "Yes, with approval.",
                        "citations": [{"id": c.chunk_id, "quote": "coordinators may always approve"}]}), "q?", [c])
    assert a.status == "unverified" and a.text.startswith("I don't know.") and "couldn't match" in a.text


def test_verified_answer_is_cited():
    c = make_chunk(TEXT, SPANS)
    a = answer(FakeLLM({"answerable": True, "answer": "Only with a coordinator's approval.",
                        "citations": [{"id": c.chunk_id, "quote": "only with the approval of a coordinator"}]}), "q?", [c])
    assert a.status == "answered" and a.text.endswith("[GO-120, p. 103]")


def test_not_answerable_says_i_dont_know():
    c = make_chunk(TEXT, SPANS)
    a = answer(FakeLLM({"answerable": False, "answer": "Not stated.", "citations": []}), "q?", [c])
    assert a.status == "not_in_document" and a.text == "I don't know."


def test_quote_that_corrects_ocr_glyphs_still_matches():
    c = make_chunk("STEPS\nl. Return this card to the front desk before taking any kayak onto the lake.")
    assert locate("1. Return this card to the front desk before taking any kayak onto the lake.", c) is not None
    assert locate("Return this card to your coordinator", c) is None


class FlakyLLM:
    """Fails with a malformed reply `fails` times, then answers."""
    max_tokens = 100

    def __init__(self, fails, reply):
        self.fails, self.reply, self.calls, self.budgets = fails, reply, 0, []

    def chat_json(self, messages, max_tokens=None):
        from docqa.llm import LLMError
        self.calls += 1
        self.budgets.append(max_tokens)
        if self.calls <= self.fails:
            raise LLMError("the reply was cut off at 100 tokens")
        return self.reply


GOOD = {"answerable": True, "answer": "Only with approval.",
        "citations": [{"id": "GO-120#4.2.0", "quote": "only with the approval of a coordinator"}]}


def test_malformed_reply_is_retried_with_a_bigger_budget():
    llm = FlakyLLM(2, GOOD)
    a = answer(llm, "q?", [make_chunk(TEXT, SPANS)])
    assert a.status == "answered" and llm.calls == 3 and llm.budgets == [100, 200, 300]


def test_persistently_malformed_reply_says_service_unavailable_with_reference():
    llm = FlakyLLM(99, GOOD)
    a = answer(llm, "q?", [make_chunk(TEXT, SPANS)])
    assert a.status == "error" and llm.calls == 3
    assert a.text.startswith("Service temporarily unavailable") and "Reference:" in a.text

