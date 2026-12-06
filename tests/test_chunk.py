from pathlib import Path

from docqa.chunk import chunk_document
from docqa.loaders import Document, Unit, load
from docqa.profiles import get_profile
from tests.fixtures import GARDEN_MD, write_pdf

HEADER = "Lakeside Parks Department - Policy Manual"
ORDER = "GO-120  Equipment Loans and Fees"
POLICY = get_profile("policy_manual")


def page(n, label, body, ocr=False):
    return Unit(text=(f"{HEADER}\n{label}\n" if label else "") + body + f"\nPage {n}", page=n, ocr=ocr)


def manual(*units):
    return Document(source=Path("/tmp/manual.pdf"), title="manual", kind="pdf", units=list(units), page_count=len(units))


def test_order_split_by_section_with_page_spans():
    doc = manual(
        page(11, ORDER, "General Order 120\nEquipment Loans\n1. Purpose\nThis order sets the rules for lending park "
                        "equipment to registered community groups.\n4. Provisions\n4.2 Deposit Rates\n"
                        "Groups pay the following refundable deposit for each item"),
        page(12, ORDER, "borrowed for a weekend event.\nCanopy\n$15.00\nPicnic table\n$22.50\n4.3 Late Fees\n"
                        "A late item costs the group five dollars per day."),
    )
    chunks = {c.section: c for c in chunk_document(doc, POLICY)}
    rates = chunks["4.2 Deposit Rates (in 4 Provisions)"]
    assert rates.doc_id == "GO-120" and rates.chunk_id == "GO-120#4.2.0"
    assert rates.pages == [11, 12]                    # a section that crosses a page break stays whole
    assert "4. Provisions" in rates.text              # an empty parent heading is folded into its first child
    assert rates.page_at(rates.text.index("$22.50")) == 12
    assert rates.page_at(rates.text.index("refundable")) == 11
    assert "4. Provisions" not in chunks              # no near-empty chunk for the bare parent heading
    assert not any(HEADER in c.text or "Page 1" in c.text for c in chunks.values())


def test_memo_split_and_reference_to_order():
    label = "Appendix A  Memoranda and Training Bulletins"
    doc = manual(
        page(40, label, "Memorandum 2030-01\nDate: March 3, 2030 To: All staff From: Director\n"
                        "Subject: Canopy deposits for school groups\nSection 4.2 of General Order 120 is waived for schools."),
        page(41, label, "LAKESIDE PARKS DEPARTMENT\nMEMORANDUM2030-04\nSUBJECT:\nKayak rental hours\n"
                        "The hours in GO-133 are extended to 8 p.m. from June through August.", ocr=True),
    )
    chunks = {c.doc_id: c for c in chunk_document(doc, POLICY)}
    assert chunks["Memorandum 2030-01"].refs == ["GO-120"]
    assert chunks["Memorandum 2030-01"].title == "Canopy deposits for school groups"
    assert chunks["Memorandum 2030-01"].pages == [40]   # the next scan's letterhead is not attached to it
    assert chunks["Memorandum 2030-04"].refs == ["GO-133"]
    assert chunks["Memorandum 2030-04"].title == "Kayak rental hours"
    assert chunks["Memorandum 2030-04"].text.startswith("LAKESIDE PARKS DEPARTMENT")


def test_glossary_one_chunk_per_term():
    doc = manual(page(50, "Glossary", "Glossary\nCommunity group: Any registered nonprofit organisation with\n"
                                      "a local address.\nWeekend event: Any event held between Friday noon and Sunday night."))
    chunks = chunk_document(doc, POLICY)
    assert [c.section for c in chunks] == ["Community group", "Weekend event"]
    assert "a local address" in chunks[0].text


def test_unstructured_pages_fall_back_to_windows_cited_by_page():
    words = " ".join(f"word{i}" for i in range(700))
    chunks = chunk_document(manual(page(1, "Some Report", words)), POLICY)
    assert len(chunks) >= 3 and all(c.fallback and c.doc_id == "" for c in chunks)
    assert chunks[0].chunk_id == "p1#0" and all(len(c.text.split()) <= 300 for c in chunks)


def test_policy_profile_related_adds_memos_naming_a_retrieved_order():
    doc = manual(
        page(11, ORDER, "1. Purpose\nThis order sets the rules for lending park equipment to registered groups today."),
        page(40, "Appendix A  Memoranda", "Memorandum 2030-01\nSubject: School groups\n"
                                          "Section 4.2 of General Order 120 is waived for schools from March 2030."),
    )
    chunks = chunk_document(doc, POLICY)
    order = [c for c in chunks if c.doc_id == "GO-120"]
    assert [c.doc_id for c in POLICY.related(order, chunks)] == ["Memorandum 2030-01"]
    assert get_profile(None).related(order, chunks) == []


def test_policy_ocr_fixes():
    assert POLICY.ocr_fixes("provisions of Go-205 remain; see 0rder") == "provisions of GO-205 remain; see Order"


def test_generic_markdown_sections(tmp_path):
    p = tmp_path / "garden.md"
    p.write_text(GARDEN_MD)
    chunks = chunk_document(load(p))
    by = {c.section: c for c in chunks}
    assert set(by) == {"Community Garden Handbook", "Plot Assignment", "Watering Rules",
                       "Rain Barrels (in Watering Rules)"}
    c = by["Plot Assignment"]
    assert c.doc_id == "garden.md" and c.pages == [] and c.page_at(0) is None
    assert c.source == str(p.resolve()) and c.uid.endswith("::garden.md#Plot.0")


def test_generic_pdf_numbered_headings_without_running_lines(tmp_path):
    chunks = chunk_document(load(write_pdf(tmp_path / "orchard.pdf")))
    by = {c.section: c for c in chunks}
    assert "3.1 Farm Stand Prices (in 3 Sales)" in by
    assert by["3.1 Farm Stand Prices (in 3 Sales)"].pages == [2]
    assert not any("Orchard Cooperative Guide" in c.text for c in chunks)
    assert all(c.doc_id == "orchard.pdf" for c in chunks)


def test_generic_pdf_without_headings_uses_page_windows(tmp_path):
    chunks = chunk_document(load(write_pdf(tmp_path / "plain.pdf", pages=[f"page {w} has some plain words on it" for w in ("one", "two", "three")])))
    assert all(c.fallback for c in chunks) and chunks[0].pages == [1, 2, 3]
