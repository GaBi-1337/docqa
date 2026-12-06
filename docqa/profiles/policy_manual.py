"""Profile for a policy manual laid out as General Orders ("GO-123  Title" as the running page label, with
numbered sections), memoranda and training bulletins that amend them, a glossary and forms.

These are the rules the system was first built with, moved here unchanged:
  * page header "<Org> ... Policy Manual" + section label; "Page N" footer
  * one sub-document per General Order (split at numbered headings), memorandum or bulletin, glossary term
    and form; anything else falls back to page windows cited by page
  * "GO-123" / "General Order 123" references; memoranda naming a retrieved order are added to the context
  * the prompt rule that a memorandum overrides the order it names, from its effective date
  * memoranda first in the offline passage fallback; the OCR fixes "Go-205" -> "GO-205", "0rder" -> "Order"
  * the off-topic gate at 0.67 (calibrated on one such manual with EmbeddingGemma 2)
"""
from __future__ import annotations

import re

from ..chunk import Line, SubDoc
from ..loaders.pdf import FOOTER
from .base import Profile

_GO_LABEL = re.compile(r"^(GO-\d+)\s+(.+)$")
_ITEM = re.compile(r"^\s*(MEMORANDUM|TRAINING\s*BULLETIN)\s*(\d{4}-\d{2})\b", re.I)
_FORM = re.compile(r"^\s*FORM\s*(\d+(?:-[A-Z]\b)?)", re.I)   # OCR may glue the title on: "FORM7REQUESTSLIP"
_TERM = re.compile(r"^([A-Z][A-Za-z\- ]{1,40}):\s+\S")
_SUBJECT = re.compile(r"^\s*Subject:\s*(.+)$", re.I)
_GO_REF = re.compile(r"\b(?:GO-|General\s+Order\s+)(\d{3})\b", re.I)
_SUPERSEDING = re.compile(r"^(Memorandum|Training Bulletin)\b")

MEMO_RULE = ("- A memorandum or training bulletin overrides the General Order it names, from its effective date. "
             "If they conflict, answer from the memorandum and say what it changed.")


def split_header(lines: list[str]) -> tuple[str | None, list[str]]:
    """Remove a running header ('<Org> - Policy Manual' + section label) and the 'Page N' footer."""
    label = None
    if lines and lines[0].strip().endswith("Policy Manual") and len(lines) > 1:
        label = lines[1].strip()
        lines = lines[2:]
    while lines and (not lines[-1].strip() or FOOTER.match(lines[-1])):
        lines = lines[:-1]
    return label, lines


def _split_items(lines: list[Line], pattern: re.Pattern) -> list[tuple[re.Match | None, list[Line]]]:
    groups: list[tuple[re.Match | None, list[Line]]] = [(None, [])]
    for line in lines:
        m = pattern.match(line[1])
        if m:
            # A scanned item's letterhead (1-2 lines at the top of its page, above the item number)
            # belongs to the new item, not to the previous one.
            prev = groups[-1][1]
            lead = []
            while prev and len(lead) < 2 and prev[-1][0] == line[0]:
                lead.insert(0, prev.pop())
            if prev and prev[-1][0] == line[0]:   # same-page text further up: not a letterhead
                prev.extend(lead)
                lead = []
            groups.append((m, lead + [line]))
        else:
            groups[-1][1].append(line)
    return [g for g in groups if g[1]]


def _has(lines: list[Line], pattern: re.Pattern) -> bool:
    return any(pattern.match(t) for _, t in lines)


def _ocr_subject(items: list[Line]) -> str:
    texts = [t.strip() for _, t in items]
    for i, t in enumerate(texts):
        if t.upper().startswith("SUBJECT"):
            after = texts[i + 1] if i + 1 < len(texts) else ""
            before = texts[i - 1] if i > 0 else ""
            # OCR sometimes emits the subject just above its label. The line above is the subject only
            # when it isn't itself the value of the label two lines up (e.g. "FROM:" / a name).
            two_up = texts[i - 2] if i > 1 else ""
            if before and not before.endswith(":") and not two_up.endswith(":") and not _ITEM.match(before):
                return before
            return after
    return ""


class PolicyManual(Profile):
    name = "policy_manual"
    scope_threshold = 0.67
    subject = "a document"
    prompt_rules = (MEMO_RULE,)
    date_note = " A memorandum applies from its effective date."

    def pages(self, doc) -> list[tuple[int, str, str]]:
        """(page, body text, running label) per page, the label carried over from the last labelled page."""
        out, last_label = [], ""
        for u in doc.units:
            label, body = split_header(u.text.splitlines())
            if u.ocr:
                body = [ln for ln in body if not FOOTER.match(ln)]
            if label:
                last_label = label
            out.append((u.page, "\n".join(body).strip(), label or last_label))
        return out

    def doc_units(self, doc):
        if doc.kind != "pdf":
            return None          # the conventions are those of the PDF manual; other files get the generic split
        groups: list[tuple[str, list[Line]]] = []    # consecutive pages grouped by running label
        for number, text, label in self.pages(doc):
            lines = [(number, ln) for ln in text.splitlines()]
            if groups and groups[-1][0] == label:
                groups[-1][1].extend(lines)
            else:
                groups.append((label, lines))

        out: list[SubDoc] = []
        for label, lines in groups:
            go = _GO_LABEL.match(label)
            if go:
                out.append(SubDoc(go.group(1), go.group(2).strip(), lines, "numbered", own_id=go.group(1)))
            elif label.lower().startswith("glossary"):
                for m, items in _split_items(lines, _TERM):
                    out.append(SubDoc("Glossary", "Glossary", items, "none", section=m.group(1) if m else ""))
            elif _has(lines, _ITEM):
                for m, items in _split_items(lines, _ITEM):
                    if m is None:
                        out.append(SubDoc(label.split("  ")[0] or "Appendix", label, items, "none"))
                        continue
                    kind = "Memorandum" if m.group(1).upper().startswith("MEMO") else "Training Bulletin"
                    subj = next((s.group(1).strip() for _, t in items if (s := _SUBJECT.match(t))), "")
                    if not subj:  # OCR layout: the subject sits on its own line before or after "SUBJECT:"
                        subj = _ocr_subject(items)
                    out.append(SubDoc(f"{kind} {m.group(2)}", subj, items, "none"))
            elif _has(lines, _FORM):
                for m, items in _split_items(lines, _FORM):
                    doc_id = f"Form {m.group(1).upper()}" if m else (label.split("  ")[0] or "Forms")
                    out.append(SubDoc(doc_id, label, items, "none"))
            else:
                # No recognised structure: fixed-size windows, cited by page.
                out.append(SubDoc("", label, lines, "windows"))
        return out

    def refs(self, text: str) -> list[str]:
        return sorted({f"GO-{n}" for n in _GO_REF.findall(text)})

    def related(self, hits, chunks):
        """Memoranda and bulletins that name an order among the retrieved chunks (they control), from the
        same file as that order."""
        orders = {(c.source, c.doc_id) for c in hits if c.doc_id.startswith("GO-")}
        have = {c.uid for c in hits}
        return [c for c in chunks
                if _SUPERSEDING.match(c.doc_id) and c.uid not in have
                and any((c.source, r) in orders for r in c.refs)]

    def priority(self, chunk) -> bool:
        return chunk.doc_id.startswith(("Memorandum", "Training Bulletin"))

    def ocr_fixes(self, text: str) -> str:
        text = re.sub(r"\bG[oO0]-(?=\d)", "GO-", text)            # Go-205 -> GO-205
        text = re.sub(r"\b0rder\b", "Order", text)
        return text
