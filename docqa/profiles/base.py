"""The Profile hooks. Every hook is a no-op here, which gives the generic behaviour."""
from __future__ import annotations


class Profile:
    name = "default"

    # Off-topic gate: decline a question whose best cosine similarity to any chunk is below this, without
    # calling the model. 0 = off. A threshold is specific to a document collection and an embedding model,
    # so it is off unless a profile (or DOCQA_SCOPE_THRESHOLD) sets one.
    scope_threshold = 0.0

    # The answering prompt: what the documents are called in its first line, extra rule lines (inserted
    # after the first rule), and a sentence appended to the "Today's date is ..." line.
    subject = "documents"
    prompt_rules: tuple[str, ...] = ()
    date_note = ""

    def doc_units(self, doc):
        """Split a loaded Document into labelled `chunk.SubDoc`s, or None for the generic split."""
        return None

    def refs(self, text: str) -> list[str]:
        """Ids of other documents that a chunk's text names (used by `related`)."""
        return []

    def related(self, hits: list, chunks: list) -> list:
        """Chunks to add to the retrieved ones, e.g. amendments that name a retrieved document."""
        return []

    def priority(self, chunk) -> bool:
        """True for chunks whose sentences go first in the offline passage fallback."""
        return False

    def ocr_fixes(self, text: str) -> str:
        """Fixes applied to OCR text after the generic letter-for-digit fixes."""
        return text

    def __repr__(self) -> str:
        return f"<Profile {self.name}>"
