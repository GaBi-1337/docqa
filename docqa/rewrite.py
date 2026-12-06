"""Turn a follow-up ("and for a contractor?") into a standalone question using the conversation so far."""
from __future__ import annotations

import logging

from .llm import LLM, LLMError, LLMUnavailable

log = logging.getLogger(__name__)

MAX_TURNS = 10
MAX_ANSWER_CHARS = 300

SYSTEM = """You rewrite a user's latest question so it can be understood without the conversation.
Resolve pronouns and references ("that", "they", "the same for contractors?") using the earlier turns.
If the question already stands on its own, return it unchanged. Never answer the question.
Reply with JSON only: {"question": "..."}"""


def standalone(llm: LLM, question: str, history: list[tuple[str, str]]) -> str:
    """The question rewritten to stand alone, given earlier (question, answer) turns."""
    r = Rewriter(llm)
    for q, a in history:
        r.add(q, a)
    return r.standalone(question)


class Rewriter:
    def __init__(self, llm: LLM):
        self.llm = llm
        self.turns: list[tuple[str, str]] = []   # (standalone question, short answer)

    def add(self, question: str, answer: str) -> None:
        self.turns.append((question, answer[:MAX_ANSWER_CHARS]))
        self.turns = self.turns[-MAX_TURNS:]

    def standalone(self, question: str) -> str:
        if not self.turns:
            return question
        history = "\n".join(f"Q: {q}\nA: {a}" for q, a in self.turns)
        messages = [{"role": "system", "content": SYSTEM},
                    {"role": "user", "content": f"Conversation so far:\n{history}\n\nLatest question: {question}"}]
        try:
            data = self.llm.chat_json(messages)
        except LLMUnavailable:
            raise
        except LLMError as e:
            log.warning("rewrite failed (%s); using the question as asked", e)
            return question
        rewritten = str(data.get("question") or "").strip()
        if rewritten and rewritten != question:
            log.info("rewrote %r -> %r", question, rewritten)
        return rewritten or question
