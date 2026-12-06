"""Test doubles: a deterministic bag-of-words embedder and a scripted LLM."""
from __future__ import annotations

import hashlib
import re

import numpy as np

DIM = 256


class HashEmbedder:
    """Hashes word stems into a vector: texts sharing words are similar. No model download."""
    model_name = "test-hash-embedder"
    calibrated = False
    device = "cpu"

    def _vec(self, text: str) -> np.ndarray:
        v = np.zeros(DIM, dtype=np.float32)
        for w in re.findall(r"[a-z0-9$]+", text.lower()):
            if len(w) > 2:
                v[int(hashlib.md5(w[:6].encode()).hexdigest(), 16) % DIM] += 1.0
        n = np.linalg.norm(v)
        return v / n if n else v + 1.0 / np.sqrt(DIM)

    def documents(self, texts):
        return np.stack([self._vec(t.split("| text:", 1)[-1]) for t in texts])

    def query(self, text, prompt_name=None):
        return self._vec(text)


class QuoteTopChunkLLM:
    """Stands in for the model: answers by quoting the first full line (5+ words) of the top excerpt."""
    max_tokens = 100

    class s:   # settings, as LLM has
        model = "stub"

    def __init__(self):
        self.calls = []

    def chat_json(self, messages, max_tokens=None):
        self.calls.append(messages)
        user = messages[-1]["content"]
        m = re.search(r'<excerpt id="([^"]+)">\n[^\n]*\n(.+?)\n</excerpt>', user, re.S)
        line = next(ln for ln in m.group(2).splitlines() if len(ln.split()) >= 5)
        return {"answerable": True, "answer": line, "citations": [{"id": m.group(1), "quote": line}]}


class DownLLM:
    max_tokens = 100

    class s:
        model = "stub"

    def chat_json(self, messages, max_tokens=None):
        from docqa.llm import LLMUnavailable
        raise LLMUnavailable("cannot reach the model server")
