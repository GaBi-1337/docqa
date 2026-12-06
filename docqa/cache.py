"""Answer cache: reuse a recent answer for the same or a near-verbatim question, and when the model is down.

A hit needs all of:
  * the same index (and index generation: any added, changed or removed file starts a new cache), model and
    prompt version (part of the cache file's key);
  * an entry younger than TTL_SECONDS;
  * the same normalised question, or cosine similarity >= SIM_THRESHOLD between question embeddings,
    the same top retrieved chunks, and the same numbers in both questions.
Plain similarity is not enough: on the manual this was tuned on, question pairs with different answers
(the same question about two kinds of recording) scored 0.90, above some true paraphrases (0.85), and two
questions differing in one number scored 0.98. Only verified answers and "I don't know" replies are stored, never errors.
"""
from __future__ import annotations

import hashlib
import json
import logging
import re
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from . import config

log = logging.getLogger(__name__)

TTL_SECONDS = 3600
OUTPUT_VERSION = 2     # bump when the shown answer format changes, so old cached replies aren't served
SIM_THRESHOLD = 0.97
TOP_MATCH = 3          # how many top retrieved chunks must agree
CACHEABLE = {"answered", "not_in_document"}

_NUM = re.compile(r"\d+(?:[.,:]\d+)*")


def normalise(q: str) -> str:
    q = re.sub(r"['\u2019]", "", q.lower())              # manager's / managers, what's / whats
    return re.sub(r"\s+", " ", re.sub(r"[^\w\s$%.-]", " ", q)).strip(" .")


def numbers(q: str) -> list[str]:
    return sorted(_NUM.findall(q))


@dataclass
class Hit:
    text: str
    status: str
    citations: list[dict]     # uid, page, quote
    age_seconds: float
    exact: bool


class AnswerCache:
    def __init__(self, index_key: str, model: str, prompt_version: str, semantic: bool = True,
                 directory: Path | None = None):
        self.semantic = semantic   # False: exact normalised matches only (similarity threshold not calibrated)
        key = hashlib.sha256(f"{index_key}|{model}|{prompt_version}|out={OUTPUT_VERSION}".encode()).hexdigest()[:16]
        self.path = (directory or config.CACHE_DIR / "answers") / f"{key}.jsonl"
        self.entries: list[dict] = []
        self._load()

    def _load(self):
        if not self.path.exists():
            return
        now = time.time()
        try:
            for line in self.path.read_text().splitlines():
                e = json.loads(line)
                if now - e["time"] < TTL_SECONDS:
                    self.entries.append(e)
        except (OSError, ValueError, KeyError) as e:
            log.warning("answer cache %s unreadable (%s); starting empty", self.path, e)
            self.entries = []

    def _save(self):
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self.path.write_text("".join(json.dumps(e) + "\n" for e in self.entries))
        except OSError as e:
            log.warning("could not write the answer cache: %s", e)

    def lookup(self, question: str, vector: np.ndarray, top_ids: list[str]) -> Hit | None:
        now = time.time()
        norm, nums, top = normalise(question), numbers(question), top_ids[:TOP_MATCH]
        best, best_sim = None, -1.0
        for e in self.entries:
            if now - e["time"] >= TTL_SECONDS:
                continue
            if e["norm"] == norm:
                return Hit(e["text"], e["status"], e["citations"], now - e["time"], True)
            if not self.semantic or e["numbers"] != nums or set(e["top"]) != set(top):   # same top chunks, any order
                continue
            sim = float(np.dot(vector, np.asarray(e["vector"], dtype=np.float32)))
            if sim >= SIM_THRESHOLD and sim > best_sim:
                best, best_sim = e, sim
        if best is None:
            return None
        log.info("cache: %r matched %r (similarity %.3f)", question, best["question"], best_sim)
        return Hit(best["text"], best["status"], best["citations"], now - best["time"], False)

    def store(self, question: str, vector: np.ndarray, top_ids: list[str], status: str, text: str,
              citations: list[dict]) -> None:
        if status not in CACHEABLE:
            return
        norm = normalise(question)
        self.entries = [e for e in self.entries if e["norm"] != norm and time.time() - e["time"] < TTL_SECONDS]
        self.entries.append({"question": question, "norm": norm, "numbers": numbers(question),
                             "top": top_ids[:TOP_MATCH], "vector": [round(float(x), 6) for x in vector],
                             "status": status, "text": text, "citations": citations, "time": time.time()})
        self._save()
