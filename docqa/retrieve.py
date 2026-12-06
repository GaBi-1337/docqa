"""Hybrid retrieval (vectors + BM25 full-text, merged by reciprocal rank) plus the profile's related lookup."""
from __future__ import annotations

import re
from typing import TYPE_CHECKING

import numpy as np

from .chunk import Chunk

if TYPE_CHECKING:
    from .corpus import Corpus

DEFAULT_K = 10   # k=5 missed an answer chunk ranked 10th (question and document used different words)
_FTS_SAFE = re.compile(r"[^\w\s$%-]")


def _fts_query(q: str) -> str:
    return _FTS_SAFE.sub(" ", q)   # the full-text parser treats quotes, colons, etc. as syntax


def search(corpus: "Corpus", question: str, k: int = DEFAULT_K, mode: str = "hybrid",
           prompt_name: str | None = None, vector: np.ndarray | None = None) -> list[Chunk]:
    t = corpus.table
    if mode == "fts":
        q = t.search(_fts_query(question), query_type="fts", fts_columns="search_text")
    else:
        vec = vector if vector is not None and prompt_name is None else \
            corpus.embedder.query(question, **({"prompt_name": prompt_name} if prompt_name else {}))
        if mode == "vector":
            q = t.search(vec, query_type="vector")
        elif mode == "hybrid":
            q = t.search(query_type="hybrid", fts_columns="search_text").vector(vec).text(_fts_query(question))
        else:
            raise ValueError(f"unknown retrieval mode {mode}")
    rows = q.select(["uid"]).limit(k).to_list()
    return [corpus.by_uid[r["uid"]] for r in rows]
