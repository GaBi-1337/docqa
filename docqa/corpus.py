"""The library entry point: a folder-backed index over many documents.

    from docqa import Corpus
    corpus = Corpus.open(".docqa")              # profile and embedding model come from the index
    corpus.add(["handbook.pdf", "notes/"])      # new or changed files are (re)indexed, unchanged ones skipped
    answer = corpus.ask("How long are tools lent for?")
    print(answer.text)

One LanceDB table holds every chunk, with a `source` column naming its file. `manifest.json` records each
file's path, sha256, chunker version (including the profile) and embedding model, so a changed file is
deleted and re-added, and an unchanged one is skipped. The full-text index is rebuilt after each change.
"""
from __future__ import annotations

import hashlib
import json
import logging
import shutil
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .chunk import CHUNKER_VERSION, Chunk, chunk_document
from .loaders import IngestError, expand, load
from .profiles import Profile, get_profile

log = logging.getLogger(__name__)

TABLE = "chunks"
MANIFEST_VERSION = 1
DEFAULT_INDEX = Path(".docqa")
COLUMNS = ["uid", "source", "chunk_id", "doc_id", "title", "section", "text", "spans", "refs", "pages", "fallback"]


_INDEX_PARTS = {"lancedb", "answers", "manifest.json", "docqa.log"}   # what an index folder may hold

class CorpusError(Exception):
    """An index problem to report to the user in one line."""


def file_hash(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


@dataclass
class FileResult:
    path: str
    status: str            # added | updated | unchanged | removed | error
    detail: str = ""
    pages: int | None = None
    chunks: int = 0
    title: str = ""
    ocr_pages: list[int] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return self.status != "error"


class Corpus:
    def __init__(self, path: Path, profile: Profile, embedder, manifest: dict, table, chunks: list[Chunk],
                 llm=None):
        self.path = path
        self.profile = profile
        self._embedder = embedder
        self.manifest = manifest
        self.table = table
        self.chunks = chunks
        self.by_uid = {c.uid: c for c in chunks}
        self.llm = llm
        self._cache = None

    # ---------------------------------------------------------------- opening

    @classmethod
    def open(cls, path: str | Path = DEFAULT_INDEX, profile: str | Profile | None = None, embedder=None,
             llm=None, rebuild: bool = False) -> "Corpus":
        """Open (or create) the index at `path`.

        profile: None uses the profile the index was built with (the generic default for a new index).
        Asking for a different profile, or opening with a different embedding model, than the index was
        built with is an error unless `rebuild` is set, which empties the index first."""
        path = Path(path)
        mfile = path / "manifest.json"
        manifest = None
        # Never create or rebuild an index in a folder that holds anything else (e.g. the current directory
        # when DOCQA_INDEX is set but empty): --rebuild deletes the index's own parts, so it must be one.
        if path.exists() and not path.is_dir():
            raise CorpusError(f"{path} is a file, not an index folder")
        if path.is_dir() and not mfile.exists():
            foreign = sorted(p.name for p in path.iterdir() if p.name not in _INDEX_PARTS)
            if foreign:
                raise CorpusError(f"{path} is not a docqa index (it contains {', '.join(foreign[:3])}"
                                  f"{', ...' if len(foreign) > 3 else ''}); choose an empty or new folder with --index")
        if mfile.exists() and not rebuild:
            try:
                manifest = json.loads(mfile.read_text())
            except (OSError, ValueError) as e:
                raise CorpusError(f"the index at {path} is unreadable ({e}); delete it or re-ingest with --rebuild") from e
        if rebuild:
            for part in ("lancedb", "answers"):
                shutil.rmtree(path / part, ignore_errors=True)
            mfile.unlink(missing_ok=True)

        if isinstance(profile, str) or profile is None:
            name = profile if profile is not None else (manifest or {}).get("profile")
            try:
                profile = get_profile(name)
            except ValueError as e:
                raise CorpusError(str(e)) from None
        if embedder is None:
            from .embed import Embedder
            embedder = Embedder()

        if manifest is None:
            manifest = {"version": MANIFEST_VERSION, "profile": profile.name, "embed_model": embedder.model_name,
                        "generation": 0, "fts": True, "files": {}}
        elif manifest["files"]:
            if manifest.get("profile", "default") != profile.name:
                raise CorpusError(f"the index at {path} was built with profile {manifest.get('profile')!r}, not "
                                  f"{profile.name!r}; use that profile, or re-index with --rebuild")
            if manifest.get("embed_model") != embedder.model_name:
                raise CorpusError(f"the index at {path} was built with embedding model {manifest.get('embed_model')!r}, "
                                  f"not {embedder.model_name!r}; set EMBED_MODEL to match, or re-index with --rebuild")
        manifest["profile"] = profile.name
        manifest["embed_model"] = embedder.model_name

        table, chunks = None, []
        db_dir = path / "lancedb"
        if db_dir.exists() and manifest["files"]:
            import lancedb
            try:
                table = lancedb.connect(db_dir).open_table(TABLE)
                rows = table.search().select(COLUMNS).limit(None).to_list()
            except Exception as e:
                raise CorpusError(f"the index at {path} is unreadable ({e}); re-index with --rebuild") from e
            chunks = [Chunk.from_row(r) for r in rows]
        corpus = cls(path, profile, embedder, manifest, table, chunks, llm)
        corpus._check_consistency()
        return corpus

    def _check_consistency(self) -> None:
        """Rows and manifest must agree (an interrupted ingest can leave them apart): drop rows of unknown
        files, forget files whose rows are incomplete (they're re-added by the next add or sync), and rebuild
        a full-text index that an interruption left stale."""
        counts: dict[str, int] = {}
        for c in self.chunks:
            counts[c.source] = counts.get(c.source, 0) + 1
        files = self.manifest["files"]
        bad = [s for s in counts if s not in files] + [s for s, e in files.items() if counts.get(s, 0) != e["chunks"]]
        if bad:
            for s in bad:
                log.warning("index entry for %s is incomplete; it will be re-indexed by the next add or sync", s)
                files.pop(s, None)
            self._delete_rows(set(bad))
            self.manifest["fts"] = False
        if not self.manifest.get("fts", True) and self.table is not None:
            self._finish_change()

    # ---------------------------------------------------------------- properties

    @property
    def embedder(self):
        return self._embedder

    @property
    def generation(self) -> int:
        return self.manifest.get("generation", 0)

    @property
    def is_empty(self) -> bool:
        return not self.chunks

    def sources(self) -> list[dict]:
        return [{"path": p, **e} for p, e in self.manifest["files"].items()]

    @property
    def multi_source(self) -> bool:
        return len(self.manifest["files"]) > 1

    def chunker_key(self) -> str:
        return f"{CHUNKER_VERSION}/{self.profile.name}"

    # ---------------------------------------------------------------- changes

    def _save_manifest(self) -> None:
        self.path.mkdir(parents=True, exist_ok=True)
        tmp = self.path / "manifest.json.tmp"
        tmp.write_text(json.dumps(self.manifest, indent=1))
        tmp.replace(self.path / "manifest.json")

    def _delete_rows(self, sources: set[str]) -> None:
        if not sources:
            return
        if self.table is not None:
            for s in sources:
                self.table.delete("source = '" + s.replace("'", "''") + "'")
        self.chunks = [c for c in self.chunks if c.source not in sources]
        self.by_uid = {c.uid: c for c in self.chunks}

    def _insert(self, chunks: list[Chunk]) -> None:
        vectors = self.embedder.documents([c.embed_text() for c in chunks])
        rows = []
        for c, v in zip(chunks, vectors):
            row = c.to_row()
            row["search_text"] = c.search_text()
            row["vector"] = v
            rows.append(row)
        if self.table is None:
            import lancedb
            db = lancedb.connect(self.path / "lancedb")
            self.table = db.create_table(TABLE, data=rows, mode="overwrite")
        else:
            self.table.add(rows)
        self.chunks.extend(chunks)
        self.by_uid.update((c.uid, c) for c in chunks)

    def _finish_change(self) -> None:
        """Rebuild the full-text index and bump the generation (answer caches key on it)."""
        if self.table is not None and self.chunks:
            self.table.create_fts_index("search_text", replace=True, stem=True, remove_stop_words=True,
                                        language="English")
        self.manifest["fts"] = True
        self.manifest["generation"] = self.generation + 1
        self._save_manifest()
        self._cache = None

    def add(self, paths, progress=None) -> list[FileResult]:
        """Index new and changed files (directories are searched recursively); unchanged files are skipped.
        Problem files are reported in the result, not raised, so one bad file doesn't stop the rest."""
        files, problems = expand(list(paths) if not isinstance(paths, (str, Path)) else [paths])
        results = [FileResult(p, "error", p) for p in problems]
        changed = False
        for f in files:
            key = str(f.resolve())
            entry = self.manifest["files"].get(key)
            try:
                sha = file_hash(f)
            except OSError as e:
                results.append(FileResult(str(f), "error", f"Cannot read {f}: {e.strerror}"))
                continue
            if entry and entry["sha256"] == sha and entry["chunker"] == self.chunker_key() \
                    and entry["embed_model"] == self.embedder.model_name:
                results.append(FileResult(str(f), "unchanged", pages=entry.get("pages"), chunks=entry["chunks"],
                                          title=entry.get("title", ""), ocr_pages=entry.get("ocr_pages", [])))
                continue
            try:
                doc = load(f, ocr_fix=self.profile.ocr_fixes,
                           progress=(lambda d, t, _f=f: progress(_f, d, t)) if progress else None)
                chunks = chunk_document(doc, self.profile)
                if not chunks:
                    raise IngestError(f"No text could be indexed from {f}")
            except IngestError as e:
                results.append(FileResult(str(f), "error", str(e)))
                continue
            self.manifest["fts"] = False          # until _finish_change: an interruption leaves it rebuildable
            self._delete_rows({key})
            self._insert(chunks)
            self.manifest["files"][key] = {
                "sha256": sha, "chunker": self.chunker_key(), "embed_model": self.embedder.model_name,
                "kind": doc.kind, "title": doc.title, "pages": doc.page_count, "chunks": len(chunks),
                "ocr_pages": doc.ocr_pages, "fallback_pages": sorted({p for c in chunks if c.fallback for p in c.pages}),
                "indexed": time.strftime("%Y-%m-%dT%H:%M:%S"),
            }
            self._save_manifest()
            changed = True
            results.append(FileResult(str(f), "updated" if entry else "added", pages=doc.page_count,
                                      chunks=len(chunks), title=doc.title, ocr_pages=doc.ocr_pages))
            log.info("indexed %s: %d chunks", f, len(chunks))
        if changed:
            self._finish_change()
        return results

    def _under(self, roots) -> list[str]:
        roots = [Path(r).resolve() for r in roots]
        return [s for s in self.manifest["files"]
                if any(Path(s) == r or r in Path(s).parents for r in roots)]

    def remove(self, paths) -> list[FileResult]:
        """Drop files (or every file under a directory) from the index. The files themselves are untouched."""
        paths = [paths] if isinstance(paths, (str, Path)) else list(paths)
        gone = self._under(paths)
        results = [FileResult(s, "removed") for s in gone]
        missing = [str(p) for p in paths if not self._under([p])]
        results += [FileResult(p, "error", f"{p} is not in the index") for p in missing]
        if gone:
            self._delete_rows(set(gone))
            for s in gone:
                del self.manifest["files"][s]
            self._finish_change()
        return results

    def sync(self, paths, progress=None) -> list[FileResult]:
        """Make the index match these files and folders: add new and changed files, and remove indexed files
        under them that no longer exist. Files indexed from elsewhere are left alone."""
        paths = [paths] if isinstance(paths, (str, Path)) else list(paths)
        results = self.add([p for p in paths if Path(p).exists()], progress)
        present = {str(f.resolve()) for f in expand([p for p in paths if Path(p).exists()])[0]}
        stale = [s for s in self._under(paths) if s not in present]
        if stale:
            results += self.remove(stale)
        return results

    # ---------------------------------------------------------------- retrieval

    def _require(self) -> None:
        if self.is_empty:
            raise CorpusError(f"the index at {self.path} is empty; add documents first (docqa ingest PATH)")

    def search(self, question: str, k: int = 10, mode: str = "hybrid", prompt_name: str | None = None,
               vector: np.ndarray | None = None) -> list[Chunk]:
        from .retrieve import search
        self._require()
        return search(self, question, k, mode, prompt_name, vector)

    def related(self, hits: list[Chunk]) -> list[Chunk]:
        return self.profile.related(hits, self.chunks)

    def retrieve(self, question: str, k: int | None = None, vector: np.ndarray | None = None) -> list[Chunk]:
        """The chunks the model is shown: the top k, then the profile's related chunks."""
        hits = self.search(question, k or self.k, vector=vector)
        return hits + self.related(hits)

    # ---------------------------------------------------------------- answering

    k = 10                    # see retrieve.DEFAULT_K
    use_cache = False         # the CLI turns the answer cache and the offline fallback on
    offline_fallback = False

    def scope_threshold(self) -> float:
        """Off-topic gate threshold: DOCQA_SCOPE_THRESHOLD if set, else the profile's (0 = off). A profile's
        threshold was measured with EmbeddingGemma 2, so with another embedding model it is off."""
        import os
        if os.environ.get("DOCQA_SCOPE_THRESHOLD", "").strip():
            return float(os.environ["DOCQA_SCOPE_THRESHOLD"])
        return self.profile.scope_threshold if getattr(self.embedder, "calibrated", True) else 0.0

    def best_similarity(self, vec: np.ndarray) -> float:
        rows = self.table.search(vec, query_type="vector").select(["vector"]).limit(1).to_list()
        return float(np.dot(vec, np.asarray(rows[0]["vector"], dtype=np.float32))) if rows else 0.0

    def _llm(self):
        if self.llm is None:
            from . import config
            from .llm import LLM
            self.llm = LLM(config.llm_settings())
        return self.llm

    def prompt_version(self) -> str:
        from .answer import system_prompt
        return hashlib.sha256(system_prompt(self.profile).encode()).hexdigest()[:12]

    def answer_cache(self):
        if self._cache is None:
            from .cache import AnswerCache
            model = getattr(getattr(self._llm(), "s", None), "model", "unknown")
            self._cache = AnswerCache(f"{self.path.resolve()}|gen={self.generation}", model, self.prompt_version(),
                                      semantic=getattr(self.embedder, "calibrated", True),
                                      directory=self.path / "answers")
        return self._cache

    def ask(self, question: str, history: list[tuple[str, str]] | None = None, k: int | None = None,
            use_cache: bool | None = None, offline_fallback: bool | None = None):
        """Answer a question from the corpus. `history` holds earlier (question, answer) turns; with it, a
        follow-up ("and for students?") is first rewritten to stand alone. Returns an answer.Answer whose
        .text carries the citations, or "I don't know." when the documents don't support an answer.

        Raises llm.LLMUnavailable when the model can't be reached, unless offline_fallback is on (then the
        most relevant passages are returned with status "model_unavailable")."""
        from .answer import OUT_OF_SCOPE, Answer, Citation, answer
        from .llm import LLMUnavailable
        from .passages import passages

        self._require()
        use_cache = self.use_cache if use_cache is None else use_cache
        offline_fallback = self.offline_fallback if offline_fallback is None else offline_fallback
        llm = self._llm()
        if history:
            from .rewrite import standalone
            try:
                question = standalone(llm, question, history)
            except LLMUnavailable:
                if not offline_fallback:
                    raise          # else: search as asked; a follow-up can't be rewritten without the model

        vec = self.embedder.query(question)
        threshold = self.scope_threshold()
        if threshold > 0 and self.best_similarity(vec) < threshold:
            return Answer("out_of_scope", OUT_OF_SCOPE, detail="below the similarity gate", question=question)
        hits = self.search(question, k or self.k, vector=vec)
        rel = self.related(hits)
        chunks = hits + rel
        multi = self.multi_source

        def fresh() -> Answer:
            try:
                return answer(llm, question, chunks, self.profile, multi)
            except LLMUnavailable:
                if not offline_fallback:
                    raise
                return Answer("model_unavailable", passages(question, hits, rel, self.embedder, vec,
                                                            priority=self.profile.priority, multi=multi))

        if not use_cache:
            a = fresh()
        else:
            cache = self.answer_cache()
            top = [c.uid for c in hits]
            hit = cache.lookup(question, vec, top)
            if hit:
                cites = [Citation(self.by_uid[c["uid"]], c["page"], c["quote"])
                         for c in hit.citations if c.get("uid") in self.by_uid]
                stamp = time.strftime("%H:%M", time.localtime(time.time() - hit.age_seconds))
                a = Answer(hit.status, f"{hit.text} (cached answer from {stamp})", hit.text, cites, cached=hit)
            else:
                a = fresh()
                cache.store(question, vec, top, a.status, a.text,
                            [{"uid": c.chunk.uid, "page": c.page, "quote": c.quote} for c in a.citations])
        a.question, a.chunks = question, chunks
        return a
