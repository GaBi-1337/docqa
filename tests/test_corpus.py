import json

import pytest

from docqa.corpus import Corpus, CorpusError
from tests.fakes import HashEmbedder
from tests.fixtures import write_corpus


@pytest.fixture
def docs(tmp_path):
    return write_corpus(tmp_path / "docs", scanned=False)


def open_corpus(tmp_path, **kw):
    return Corpus.open(tmp_path / "index", embedder=HashEmbedder(), **kw)


def test_add_reopen_and_search(tmp_path, docs):
    c = open_corpus(tmp_path)
    res = c.add([docs])
    assert sorted((r.status, r.path.split("/")[-1]) for r in res) == [
        ("added", "bakery.txt"), ("added", "coop.docx"), ("added", "garden.md"), ("added", "library.html"),
        ("added", "orchard.pdf")]
    assert {r.path.split("/")[-1]: r.pages for r in res}["orchard.pdf"] == 3
    n = len(c.chunks)
    hits = c.search("rain barrel gallons beside plot", k=3)
    assert hits[0].source_name == "garden.md" and "Rain Barrels" in hits[0].section

    again = open_corpus(tmp_path)
    assert len(again.chunks) == n and again.generation == c.generation
    assert {s["path"].split("/")[-1] for s in again.sources()} == {"bakery.txt", "coop.docx", "garden.md",
                                                                   "library.html", "orchard.pdf"}
    assert again.search("rain barrel gallons beside plot", k=1)[0].uid == hits[0].uid
    assert all(r.status == "unchanged" for r in again.add([docs]))     # nothing re-embedded
    manifest = json.loads((tmp_path / "index" / "manifest.json").read_text())
    entry = manifest["files"][str((docs / "garden.md").resolve())]
    assert len(entry["sha256"]) == 64 and entry["embed_model"] == "test-hash-embedder" and entry["chunker"].endswith("/default")


def test_modified_file_is_reindexed_and_old_chunks_dropped(tmp_path, docs):
    c = open_corpus(tmp_path)
    c.add([docs])
    gen = c.generation
    (docs / "bakery.txt").write_text("Bakery notes\n\nThe croissant dough rests overnight in the walk-in fridge.\n")
    res = {r.path.split("/")[-1]: r.status for r in c.add([docs])}
    assert res["bakery.txt"] == "updated" and res["garden.md"] == "unchanged"
    assert c.generation == gen + 1
    texts = " ".join(ch.text for ch in c.chunks if ch.source_name == "bakery.txt")
    assert "croissant" in texts and "Sourdough" not in texts
    assert c.search("croissant dough overnight", k=1)[0].source_name == "bakery.txt"
    reopened = open_corpus(tmp_path)
    assert sorted(ch.uid for ch in reopened.chunks) == sorted(ch.uid for ch in c.chunks)


def test_remove_and_sync(tmp_path, docs):
    c = open_corpus(tmp_path)
    c.add([docs])
    assert [r.status for r in c.remove([docs / "coop.docx"])] == ["removed"]
    assert not any(ch.source_name == "coop.docx" for ch in c.chunks)
    assert c.remove([docs / "coop.docx"])[0].status == "error"            # no longer indexed
    (docs / "library.html").unlink()
    (docs / "new.md").write_text("# Pantry\nThe pantry opens on Saturdays at ten.\n")
    res = {r.path.split("/")[-1]: r.status for r in c.sync([docs])}
    assert res["library.html"] == "removed" and res["new.md"] == "added" and res["coop.docx"] == "added"
    names = {s["path"].split("/")[-1] for s in open_corpus(tmp_path).sources()}
    assert names == {"bakery.txt", "coop.docx", "garden.md", "new.md", "orchard.pdf"}


def test_problem_files_are_reported_and_the_rest_indexed(tmp_path, docs):
    (docs / "broken.pdf").write_bytes(b"%PDF-1.7 broken")
    c = open_corpus(tmp_path)
    res = c.add([docs, tmp_path / "missing.md"])
    errors = {r.detail.split(":")[0] for r in res if r.status == "error"}
    assert any("broken.pdf" in r.detail for r in res if r.status == "error")
    assert any("File not found" in e for e in errors)
    assert sum(r.status == "added" for r in res) == 5


def test_profile_and_model_mismatch_are_errors_unless_rebuilt(tmp_path, docs):
    c = open_corpus(tmp_path)
    c.add([docs / "garden.md"])
    with pytest.raises(CorpusError, match="profile"):
        open_corpus(tmp_path, profile="policy_manual")
    assert open_corpus(tmp_path).profile.name == "default"             # None: the index's own profile
    rebuilt = open_corpus(tmp_path, profile="policy_manual", rebuild=True)
    assert rebuilt.is_empty and rebuilt.profile.name == "policy_manual"
    rebuilt.add([docs / "garden.md"])
    assert open_corpus(tmp_path).profile.name == "policy_manual"

    class Other(HashEmbedder):
        model_name = "other-model"
    with pytest.raises(CorpusError, match="embedding model"):
        Corpus.open(tmp_path / "index", embedder=Other())


def test_empty_index_search_is_a_clear_error(tmp_path):
    with pytest.raises(CorpusError, match="empty"):
        open_corpus(tmp_path).search("anything")


def test_incomplete_entries_are_dropped_on_open(tmp_path, docs):
    c = open_corpus(tmp_path)
    c.add([docs / "garden.md", docs / "bakery.txt"])
    m = json.loads((tmp_path / "index" / "manifest.json").read_text())
    key = str((docs / "garden.md").resolve())
    m["files"][key]["chunks"] += 1                                     # as if an ingest died midway
    (tmp_path / "index" / "manifest.json").write_text(json.dumps(m))
    again = open_corpus(tmp_path)
    assert {s["path"] for s in again.sources()} == {str((docs / "bakery.txt").resolve())}
    assert not any(ch.source == key for ch in again.chunks)
    assert {r.status for r in again.add([docs / "garden.md"])} == {"added"}


def test_refuses_to_index_or_rebuild_a_folder_that_is_not_an_index(tmp_path):
    import pytest
    from docqa.corpus import Corpus, CorpusError
    (tmp_path / "answers").mkdir()
    (tmp_path / "answers" / "keep.txt").write_text("mine")
    (tmp_path / "notes.txt").write_text("mine too")
    for rebuild in (False, True):
        with pytest.raises(CorpusError, match="not a docqa index"):
            Corpus.open(tmp_path, rebuild=rebuild)
    assert (tmp_path / "answers" / "keep.txt").read_text() == "mine"


def test_empty_docqa_index_env_falls_back_to_default(monkeypatch):
    from docqa import cli
    monkeypatch.setenv("DOCQA_INDEX", "")
    args = cli.build_parser().parse_args(["sources"])
    assert args.index == ".docqa"
