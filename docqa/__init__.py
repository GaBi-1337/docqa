"""Question answering over a folder of documents, with verified quotes as citations.

    from docqa import Corpus
    corpus = Corpus.open(".docqa", profile=None)
    corpus.add(["docs/"])
    print(corpus.ask("How long are tools lent for?").text)
"""
import os

# LanceDB's Rust core logs deprecation notices to stderr on every query; keep the CLI output clean.
os.environ.setdefault("LANCEDB_LOG", "error")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")       # no "Loading weights" progress bars
os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
os.environ.setdefault("TORCH_CPP_LOG_LEVEL", "ERROR")

import logging as _logging  # noqa: E402

# torch logs deprecation notices (e.g. torch/utils/_pytree.py) straight to stderr on first use
_logging.getLogger("torch").setLevel(_logging.ERROR)

__version__ = "0.2.0"

__all__ = ["Corpus", "CorpusError", "IngestError", "Answer", "get_profile", "__version__"]


def __getattr__(name):   # lazy, so `import docqa` stays light
    if name in ("Corpus", "CorpusError"):
        from . import corpus
        return getattr(corpus, name)
    if name == "IngestError":
        from .loaders import IngestError
        return IngestError
    if name == "Answer":
        from .answer import Answer
        return Answer
    if name == "get_profile":
        from .profiles import get_profile
        return get_profile
    raise AttributeError(name)
