"""Embedding models: local EmbeddingGemma 2 (default) or any OpenAI-compatible /v1/embeddings endpoint."""
from __future__ import annotations

import logging

import numpy as np

from . import config

log = logging.getLogger(__name__)

QUERY_PROMPT = "QuestionAnswering"


class LocalEmbedder:
    """EmbeddingGemma 2 (or EMBED_MODEL) via sentence-transformers.

    bfloat16 on CUDA when supported, float32 on CPU. float16 is never used: EmbeddingGemma 2 silently
    returns NaN or degraded vectors in float16 (model card).
    """

    calibrated = True   # the off-topic gate and cache similarity thresholds were measured with this model

    def __init__(self, model_name: str | None = None, device: str | None = None):
        self.model_name = model_name or config.embed_model()
        self._want = device or config.embed_device()
        self.model = None
        self.device = None

    def _load(self, device: str):
        import torch

        # torch resets its loggers on import; quiet the deprecation notices that importing
        # sentence-transformers triggers (torch/utils/_pytree.py "Enum subclass ... register_constant")
        logging.getLogger("torch.utils._pytree").setLevel(logging.ERROR)
        logging.getLogger("torch").setLevel(logging.ERROR)
        from sentence_transformers import SentenceTransformer

        dtype = torch.bfloat16 if device == "cuda" and torch.cuda.is_bf16_supported() else torch.float32
        self.model = SentenceTransformer(self.model_name, device=device, model_kwargs={"torch_dtype": dtype})
        self.device = device
        log.info("embedding model %s on %s (%s)", self.model_name, device, dtype)

    def _ensure(self):
        if self.model is not None:
            return
        import torch

        want = self._want
        if want == "auto":
            want = "cuda" if torch.cuda.is_available() else "cpu"
        try:
            self._load(want)
        except Exception as e:
            if want == "cpu":
                raise
            log.warning("Could not load the embedding model on %s (%s); using the CPU", want, e)
            self._load("cpu")

    def _encode(self, texts: list[str], **kw) -> np.ndarray:
        import torch

        self._ensure()
        try:
            out = self.model.encode(texts, batch_size=8, normalize_embeddings=True, convert_to_numpy=True,
                                    show_progress_bar=False, **kw)
        except torch.OutOfMemoryError:
            log.warning("GPU out of memory while embedding; switching to the CPU")
            self.model = None
            torch.cuda.empty_cache()
            self._load("cpu")
            out = self.model.encode(texts, batch_size=8, normalize_embeddings=True, convert_to_numpy=True,
                                    show_progress_bar=False, **kw)
        out = out.astype(np.float32)
        if not np.isfinite(out).all():
            raise RuntimeError("the embedding model returned NaN values (is it running in float16?)")
        return out

    def documents(self, texts: list[str]) -> np.ndarray:
        return self._encode(texts)   # texts already carry the "title: … | text: …" document format

    def query(self, text: str, prompt_name: str = QUERY_PROMPT) -> np.ndarray:
        return self._encode([text], prompt_name=prompt_name)[0]


class ApiEmbedder:
    """Any OpenAI-compatible /v1/embeddings endpoint (EMBED_PROVIDER=api): no model download, no GPU.
    Query and document prompts don't apply; vectors are normalised so dot product = cosine."""

    calibrated = False  # thresholds tuned on EmbeddingGemma 2 don't transfer to another model
    BATCH = 64

    def __init__(self, model_name: str | None = None, client=None):
        from openai import OpenAI

        self.model_name = model_name or config.embed_model()
        base, key = config.embed_api()
        if client is None and not base:
            raise RuntimeError("EMBED_PROVIDER=api needs EMBED_BASE_URL or LLM_BASE_URL")
        self.client = client or OpenAI(base_url=base, api_key=key, timeout=120, max_retries=2)
        self.device = "api"

    def _encode(self, texts: list[str]) -> np.ndarray:
        out = []
        for i in range(0, len(texts), self.BATCH):
            resp = self.client.embeddings.create(model=self.model_name, input=texts[i:i + self.BATCH])
            out.extend(d.embedding for d in sorted(resp.data, key=lambda d: d.index))
        v = np.asarray(out, dtype=np.float32)
        v /= np.linalg.norm(v, axis=1, keepdims=True).clip(min=1e-12)
        if not np.isfinite(v).all():
            raise RuntimeError("the embeddings endpoint returned non-finite values")
        return v

    def documents(self, texts: list[str]) -> np.ndarray:
        return self._encode(texts)

    def query(self, text: str, prompt_name: str | None = None) -> np.ndarray:
        return self._encode([text])[0]


def Embedder(model_name: str | None = None, device: str | None = None):  # noqa: N802 (kept as the old class name)
    """The configured embedder: local EmbeddingGemma 2 (default) or an API endpoint (EMBED_PROVIDER=api)."""
    if config.embed_provider() == "api":
        return ApiEmbedder(model_name)
    return LocalEmbedder(model_name, device)
