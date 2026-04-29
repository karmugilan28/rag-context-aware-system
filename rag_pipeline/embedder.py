"""
ContextForge RAG — Embeddings Generator

Wraps sentence-transformers for local, offline embedding generation.
Provides a singleton pattern to avoid reloading the model on every call.
"""

from __future__ import annotations

import logging
from functools import lru_cache
from typing import Union

import numpy as np

logger = logging.getLogger(__name__)


class EmbeddingModel:
    """
    Singleton wrapper around a sentence-transformers model.

    Produces L2-normalised embeddings (cosine similarity = dot product).
    """

    def __init__(self, model_name: str = "sentence-transformers/all-MiniLM-L6-v2") -> None:
        logger.info("Loading embedding model: %s", model_name)
        try:
            from sentence_transformers import SentenceTransformer
            self._model = SentenceTransformer(model_name)
            self._dim = self._model.get_sentence_embedding_dimension()
            logger.info("Embedding model loaded — dim=%d", self._dim)
        except Exception as exc:
            logger.error("Failed to load embedding model: %s", exc)
            raise

    @property
    def dimension(self) -> int:
        return self._dim

    def embed(self, texts: Union[str, list[str]]) -> np.ndarray:
        """
        Embed one or more texts.

        Args:
            texts: A single string or list of strings.

        Returns:
            Float32 numpy array of shape (N, dim), L2-normalised.
        """
        if isinstance(texts, str):
            texts = [texts]

        if not texts:
            return np.zeros((0, self._dim), dtype=np.float32)

        # sentence-transformers handles batching internally
        embeddings = self._model.encode(
            texts,
            convert_to_numpy=True,
            normalize_embeddings=True,   # L2 normalise → cosine = dot product
            show_progress_bar=False,
        )
        return embeddings.astype(np.float32)

    def embed_single(self, text: str) -> np.ndarray:
        """Embed a single text and return shape (dim,)."""
        return self.embed([text])[0]


# ── Global singleton ──────────────────────────────────────────────────────────

_embedder: EmbeddingModel | None = None


def get_embedder() -> EmbeddingModel:
    """Return the singleton embedding model, initialising on first call."""
    global _embedder
    if _embedder is None:
        from backend.config import get_settings
        settings = get_settings()
        _embedder = EmbeddingModel(settings.embedding_model)
    return _embedder
