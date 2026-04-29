"""
ContextForge RAG — FAISS Vector Store

Provides persistent FAISS index with:
- Add / search / delete operations
- Metadata sidecar (chunk_id → text/metadata mapping)
- Disk persistence (save/load)
"""

from __future__ import annotations

import json
import logging
import os
import pickle
from pathlib import Path
from typing import Optional

import numpy as np

logger = logging.getLogger(__name__)


class FAISSVectorStore:
    """
    FAISS-backed vector store with metadata sidecar.

    Index type: IndexFlatIP (inner product on L2-normalised vectors = cosine).
    """

    def __init__(self, dimension: int, index_path: str, index_name: str = "contextforge") -> None:
        try:
            import faiss
            self._faiss = faiss
        except ImportError as exc:
            raise ImportError("faiss-cpu is required: pip install faiss-cpu") from exc

        self._dim = dimension
        self._index_path = Path(index_path)
        self._index_name = index_name
        self._index_path.mkdir(parents=True, exist_ok=True)

        # FAISS index
        self._index: "faiss.Index" = self._faiss.IndexFlatIP(dimension)

        # Ordered list of chunk IDs (position = FAISS internal id)
        self._id_map: list[str] = []

        # chunk_id → {text, metadata, document_id}
        self._metadata: dict[str, dict] = {}

        # Load persisted index if it exists
        self._load()

    # ─────────────────────────────────────────────────────────────────────────
    # Write operations
    # ─────────────────────────────────────────────────────────────────────────

    def add(
        self,
        chunk_id: str,
        embedding: np.ndarray,
        text: str,
        document_id: str,
        metadata: Optional[dict] = None,
    ) -> None:
        """Add a single chunk to the index."""
        if chunk_id in self._metadata:
            logger.debug("Chunk %s already indexed — skipping", chunk_id)
            return

        vec = embedding.reshape(1, -1).astype(np.float32)
        self._index.add(vec)
        self._id_map.append(chunk_id)
        self._metadata[chunk_id] = {
            "text": text,
            "document_id": document_id,
            "metadata": metadata or {},
        }

    def add_batch(
        self,
        chunk_ids: list[str],
        embeddings: np.ndarray,
        texts: list[str],
        document_id: str,
        metadatas: Optional[list[dict]] = None,
    ) -> None:
        """Add a batch of chunks efficiently."""
        if metadatas is None:
            metadatas = [{} for _ in chunk_ids]

        new_ids, new_vecs, new_texts, new_metas = [], [], [], []
        for cid, emb, txt, meta in zip(chunk_ids, embeddings, texts, metadatas):
            if cid not in self._metadata:
                new_ids.append(cid)
                new_vecs.append(emb)
                new_texts.append(txt)
                new_metas.append(meta)

        if not new_ids:
            return

        vecs = np.array(new_vecs, dtype=np.float32)
        self._index.add(vecs)
        self._id_map.extend(new_ids)
        for cid, txt, meta in zip(new_ids, new_texts, new_metas):
            self._metadata[cid] = {
                "text": txt,
                "document_id": document_id,
                "metadata": meta,
            }
        logger.debug("Added %d chunks to FAISS index (total=%d)", len(new_ids), len(self._id_map))

    def delete_document(self, document_id: str) -> int:
        """Remove all chunks belonging to a document. Returns count removed."""
        to_remove = {
            cid for cid, v in self._metadata.items()
            if v.get("document_id") == document_id
        }
        if not to_remove:
            return 0

        # FAISS FlatIP doesn't support per-vector deletion natively.
        # Rebuild the index without the removed vectors.
        keep_ids = [cid for cid in self._id_map if cid not in to_remove]
        if not keep_ids:
            self._index = self._faiss.IndexFlatIP(self._dim)
            self._id_map = []
            for cid in to_remove:
                del self._metadata[cid]
            return len(to_remove)

        keep_indices = [self._id_map.index(cid) for cid in keep_ids]
        all_vecs = self._faiss.rev_swig_ptr(
            self._index.get_xb(), len(self._id_map) * self._dim
        ).reshape(len(self._id_map), self._dim)
        kept_vecs = np.array([all_vecs[i] for i in keep_indices], dtype=np.float32)

        new_index = self._faiss.IndexFlatIP(self._dim)
        new_index.add(kept_vecs)
        self._index = new_index
        self._id_map = keep_ids
        for cid in to_remove:
            del self._metadata[cid]

        return len(to_remove)

    # ─────────────────────────────────────────────────────────────────────────
    # Read operations
    # ─────────────────────────────────────────────────────────────────────────

    def search(
        self, query_embedding: np.ndarray, top_k: int = 10
    ) -> list[dict]:
        """
        Search for the top_k most similar chunks.

        Returns a list of dicts with keys:
          chunk_id, text, document_id, metadata, score
        """
        if self._index.ntotal == 0:
            return []

        k = min(top_k, self._index.ntotal)
        vec = query_embedding.reshape(1, -1).astype(np.float32)
        scores, indices = self._index.search(vec, k)

        results = []
        for score, idx in zip(scores[0], indices[0]):
            if idx < 0 or idx >= len(self._id_map):
                continue
            chunk_id = self._id_map[idx]
            meta = self._metadata.get(chunk_id, {})
            results.append(
                {
                    "chunk_id": chunk_id,
                    "text": meta.get("text", ""),
                    "document_id": meta.get("document_id", ""),
                    "metadata": meta.get("metadata", {}),
                    "score": float(score),
                }
            )
        return results

    @property
    def total_chunks(self) -> int:
        return self._index.ntotal

    # ─────────────────────────────────────────────────────────────────────────
    # Persistence
    # ─────────────────────────────────────────────────────────────────────────

    def save(self) -> None:
        """Persist index and metadata to disk."""
        index_file = self._index_path / f"{self._index_name}.index"
        meta_file = self._index_path / f"{self._index_name}.meta.pkl"

        self._faiss.write_index(self._index, str(index_file))
        with open(meta_file, "wb") as f:
            pickle.dump({"id_map": self._id_map, "metadata": self._metadata}, f)
        logger.info("Saved FAISS index (%d vectors) to %s", self._index.ntotal, index_file)

    def _load(self) -> None:
        """Load persisted index from disk if available."""
        index_file = self._index_path / f"{self._index_name}.index"
        meta_file = self._index_path / f"{self._index_name}.meta.pkl"

        if index_file.exists() and meta_file.exists():
            try:
                self._index = self._faiss.read_index(str(index_file))
                with open(meta_file, "rb") as f:
                    data = pickle.load(f)
                self._id_map = data["id_map"]
                self._metadata = data["metadata"]
                logger.info(
                    "Loaded FAISS index: %d vectors from %s",
                    self._index.ntotal,
                    index_file,
                )
            except Exception as exc:
                logger.warning("Could not load FAISS index: %s — starting fresh", exc)


# ── Global singleton ──────────────────────────────────────────────────────────

_vector_store: FAISSVectorStore | None = None


def get_vector_store() -> FAISSVectorStore:
    """Return the singleton FAISS vector store."""
    global _vector_store
    if _vector_store is None:
        from backend.config import get_settings
        from rag_pipeline.embedder import get_embedder
        settings = get_settings()
        _vector_store = FAISSVectorStore(
            dimension=get_embedder().dimension,
            index_path=settings.faiss_index_path,
            index_name=settings.faiss_index_name,
        )
    return _vector_store
