"""Local file-based vector store for traditional RAG.

Uses numpy cosine similarity for retrieval (no external DB needed).
Persists embeddings to a JSON file for reuse across runs.
"""

from __future__ import annotations

import json
import logging
import time
from pathlib import Path
from typing import List, Tuple

import numpy as np

from src.config import GOOGLE_API_KEY, EMBEDDING_MODEL, PROJECT_ROOT

logger = logging.getLogger(__name__)

STORE_PATH = PROJECT_ROOT / "data" / "traditional_rag_store.json"


def _get_embedding_client():
    from google import genai
    return genai.Client(api_key=GOOGLE_API_KEY)


def embed_texts(texts: List[str], batch_size: int = 100) -> List[List[float]]:
    """Embed a list of texts using Gemini embedding model."""
    client = _get_embedding_client()
    all_embeddings = []

    for i in range(0, len(texts), batch_size):
        batch = texts[i : i + batch_size]
        for attempt in range(5):
            try:
                result = client.models.embed_content(
                    model=EMBEDDING_MODEL,
                    contents=batch,
                )
                all_embeddings.extend([list(e.values) for e in result.embeddings])
                break
            except Exception as e:
                if "429" in str(e) or "quota" in str(e).lower():
                    wait = 10 * (attempt + 1)
                    logger.warning("Rate limited, waiting %ds...", wait)
                    time.sleep(wait)
                else:
                    raise
        logger.info("Embedded %d/%d texts", min(i + batch_size, len(texts)), len(texts))
        time.sleep(0.5)

    return all_embeddings


def embed_single(text: str) -> List[float]:
    """Embed a single text."""
    client = _get_embedding_client()
    for attempt in range(3):
        try:
            result = client.models.embed_content(model=EMBEDDING_MODEL, contents=text)
            return list(result.embeddings[0].values)
        except Exception as e:
            if "429" in str(e):
                time.sleep(5 * (attempt + 1))
            else:
                raise
    return []


class LocalVectorStore:
    """File-based vector store using numpy cosine similarity."""

    def __init__(self, store_path: Path = STORE_PATH):
        self.store_path = store_path
        self.chunks: List[dict] = []
        self.embeddings: np.ndarray | None = None
        self._loaded = False

    def _load(self):
        if self._loaded:
            return
        if self.store_path.exists():
            with open(self.store_path, "r") as f:
                data = json.load(f)
            self.chunks = data["chunks"]
            self.embeddings = np.array(data["embeddings"], dtype=np.float32)
            self._loaded = True
            logger.info("Loaded store: %d chunks", len(self.chunks))
        else:
            self._loaded = True

    def save(self):
        """Persist the store to disk."""
        self.store_path.parent.mkdir(parents=True, exist_ok=True)
        data = {
            "chunks": self.chunks,
            "embeddings": self.embeddings.tolist() if self.embeddings is not None else [],
        }
        with open(self.store_path, "w") as f:
            json.dump(data, f)
        logger.info("Saved store: %d chunks to %s", len(self.chunks), self.store_path)

    def insert_chunks(self, chunks: List[dict], embeddings: List[List[float]]):
        """Insert chunks with their embeddings."""
        self.chunks = chunks
        self.embeddings = np.array(embeddings, dtype=np.float32)
        self.save()
        logger.info("Inserted %d chunks into local store", len(chunks))

    def similarity_search(self, query_embedding: List[float], top_k: int = 8) -> List[Tuple[str, str, float]]:
        """Return top-K most similar chunks as (id, content, score) tuples."""
        self._load()
        if self.embeddings is None or len(self.chunks) == 0:
            return []

        query_vec = np.array(query_embedding, dtype=np.float32)
        query_norm = query_vec / (np.linalg.norm(query_vec) + 1e-10)

        norms = np.linalg.norm(self.embeddings, axis=1, keepdims=True) + 1e-10
        normalized = self.embeddings / norms

        scores = normalized @ query_norm
        top_indices = np.argsort(scores)[::-1][:top_k]

        results = []
        for idx in top_indices:
            results.append((
                self.chunks[idx]["id"],
                self.chunks[idx]["text"],
                float(scores[idx]),
            ))
        return results

    def count(self) -> int:
        self._load()
        return len(self.chunks)

    def is_populated(self) -> bool:
        self._load()
        return len(self.chunks) > 0
