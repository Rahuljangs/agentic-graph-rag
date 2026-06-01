"""Traditional RAG retriever using local vector store with cosine similarity."""

from __future__ import annotations

import logging
from typing import List

from src.config import RETRIEVAL_TOP_K
from src.traditional_rag.vector_store import LocalVectorStore, embed_single

logger = logging.getLogger(__name__)


class TraditionalRetriever:
    """Retrieves relevant chunks using cosine similarity over embedded chunks."""

    def __init__(self, top_k: int = RETRIEVAL_TOP_K):
        self.store = LocalVectorStore()
        self.top_k = top_k

    def retrieve(self, query: str, top_k: int | None = None) -> List[dict]:
        """Retrieve top-K relevant chunks for the query.

        Returns list of dicts with keys: id, content, score
        """
        k = top_k or self.top_k
        query_embedding = embed_single(query)
        results = self.store.similarity_search(query_embedding, top_k=k)

        return [
            {"id": r[0], "content": r[1], "score": r[2]}
            for r in results
        ]

    def retrieve_as_context(self, query: str, top_k: int | None = None) -> str:
        """Retrieve and format as a single context string."""
        results = self.retrieve(query, top_k)
        if not results:
            return "No relevant information found."
        return "\n\n".join(r["content"] for r in results)
