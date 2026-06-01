"""Graph RAG retriever using AtomicRAG with agent-controlled traversal parameters."""

from __future__ import annotations

import logging
import sys
from dataclasses import dataclass
from typing import List, Optional

from src.config import ATOMICRAG_PATH, GOOGLE_API_KEY, MODEL_NAME, EMBEDDING_MODEL

sys.path.insert(0, str(ATOMICRAG_PATH))

logger = logging.getLogger(__name__)


@dataclass
class TraversalStrategy:
    """Agent-decided traversal parameters for graph retrieval."""
    traversal_depth: int = 2
    beam_size: int = 10
    anchor_top_k: int = 10
    query_update_weight: float = 1.0
    result_top_n: int = 8
    reasoning: str = ""


class GraphRetriever:
    """Retrieves from AtomicRAG knowledge graph with dynamic traversal control."""

    def __init__(self, graph=None):
        from atomicrag.integrations.gemini import GeminiLLM, GeminiEmbedding

        if graph is None:
            from src.graph_rag.loader import load_medical_graph
            graph = load_medical_graph()

        self.graph = graph
        self.llm = GeminiLLM(api_key=GOOGLE_API_KEY, model=MODEL_NAME)
        self.embedding = GeminiEmbedding(api_key=GOOGLE_API_KEY, model=EMBEDDING_MODEL)

    def retrieve(
        self,
        query: str,
        strategy: Optional[TraversalStrategy] = None,
    ) -> List[dict]:
        """Retrieve relevant knowledge units using graph traversal.

        Args:
            query: The user question
            strategy: Agent-controlled traversal parameters. None uses defaults.

        Returns:
            List of dicts with keys: content, score, entities, metadata
        """
        from atomicrag import RetrievePipeline, AtomicRAGConfig

        s = strategy or TraversalStrategy()

        config = AtomicRAGConfig(
            traversal_depth=s.traversal_depth,
            beam_size=s.beam_size,
            anchor_top_k=s.anchor_top_k,
            query_update_weight=s.query_update_weight,
            result_top_n=s.result_top_n,
            verbose=False,
        )

        retriever = RetrievePipeline(
            graph=self.graph,
            llm=self.llm,
            embedding=self.embedding,
            config=config,
        )

        results = retriever.search(query)

        return [
            {
                "content": item.content,
                "score": item.score,
                "entities": item.entity_names if hasattr(item, "entity_names") else [],
                "knowledge_unit_ids": item.knowledge_unit_ids if hasattr(item, "knowledge_unit_ids") else [],
            }
            for item in results.items
        ]

    def retrieve_as_context(
        self,
        query: str,
        strategy: Optional[TraversalStrategy] = None,
    ) -> str:
        """Retrieve and format as a single context string."""
        results = self.retrieve(query, strategy)
        if not results:
            return "No relevant information found."
        return "\n\n".join(r["content"] for r in results)

    def retrieve_with_metadata(
        self,
        query: str,
        strategy: Optional[TraversalStrategy] = None,
    ) -> dict:
        """Retrieve with full metadata for evaluation."""
        results = self.retrieve(query, strategy)
        context = "\n\n".join(r["content"] for r in results) if results else ""
        return {
            "context": context,
            "results": results,
            "strategy_used": {
                "traversal_depth": (strategy or TraversalStrategy()).traversal_depth,
                "beam_size": (strategy or TraversalStrategy()).beam_size,
                "anchor_top_k": (strategy or TraversalStrategy()).anchor_top_k,
                "query_update_weight": (strategy or TraversalStrategy()).query_update_weight,
                "reasoning": (strategy or TraversalStrategy()).reasoning,
            },
            "num_results": len(results),
        }
