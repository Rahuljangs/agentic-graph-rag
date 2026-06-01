"""Agent state definition for LangGraph (TypedDict-based)."""

from __future__ import annotations

from typing import Literal, TypedDict


class AgentState(TypedDict, total=False):
    """State passed between nodes in the agent graph."""

    question: str
    mode: Literal["traditional", "graph"]

    # Query analysis
    query_complexity: Literal["simple", "moderate", "complex", "multi_hop"]
    query_type: str

    # Traversal strategy (graph mode only)
    traversal_depth: int
    beam_size: int
    anchor_top_k: int
    query_update_weight: float
    traversal_reasoning: str

    # Retrieval results
    retrieved_context: str
    retrieval_metadata: dict

    # Generation
    generated_answer: str
    is_sufficient: bool
    retry_count: int
    max_retries: int

    # Final output
    final_answer: str
