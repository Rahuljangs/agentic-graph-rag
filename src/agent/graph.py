"""LangGraph agent definition for medical QA."""

from __future__ import annotations

import logging
from typing import Literal

from langgraph.graph import StateGraph, END

from src.agent.state import AgentState
from src.agent import nodes

logger = logging.getLogger(__name__)


def should_retry(state: AgentState) -> Literal["retrieve", "finalize"]:
    """Decide whether to retry retrieval or finalize."""
    if state.get("is_sufficient", False) or state.get("retry_count", 0) >= state.get("max_retries", 1):
        return "finalize"
    return "retrieve"


def build_agent_graph():
    """Build the LangGraph agent for medical QA.

    Flow:
        analyze_query -> plan_traversal -> retrieve -> generate -> check -> retry/finalize
    """
    graph = StateGraph(AgentState)

    graph.add_node("analyze_query", nodes.analyze_query)
    graph.add_node("plan_traversal", nodes.plan_traversal)
    graph.add_node("retrieve", nodes.retrieve)
    graph.add_node("generate_answer", nodes.generate_answer)
    graph.add_node("check_sufficiency", nodes.check_sufficiency)
    graph.add_node("finalize", nodes.finalize)

    graph.set_entry_point("analyze_query")
    graph.add_edge("analyze_query", "plan_traversal")
    graph.add_edge("plan_traversal", "retrieve")
    graph.add_edge("retrieve", "generate_answer")
    graph.add_edge("generate_answer", "check_sufficiency")
    graph.add_conditional_edges("check_sufficiency", should_retry)
    graph.add_edge("finalize", END)

    return graph.compile()


class MedicalQAAgent:
    """High-level interface for the medical QA agent."""

    def __init__(self, mode: Literal["traditional", "graph"] = "graph"):
        self.mode = mode
        self.app = build_agent_graph()

    def ask(self, question: str) -> dict:
        """Ask a question and get the full result with metadata."""
        initial_state: AgentState = {
            "question": question,
            "mode": self.mode,
            "retry_count": 0,
            "max_retries": 1,
            "is_sufficient": False,
        }
        final_state = self.app.invoke(initial_state)

        return {
            "question": question,
            "answer": final_state.get("final_answer", ""),
            "mode": self.mode,
            "query_complexity": final_state.get("query_complexity", ""),
            "query_type": final_state.get("query_type", ""),
            "retrieval_metadata": final_state.get("retrieval_metadata", {}),
            "context_length": len(final_state.get("retrieved_context", "")),
            "retry_count": final_state.get("retry_count", 0),
        }

    def answer(self, question: str) -> str:
        """Simple interface: returns just the answer string."""
        result = self.ask(question)
        return result["answer"]
