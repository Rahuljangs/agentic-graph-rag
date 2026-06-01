"""Agent nodes for the LangGraph medical QA agent."""

from __future__ import annotations

import logging
import time

from google import genai

from src.config import GOOGLE_API_KEY, MODEL_NAME
from src.agent.state import AgentState
from src.agent.prompts import (
    QUERY_ANALYZER_PROMPT,
    TRAVERSAL_PLANNER_PROMPT,
    ANSWER_GENERATION_PROMPT,
    SUFFICIENCY_CHECK_PROMPT,
)

logger = logging.getLogger(__name__)

_gemini_client = None


def _get_llm():
    global _gemini_client
    if _gemini_client is None:
        _gemini_client = genai.Client(api_key=GOOGLE_API_KEY)
    return _gemini_client


def _generate(prompt: str, temperature: float = 0.0, max_retries: int = 3) -> str:
    client = _get_llm()
    for attempt in range(max_retries):
        try:
            response = client.models.generate_content(
                model=MODEL_NAME,
                contents=prompt,
                config={"temperature": temperature, "max_output_tokens": 2048},
            )
            return response.text or ""
        except Exception as e:
            if "429" in str(e) or "quota" in str(e).lower():
                wait = 5 * (attempt + 1)
                logger.warning("Rate limited, waiting %ds...", wait)
                time.sleep(wait)
            elif attempt == max_retries - 1:
                logger.error("LLM call failed: %s", e)
                return ""
            else:
                time.sleep(2)
    return ""


def analyze_query(state: AgentState) -> dict:
    """Analyze query complexity and type."""
    question = state["question"]
    prompt = QUERY_ANALYZER_PROMPT.format(question=question)
    response = _generate(prompt)

    complexity = "simple"
    query_type = "fact_retrieval"

    for line in response.strip().split("\n"):
        line = line.strip()
        if line.startswith("COMPLEXITY:"):
            val = line.split(":", 1)[1].strip().lower()
            if val in ("simple", "moderate", "complex", "multi_hop"):
                complexity = val
        elif line.startswith("TYPE:"):
            val = line.split(":", 1)[1].strip().lower()
            if val in ("fact_retrieval", "complex_reasoning", "summarization", "creative"):
                query_type = val

    logger.info("Query analysis: complexity=%s, type=%s", complexity, query_type)
    return {"query_complexity": complexity, "query_type": query_type}


def plan_traversal(state: AgentState) -> dict:
    """Plan graph traversal parameters based on query analysis (graph mode only)."""
    mode = state.get("mode", "traditional")
    if mode != "graph":
        return {
            "traversal_depth": 2,
            "beam_size": 10,
            "anchor_top_k": 10,
            "query_update_weight": 1.0,
            "traversal_reasoning": "N/A (traditional mode)",
        }

    question = state["question"]
    complexity = state.get("query_complexity", "simple")
    query_type = state.get("query_type", "fact_retrieval")

    prompt = TRAVERSAL_PLANNER_PROMPT.format(
        question=question,
        complexity=complexity,
        query_type=query_type,
    )
    response = _generate(prompt)

    depth = 2
    beam = 10
    anchor = 10
    weight = 1.0
    reasoning = ""

    for line in response.strip().split("\n"):
        line = line.strip()
        if line.startswith("DEPTH:"):
            try:
                depth = max(1, min(4, int(line.split(":", 1)[1].strip())))
            except ValueError:
                pass
        elif line.startswith("BEAM:"):
            try:
                beam = max(5, min(20, int(line.split(":", 1)[1].strip())))
            except ValueError:
                pass
        elif line.startswith("ANCHOR:"):
            try:
                anchor = max(5, min(15, int(line.split(":", 1)[1].strip())))
            except ValueError:
                pass
        elif line.startswith("WEIGHT:"):
            try:
                weight = max(0.0, min(1.0, float(line.split(":", 1)[1].strip())))
            except ValueError:
                pass
        elif line.startswith("REASONING:"):
            reasoning = line.split(":", 1)[1].strip()

    logger.info(
        "Traversal plan: depth=%d, beam=%d, anchor_k=%d, weight=%.1f — %s",
        depth, beam, anchor, weight, reasoning,
    )
    return {
        "traversal_depth": depth,
        "beam_size": beam,
        "anchor_top_k": anchor,
        "query_update_weight": weight,
        "traversal_reasoning": reasoning,
    }


_graph_retriever_cache = None
_traditional_retriever_cache = None


def retrieve(state: AgentState) -> dict:
    """Retrieve context using either traditional or graph RAG."""
    global _graph_retriever_cache, _traditional_retriever_cache

    mode = state.get("mode", "traditional")
    question = state["question"]

    if mode == "traditional":
        from src.traditional_rag.retriever import TraditionalRetriever

        if _traditional_retriever_cache is None:
            _traditional_retriever_cache = TraditionalRetriever()
        retriever = _traditional_retriever_cache
        context = retriever.retrieve_as_context(question)
        metadata = {"mode": "traditional", "top_k": retriever.top_k}
    else:
        from src.graph_rag.retriever import GraphRetriever, TraversalStrategy

        strategy = TraversalStrategy(
            traversal_depth=state.get("traversal_depth", 2),
            beam_size=state.get("beam_size", 10),
            anchor_top_k=state.get("anchor_top_k", 10),
            query_update_weight=state.get("query_update_weight", 1.0),
            result_top_n=8,
            reasoning=state.get("traversal_reasoning", ""),
        )

        if _graph_retriever_cache is None:
            _graph_retriever_cache = GraphRetriever()
        result = _graph_retriever_cache.retrieve_with_metadata(question, strategy)
        context = result["context"]
        metadata = {
            "mode": "graph",
            "strategy": result["strategy_used"],
            "num_results": result["num_results"],
        }

    logger.info("Retrieved context: %d chars (%s mode)", len(context), mode)
    return {"retrieved_context": context, "retrieval_metadata": metadata}


def generate_answer(state: AgentState) -> dict:
    """Generate an answer from the retrieved context."""
    prompt = ANSWER_GENERATION_PROMPT.format(
        context=state.get("retrieved_context", ""),
        question=state["question"],
    )
    answer = _generate(prompt, temperature=0.1)
    logger.info("Generated answer: %d chars", len(answer))
    return {"generated_answer": answer}


def check_sufficiency(state: AgentState) -> dict:
    """Check if the generated answer is sufficient."""
    retry_count = state.get("retry_count", 0)
    max_retries = state.get("max_retries", 1)
    mode = state.get("mode", "traditional")
    answer = state.get("generated_answer", "")

    if retry_count >= max_retries:
        return {"is_sufficient": True, "final_answer": answer}

    context = state.get("retrieved_context", "")
    context_preview = context[:500] + "..." if len(context) > 500 else context

    prompt = SUFFICIENCY_CHECK_PROMPT.format(
        question=state["question"],
        answer=answer,
        context_preview=context_preview,
    )
    response = _generate(prompt).strip().upper()

    if "YES" in response:
        return {"is_sufficient": True, "final_answer": answer}

    # Not sufficient - adjust params for retry
    new_retry = retry_count + 1
    if mode == "graph":
        new_depth = min(4, state.get("traversal_depth", 2) + 1)
        new_beam = min(20, state.get("beam_size", 10) + 5)
        logger.info("Insufficient answer, retrying with depth=%d, beam=%d", new_depth, new_beam)
        return {
            "is_sufficient": False,
            "retry_count": new_retry,
            "traversal_depth": new_depth,
            "beam_size": new_beam,
        }
    else:
        return {"is_sufficient": True, "final_answer": answer, "retry_count": new_retry}


def finalize(state: AgentState) -> dict:
    """Finalize the answer."""
    answer = state.get("final_answer") or state.get("generated_answer", "I don't know.")
    return {"final_answer": answer}
