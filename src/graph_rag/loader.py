"""Load AtomicRAG knowledge graph from pre-built JSON."""

from __future__ import annotations

import logging
import sys
from pathlib import Path

from src.config import ATOMICRAG_PATH, MEDICAL_GRAPH_PATH

sys.path.insert(0, str(ATOMICRAG_PATH))

logger = logging.getLogger(__name__)


def load_medical_graph():
    """Load the pre-built medical knowledge graph from AtomicRAG benchmark."""
    from atomicrag.models.graph import KnowledgeGraph

    logger.info("Loading AtomicRAG medical graph from %s...", MEDICAL_GRAPH_PATH.name)
    graph = KnowledgeGraph.from_json(str(MEDICAL_GRAPH_PATH))
    logger.info(
        "Graph loaded: %d chunks, %d KUs, %d entities, %d edges",
        len(graph.chunks),
        len(graph.knowledge_units),
        len(graph.entities),
        len(graph.edges),
    )
    return graph
