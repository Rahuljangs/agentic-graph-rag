"""Quick test: ask a few questions through both pipelines to verify everything works.

Usage:
    python -m scripts.test_quick
"""

import logging
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

logging.basicConfig(
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    level=logging.INFO,
    datefmt="%H:%M:%S",
)
log = logging.getLogger("test_quick")

TEST_QUESTIONS = [
    "What is the most common type of skin cancer?",
    "What are the risk factors for basal cell carcinoma?",
    "How is squamous cell carcinoma treated?",
]


def test_graph_rag():
    """Test Graph RAG pipeline."""
    log.info("=" * 60)
    log.info("Testing GRAPH RAG pipeline")
    log.info("=" * 60)

    from src.agent.graph import MedicalQAAgent

    agent = MedicalQAAgent(mode="graph")

    for q in TEST_QUESTIONS:
        log.info("\nQ: %s", q)
        t0 = time.time()
        result = agent.ask(q)
        elapsed = time.time() - t0
        log.info("A: %s", result["answer"][:200])
        log.info("   [complexity=%s, depth=%s, %.1fs]",
                 result["query_complexity"],
                 result["retrieval_metadata"].get("strategy", {}).get("traversal_depth", "?"),
                 elapsed)
        time.sleep(2)

    log.info("\nGraph RAG test PASSED")


def test_traditional_rag():
    """Test Traditional RAG pipeline."""
    log.info("=" * 60)
    log.info("Testing TRADITIONAL RAG pipeline")
    log.info("=" * 60)

    from src.agent.graph import MedicalQAAgent

    agent = MedicalQAAgent(mode="traditional")

    for q in TEST_QUESTIONS:
        log.info("\nQ: %s", q)
        t0 = time.time()
        result = agent.ask(q)
        elapsed = time.time() - t0
        log.info("A: %s", result["answer"][:200])
        log.info("   [complexity=%s, mode=%s, %.1fs]",
                 result["query_complexity"], result["mode"], elapsed)
        time.sleep(2)

    log.info("\nTraditional RAG test PASSED")


def main():
    log.info("Quick test: verifying both RAG pipelines")
    log.info("")

    # Test Graph RAG first (doesn't need PGVector)
    try:
        test_graph_rag()
    except Exception as e:
        log.error("Graph RAG test FAILED: %s", e)
        import traceback
        traceback.print_exc()

    print("\n" + "=" * 60 + "\n")

    # Test Traditional RAG (needs PGVector)
    try:
        test_traditional_rag()
    except Exception as e:
        log.error("Traditional RAG test FAILED: %s", e)
        log.error("(Make sure PGVector is running and populated: docker compose up -d && python -m scripts.setup_pgvector)")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()
