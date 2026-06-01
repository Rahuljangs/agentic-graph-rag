"""Run evaluation on both RAG modes.

Usage:
    python -m scripts.run_evaluation --mode both --sample 200
    python -m scripts.run_evaluation --mode traditional --sample 50
    python -m scripts.run_evaluation --mode graph --sample 50
"""

import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.evaluation.runner import run_evaluation

logging.basicConfig(
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    level=logging.INFO,
    datefmt="%H:%M:%S",
)
log = logging.getLogger("run_evaluation")


def main():
    parser = argparse.ArgumentParser(description="Run agentic RAG evaluation")
    parser.add_argument("--mode", choices=["traditional", "graph", "both"], default="both")
    parser.add_argument("--sample", type=int, default=200, help="Number of questions")
    args = parser.parse_args()

    if args.mode in ("traditional", "both"):
        log.info("=" * 60)
        log.info("Running TRADITIONAL RAG evaluation (%d questions)", args.sample)
        log.info("=" * 60)
        trad_path = run_evaluation(mode="traditional", sample=args.sample)
        log.info("Traditional RAG predictions saved to: %s", trad_path)

    if args.mode in ("graph", "both"):
        log.info("=" * 60)
        log.info("Running GRAPH RAG evaluation (%d questions)", args.sample)
        log.info("=" * 60)
        graph_path = run_evaluation(mode="graph", sample=args.sample)
        log.info("Graph RAG predictions saved to: %s", graph_path)

    log.info("Done! Run scoring with: python -m scripts.score_results")


if __name__ == "__main__":
    main()
