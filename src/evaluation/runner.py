"""Evaluation runner: runs the agent on medical questions in both modes."""

from __future__ import annotations

import json
import logging
import time
from pathlib import Path
from typing import List, Optional

from src.config import MEDICAL_QUESTIONS_PATH, PROJECT_ROOT
from src.agent.graph import MedicalQAAgent

logger = logging.getLogger(__name__)

RESULTS_DIR = PROJECT_ROOT / "results"


def load_questions(sample: Optional[int] = None, balanced: bool = True) -> List[dict]:
    """Load medical questions, optionally sampling a balanced subset."""
    with open(MEDICAL_QUESTIONS_PATH, "r", encoding="utf-8") as f:
        questions = json.load(f)

    if sample and balanced:
        by_type = {}
        for q in questions:
            by_type.setdefault(q["question_type"], []).append(q)

        per_type = sample // len(by_type)
        sampled = []
        for qtype, qs in by_type.items():
            sampled.extend(qs[:per_type])
        return sampled

    if sample:
        return questions[:sample]

    return questions


def run_evaluation(
    mode: str = "graph",
    sample: int = 200,
    output_suffix: str = "",
) -> Path:
    """Run the agent on questions and save predictions.

    Args:
        mode: "traditional" or "graph"
        sample: Number of questions to evaluate
        output_suffix: Additional suffix for output filename

    Returns:
        Path to the saved predictions file
    """
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    questions = load_questions(sample=sample, balanced=True)
    agent = MedicalQAAgent(mode=mode)

    suffix = f"_{output_suffix}" if output_suffix else ""
    output_path = RESULTS_DIR / f"predictions_{mode}{suffix}.json"
    checkpoint_path = RESULTS_DIR / f"checkpoint_{mode}{suffix}.json"

    # Load checkpoint if exists
    done_ids = set()
    results = []
    if checkpoint_path.exists():
        with open(checkpoint_path, "r") as f:
            results = json.load(f)
        done_ids = {r["id"] for r in results}
        logger.info("Resuming from checkpoint: %d already done", len(done_ids))

    remaining = [q for q in questions if q["id"] not in done_ids]
    total = len(questions)
    done_count = len(done_ids)

    logger.info(
        "Running %s mode: %d total, %d remaining",
        mode, total, len(remaining)
    )

    for i, q in enumerate(remaining):
        t0 = time.time()
        try:
            result = agent.ask(q["question"])
            prediction = {
                "id": q["id"],
                "question": q["question"],
                "question_type": q["question_type"],
                "source": q.get("source", "Medical"),
                "generated_answer": result["answer"],
                "gold_answer": q.get("answer", ""),
                "evidence": q.get("evidence", []),
                "context": "",
                "mode": mode,
                "query_complexity": result["query_complexity"],
                "retrieval_metadata": result["retrieval_metadata"],
            }
        except Exception as e:
            logger.error("Failed on question %s: %s", q["id"], e)
            prediction = {
                "id": q["id"],
                "question": q["question"],
                "question_type": q["question_type"],
                "source": q.get("source", "Medical"),
                "generated_answer": "I don't know",
                "gold_answer": q.get("answer", ""),
                "evidence": q.get("evidence", []),
                "context": "",
                "mode": mode,
                "query_complexity": "unknown",
                "retrieval_metadata": {"error": str(e)},
            }

        elapsed = time.time() - t0
        results.append(prediction)
        done_count += 1

        # Save checkpoint every 10 questions
        if done_count % 10 == 0 or done_count == total:
            with open(checkpoint_path, "w") as f:
                json.dump(results, f, indent=2, ensure_ascii=False)

        if done_count % 5 == 0 or done_count == total:
            logger.info(
                "[%d/%d] %.1fs — %s: %s...",
                done_count, total, elapsed, mode, q["question"][:50]
            )

    # Save final results
    with open(output_path, "w") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)

    logger.info("Saved %d predictions to %s", len(results), output_path)
    return output_path
