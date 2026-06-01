"""Scoring and comparison report generation.

Computes ACC = 0.75 * Factuality(F1) + 0.25 * SemanticSimilarity
using Gemini as the LLM judge.
"""

from __future__ import annotations

import asyncio
import json
import logging
import time
from pathlib import Path
from typing import Dict, List

import numpy as np

from src.config import GOOGLE_API_KEY, EMBEDDING_MODEL, PROJECT_ROOT

logger = logging.getLogger(__name__)

RESULTS_DIR = PROJECT_ROOT / "results"

STATEMENT_PROMPT = """Generate concise independent statements from the given text that represent factual claims.
Respond ONLY with a JSON array of strings. Do not include any other text.

Input Text:
{text}

Generated Statements:"""

CLASSIFICATION_PROMPT = """Analyze statements from an answer compared to ground truth. Classify each answer statement as:
- TP (True Positive): Statement supported by ground truth
- FP (False Positive): Statement NOT supported by ground truth

Also identify FN (False Negative): Ground truth facts missing from the answer.

Answer statements: {answer_statements}
Ground truth statements: {gt_statements}

Respond in JSON format:
{{"TP": [list of TP statements], "FP": [list of FP statements], "FN": [list of FN ground truth statements]}}
"""


class GeminiScorer:
    """Compute ACC scores using Gemini as judge."""

    def __init__(self):
        from google import genai
        self._client = genai.Client(api_key=GOOGLE_API_KEY)
        self._model = "gemini-2.5-flash"

    def _generate(self, prompt: str, max_retries: int = 5) -> str:
        for attempt in range(max_retries):
            try:
                resp = self._client.models.generate_content(
                    model=self._model,
                    contents=prompt,
                    config={"temperature": 0.0, "max_output_tokens": 4096},
                )
                raw = resp.text or ""
                if raw.startswith("```"):
                    lines = raw.split("\n")
                    lines = [l for l in lines if not l.strip().startswith("```")]
                    raw = "\n".join(lines).strip()
                return raw
            except Exception as e:
                if "429" in str(e) or "quota" in str(e).lower():
                    wait = min(10 * (attempt + 1), 60)
                    logger.warning("Rate limited, waiting %ds...", wait)
                    time.sleep(wait)
                elif attempt == max_retries - 1:
                    logger.error("Scorer LLM failed: %s", e)
                    return ""
                else:
                    time.sleep(3)
        return ""

    def _embed(self, text: str) -> List[float]:
        result = self._client.models.embed_content(model=EMBEDDING_MODEL, contents=text)
        return list(result.embeddings[0].values)

    def _extract_statements(self, text: str) -> List[str]:
        if not text.strip():
            return []
        prompt = STATEMENT_PROMPT.format(text=text)
        response = self._generate(prompt)
        try:
            statements = json.loads(response)
            if isinstance(statements, list):
                return [s for s in statements if isinstance(s, str)]
        except json.JSONDecodeError:
            pass
        return [s.strip() for s in text.split(". ") if s.strip()]

    def _classify_statements(
        self, answer_stmts: List[str], gt_stmts: List[str]
    ) -> Dict[str, int]:
        if not answer_stmts and not gt_stmts:
            return {"tp": 0, "fp": 0, "fn": 0}

        prompt = CLASSIFICATION_PROMPT.format(
            answer_statements=json.dumps(answer_stmts),
            gt_statements=json.dumps(gt_stmts),
        )
        response = self._generate(prompt)
        try:
            data = json.loads(response)
            return {
                "tp": len(data.get("TP", [])),
                "fp": len(data.get("FP", [])),
                "fn": len(data.get("FN", [])),
            }
        except json.JSONDecodeError:
            return {"tp": 0, "fp": len(answer_stmts), "fn": len(gt_stmts)}

    def _cosine_similarity(self, a: List[float], b: List[float]) -> float:
        a_arr = np.array(a)
        b_arr = np.array(b)
        dot = np.dot(a_arr, b_arr)
        norm = np.linalg.norm(a_arr) * np.linalg.norm(b_arr)
        if norm == 0:
            return 0.0
        return float(dot / norm)

    def compute_acc(self, generated_answer: str, gold_answer: str) -> Dict:
        """Compute Answer Accuracy for a single prediction.

        ACC = 0.75 * Factuality(F1) + 0.25 * SemanticSimilarity
        """
        answer_stmts = self._extract_statements(generated_answer)
        time.sleep(1)
        gt_stmts = self._extract_statements(gold_answer)
        time.sleep(1)

        if not answer_stmts and not gt_stmts:
            return {"acc": 0.0, "factuality": 0.0, "similarity": 0.0, "status": "EMPTY"}

        classification = self._classify_statements(answer_stmts, gt_stmts)
        time.sleep(1)

        tp, fp, fn = classification["tp"], classification["fp"], classification["fn"]
        precision = tp / (tp + fp + 1e-10)
        recall = tp / (tp + fn + 1e-10)
        f1 = 2 * precision * recall / (precision + recall + 1e-10)

        # Semantic similarity
        try:
            gen_emb = self._embed(generated_answer)
            gold_emb = self._embed(gold_answer)
            similarity = max(0.0, self._cosine_similarity(gen_emb, gold_emb))
        except Exception:
            similarity = 0.0

        acc = 0.75 * f1 + 0.25 * similarity

        return {
            "acc": acc,
            "factuality": f1,
            "similarity": similarity,
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "status": "OK",
        }


def score_predictions(predictions_path: Path, output_path: Path = None) -> Dict:
    """Score a predictions file and generate comparison metrics.

    Returns per-type ACC scores.
    """
    with open(predictions_path, "r") as f:
        predictions = json.load(f)

    scorer = GeminiScorer()

    type_map = {
        "Fact Retrieval": "type1",
        "Complex Reasoning": "type2",
        "Contextual Summarize": "type3",
        "Creative Generation": "type4",
    }

    results_by_type = {v: [] for v in type_map.values()}
    all_scores = []

    for i, pred in enumerate(predictions):
        type_key = type_map.get(pred["question_type"])
        if not type_key:
            continue

        logger.info("[%d/%d] Scoring: %s...", i + 1, len(predictions), pred["question"][:40])

        score = scorer.compute_acc(pred["generated_answer"], pred["gold_answer"])
        score["id"] = pred["id"]
        score["question_type"] = pred["question_type"]
        results_by_type[type_key].append(score)
        all_scores.append(score)

        time.sleep(2)

    # Aggregate
    summary = {}
    for type_key, scores in results_by_type.items():
        valid = [s for s in scores if s["status"] == "OK"]
        if valid:
            summary[type_key] = {
                "answer_correctness": float(np.mean([s["acc"] for s in valid])),
                "factuality": float(np.mean([s["factuality"] for s in valid])),
                "similarity": float(np.mean([s["similarity"] for s in valid])),
                "n_evaluated": len(valid),
            }

    # Overall average
    all_valid = [s for s in all_scores if s["status"] == "OK"]
    if all_valid:
        summary["overall"] = {
            "answer_correctness": float(np.mean([s["acc"] for s in all_valid])),
            "factuality": float(np.mean([s["factuality"] for s in all_valid])),
            "similarity": float(np.mean([s["similarity"] for s in all_valid])),
            "n_evaluated": len(all_valid),
        }

    if output_path:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with open(output_path, "w") as f:
            json.dump(summary, f, indent=2)
        logger.info("Scores saved to %s", output_path)

    return summary


def generate_comparison_report(
    traditional_scores_path: Path,
    graph_scores_path: Path,
    output_path: Path = None,
) -> str:
    """Generate a comparison report between traditional and graph RAG scores."""
    with open(traditional_scores_path) as f:
        trad = json.load(f)
    with open(graph_scores_path) as f:
        graph = json.load(f)

    type_labels = {
        "type1": "Fact Retrieval",
        "type2": "Complex Reasoning",
        "type3": "Contextual Summarize",
        "type4": "Creative Generation",
    }

    lines = [
        "=" * 70,
        "  AGENTIC RAG COMPARISON: Traditional vs Graph RAG",
        "=" * 70,
        "",
        f"{'Question Type':<25} {'Traditional ACC':>15} {'Graph RAG ACC':>15} {'Delta':>10}",
        "-" * 70,
    ]

    for type_key, label in type_labels.items():
        trad_acc = trad.get(type_key, {}).get("answer_correctness", 0) * 100
        graph_acc = graph.get(type_key, {}).get("answer_correctness", 0) * 100
        delta = graph_acc - trad_acc
        sign = "+" if delta >= 0 else ""
        lines.append(f"{label:<25} {trad_acc:>14.2f}% {graph_acc:>14.2f}% {sign}{delta:>8.2f}%")

    lines.append("-" * 70)

    trad_overall = trad.get("overall", {}).get("answer_correctness", 0) * 100
    graph_overall = graph.get("overall", {}).get("answer_correctness", 0) * 100
    delta_overall = graph_overall - trad_overall
    sign = "+" if delta_overall >= 0 else ""
    lines.append(f"{'OVERALL':<25} {trad_overall:>14.2f}% {graph_overall:>14.2f}% {sign}{delta_overall:>8.2f}%")
    lines.append("=" * 70)

    report = "\n".join(lines)

    if output_path:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with open(output_path, "w") as f:
            f.write(report)

    return report
