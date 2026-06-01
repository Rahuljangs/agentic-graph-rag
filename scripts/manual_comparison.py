"""Run 10 diverse questions through both RAG modes and compare results."""

import sys
import json
import time
import logging
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

logging.basicConfig(
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    level=logging.WARNING,
    datefmt="%H:%M:%S",
)

from src.config import MEDICAL_QUESTIONS_PATH
from src.agent.graph import MedicalQAAgent

# Pick 10 diverse questions (2-3 per type)
with open(MEDICAL_QUESTIONS_PATH) as f:
    all_questions = json.load(f)

by_type = {}
for q in all_questions:
    by_type.setdefault(q["question_type"], []).append(q)

selected = []
selected.extend(by_type["Fact Retrieval"][:3])
selected.extend(by_type["Complex Reasoning"][:3])
selected.extend(by_type["Contextual Summarize"][:2])
selected.extend(by_type["Creative Generation"][:2])

print("=" * 80)
print("  MANUAL COMPARISON: Traditional RAG vs Graph RAG (10 questions)")
print("=" * 80)

results = []

# Run Graph RAG
print("\n>>> Loading Graph RAG agent...")
graph_agent = MedicalQAAgent(mode="graph")
print(">>> Loading Traditional RAG agent...")
trad_agent = MedicalQAAgent(mode="traditional")

for i, q in enumerate(selected, 1):
    print(f"\n{'─' * 80}")
    print(f"  [{i}/10] {q['question_type']}")
    print(f"{'─' * 80}")
    print(f"Q: {q['question']}")
    print(f"GOLD: {q['answer'][:200]}")

    # Graph RAG
    t0 = time.time()
    g_result = graph_agent.ask(q["question"])
    g_time = time.time() - t0

    time.sleep(3)

    # Traditional RAG
    t0 = time.time()
    t_result = trad_agent.ask(q["question"])
    t_time = time.time() - t0

    print(f"\n  GRAPH RAG ({g_time:.1f}s, complexity={g_result['query_complexity']}):")
    strat = g_result["retrieval_metadata"].get("strategy", {})
    if strat:
        print(f"    [depth={strat.get('traversal_depth')}, beam={strat.get('beam_size')}, anchor={strat.get('anchor_top_k')}]")
    print(f"    {g_result['answer'][:300]}")

    print(f"\n  TRADITIONAL RAG ({t_time:.1f}s):")
    print(f"    {t_result['answer'][:300]}")

    results.append({
        "id": q["id"],
        "question": q["question"],
        "question_type": q["question_type"],
        "gold_answer": q["answer"],
        "graph_answer": g_result["answer"],
        "traditional_answer": t_result["answer"],
        "graph_complexity": g_result["query_complexity"],
        "graph_strategy": strat,
        "graph_time": g_time,
        "traditional_time": t_time,
    })

    time.sleep(3)

# Save results for reference
output_path = Path(__file__).parent.parent / "results" / "manual_comparison.json"
output_path.parent.mkdir(parents=True, exist_ok=True)
with open(output_path, "w") as f:
    json.dump(results, f, indent=2, ensure_ascii=False)

print(f"\n{'=' * 80}")
print(f"  SUMMARY")
print(f"{'=' * 80}")
print(f"Results saved to: {output_path}")
print(f"Total questions: {len(results)}")
avg_g = sum(r["graph_time"] for r in results) / len(results)
avg_t = sum(r["traditional_time"] for r in results) / len(results)
print(f"Avg time - Graph: {avg_g:.1f}s, Traditional: {avg_t:.1f}s")
