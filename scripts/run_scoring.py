"""Score all 200 predictions for both modes using 6 metrics.

Metrics:
1. Answer Correctness (ACC) - F1 factuality + semantic similarity
2. Faithfulness - Are answer claims supported by retrieved context?
3. Context Relevance - Is retrieved context relevant to the question?
4. Context Recall - Does context cover gold answer facts?
5. Answer Relevance - Does the answer address the question?
6. ROUGE-L - Lexical overlap (no LLM needed)

Usage:
    python -m scripts.run_scoring
"""

import json
import logging
import sys
import time
from pathlib import Path
from typing import Dict, List

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import GOOGLE_API_KEY, MODEL_NAME, EMBEDDING_MODEL

logging.basicConfig(
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    level=logging.INFO,
    datefmt="%H:%M:%S",
)
log = logging.getLogger("scoring")

RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"

from google import genai

_client = None


def get_client():
    global _client
    if _client is None:
        _client = genai.Client(api_key=GOOGLE_API_KEY)
    return _client


def llm_call(prompt: str, max_retries: int = 6) -> str:
    import signal

    def _timeout_handler(signum, frame):
        raise TimeoutError("LLM call timed out after 120s")

    client = get_client()
    for attempt in range(max_retries):
        try:
            signal.signal(signal.SIGALRM, _timeout_handler)
            signal.alarm(120)
            resp = client.models.generate_content(
                model=MODEL_NAME,
                contents=prompt,
                config={"temperature": 0.0, "max_output_tokens": 4096},
            )
            signal.alarm(0)
            raw = resp.text or ""
            if raw.startswith("```"):
                lines = raw.split("\n")
                lines = [l for l in lines if not l.strip().startswith("```")]
                raw = "\n".join(lines).strip()
            return raw
        except TimeoutError:
            signal.alarm(0)
            log.warning("Timeout (attempt %d), retrying...", attempt + 1)
            time.sleep(5)
        except Exception as e:
            signal.alarm(0)
            if "429" in str(e) or "quota" in str(e).lower() or "resource" in str(e).lower():
                wait = min(20 * (attempt + 1), 120)
                log.warning("Rate limited (attempt %d), wait %ds", attempt + 1, wait)
                time.sleep(wait)
            elif attempt == max_retries - 1:
                log.error("LLM failed: %s", e)
                return ""
            else:
                time.sleep(5 * (attempt + 1))
    return ""


def embed_text(text: str) -> List[float]:
    import signal
    client = get_client()
    for attempt in range(5):
        try:
            signal.signal(signal.SIGALRM, lambda s, f: (_ for _ in ()).throw(TimeoutError()))
            signal.alarm(60)
            result = client.models.embed_content(model=EMBEDDING_MODEL, contents=text)
            signal.alarm(0)
            return list(result.embeddings[0].values)
        except TimeoutError:
            signal.alarm(0)
            log.warning("Embed timeout (attempt %d)", attempt + 1)
            time.sleep(5)
        except Exception as e:
            signal.alarm(0)
            if "429" in str(e):
                time.sleep(15 * (attempt + 1))
            elif attempt == 4:
                return []
            else:
                time.sleep(5)
    return []


def cosine_sim(a: List[float], b: List[float]) -> float:
    a_arr, b_arr = np.array(a), np.array(b)
    dot = np.dot(a_arr, b_arr)
    norm = np.linalg.norm(a_arr) * np.linalg.norm(b_arr)
    return float(dot / norm) if norm > 0 else 0.0


# ─── Metric 1: Answer Correctness (ACC) ─────────────────────────────

STMT_PROMPT = """Extract independent factual statements from this text. Return ONLY a JSON array of strings.

Text: {text}

Statements:"""

CLASSIFY_PROMPT = """Classify each answer statement against ground truth.
- TP: statement supported by ground truth
- FP: statement NOT supported by ground truth
- FN: ground truth facts missing from answer

Answer statements: {answer_stmts}
Ground truth statements: {gt_stmts}

Respond in JSON: {{"TP": [...], "FP": [...], "FN": [...]}}"""


def compute_answer_correctness(gen_answer: str, gold_answer: str) -> Dict:
    if not gen_answer.strip() or not gold_answer.strip():
        return {"acc": 0.0, "factuality_f1": 0.0, "semantic_sim": 0.0}

    # Extract statements
    ans_stmts_raw = llm_call(STMT_PROMPT.format(text=gen_answer))
    time.sleep(1)
    gt_stmts_raw = llm_call(STMT_PROMPT.format(text=gold_answer))
    time.sleep(1)

    try:
        ans_stmts = json.loads(ans_stmts_raw)
    except:
        ans_stmts = [s.strip() for s in gen_answer.split(". ") if s.strip()]
    try:
        gt_stmts = json.loads(gt_stmts_raw)
    except:
        gt_stmts = [s.strip() for s in gold_answer.split(". ") if s.strip()]

    # Classify
    classify_resp = llm_call(CLASSIFY_PROMPT.format(
        answer_stmts=json.dumps(ans_stmts), gt_stmts=json.dumps(gt_stmts)
    ))
    time.sleep(1)

    try:
        cls = json.loads(classify_resp)
        tp = len(cls.get("TP", []))
        fp = len(cls.get("FP", []))
        fn = len(cls.get("FN", []))
    except:
        tp, fp, fn = 0, len(ans_stmts), len(gt_stmts)

    precision = tp / (tp + fp + 1e-10)
    recall = tp / (tp + fn + 1e-10)
    f1 = 2 * precision * recall / (precision + recall + 1e-10)

    # Semantic similarity
    gen_emb = embed_text(gen_answer[:500])
    gold_emb = embed_text(gold_answer[:500])
    sim = cosine_sim(gen_emb, gold_emb) if gen_emb and gold_emb else 0.0

    acc = 0.75 * f1 + 0.25 * max(0, sim)
    return {"acc": acc, "factuality_f1": f1, "semantic_sim": sim}


# ─── Metric 2: Faithfulness ──────────────────────────────────────────

FAITH_PROMPT = """Given the context and an answer, determine what fraction of claims in the answer are supported by the context.

Context: {context}

Answer: {answer}

For each claim in the answer, determine if it is supported by the context.
Respond in JSON: {{"supported_claims": <int>, "total_claims": <int>, "score": <0.0-1.0>}}"""


def compute_faithfulness(answer: str, context: str) -> float:
    if not answer.strip() or not context.strip():
        return 0.0
    resp = llm_call(FAITH_PROMPT.format(context=context[:3000], answer=answer))
    try:
        data = json.loads(resp)
        return float(data.get("score", 0.0))
    except:
        if "1.0" in resp or "fully supported" in resp.lower():
            return 1.0
        return 0.5


# ─── Metric 3: Context Relevance ─────────────────────────────────────

CTX_REL_PROMPT = """Rate how relevant the retrieved context is to answering the question.

Question: {question}

Context: {context}

Score from 0.0 (completely irrelevant) to 1.0 (perfectly relevant).
Consider: Does the context contain information needed to answer the question?

Respond in JSON: {{"score": <0.0-1.0>, "reasoning": "<brief>"}}"""


def compute_context_relevance(question: str, context: str) -> float:
    if not context.strip():
        return 0.0
    resp = llm_call(CTX_REL_PROMPT.format(question=question, context=context[:3000]))
    try:
        data = json.loads(resp)
        return float(data.get("score", 0.0))
    except:
        try:
            for part in resp.split():
                val = float(part)
                if 0 <= val <= 1:
                    return val
        except:
            pass
        return 0.5


# ─── Metric 4: Context Recall ────────────────────────────────────────

CTX_RECALL_PROMPT = """Determine what fraction of the gold answer's facts can be found in or attributed to the context.

Gold Answer: {gold_answer}

Context: {context}

For each fact in the gold answer, check if the context contains supporting information.
Respond in JSON: {{"attributable_facts": <int>, "total_facts": <int>, "score": <0.0-1.0>}}"""


def compute_context_recall(gold_answer: str, context: str) -> float:
    if not context.strip() or not gold_answer.strip():
        return 0.0
    resp = llm_call(CTX_RECALL_PROMPT.format(gold_answer=gold_answer, context=context[:3000]))
    try:
        data = json.loads(resp)
        return float(data.get("score", 0.0))
    except:
        return 0.5


# ─── Metric 5: Answer Relevance ──────────────────────────────────────

ANS_REL_PROMPT = """Rate how relevant and on-topic the answer is to the question asked.

Question: {question}

Answer: {answer}

Score from 0.0 (completely off-topic) to 1.0 (directly and fully addresses the question).
Respond in JSON: {{"score": <0.0-1.0>}}"""


def compute_answer_relevance(question: str, answer: str) -> float:
    if not answer.strip():
        return 0.0
    resp = llm_call(ANS_REL_PROMPT.format(question=question, answer=answer))
    try:
        data = json.loads(resp)
        return float(data.get("score", 0.0))
    except:
        return 0.5


# ─── Metric 6: ROUGE-L ───────────────────────────────────────────────

def _lcs_length(x: List[str], y: List[str]) -> int:
    m, n = len(x), len(y)
    dp = [[0] * (n + 1) for _ in range(m + 1)]
    for i in range(1, m + 1):
        for j in range(1, n + 1):
            if x[i-1] == y[j-1]:
                dp[i][j] = dp[i-1][j-1] + 1
            else:
                dp[i][j] = max(dp[i-1][j], dp[i][j-1])
    return dp[m][n]


def compute_rouge_l(generated: str, reference: str) -> float:
    if not generated.strip() or not reference.strip():
        return 0.0
    gen_tokens = generated.lower().split()
    ref_tokens = reference.lower().split()
    if not gen_tokens or not ref_tokens:
        return 0.0
    lcs = _lcs_length(gen_tokens, ref_tokens)
    precision = lcs / len(gen_tokens)
    recall = lcs / len(ref_tokens)
    if precision + recall == 0:
        return 0.0
    f1 = 2 * precision * recall / (precision + recall)
    return f1


# ─── Main evaluation loop ────────────────────────────────────────────

def score_file(predictions_path: Path, checkpoint_path: Path) -> List[Dict]:
    with open(predictions_path) as f:
        predictions = json.load(f)

    # Load checkpoint
    scored = []
    done_ids = set()
    if checkpoint_path.exists():
        with open(checkpoint_path) as f:
            scored = json.load(f)
        done_ids = {s["id"] for s in scored}
        log.info("Checkpoint: %d already scored", len(done_ids))

    remaining = [p for p in predictions if p["id"] not in done_ids]
    total = len(predictions)
    done_count = len(done_ids)

    log.info("Scoring %s: %d total, %d remaining", predictions_path.name, total, len(remaining))
    start_time = time.time()

    for p in remaining:
        t0 = time.time()

        # Metric 1: Answer Correctness
        acc_result = compute_answer_correctness(p["generated_answer"], p["gold_answer"])
        time.sleep(1)

        # Metric 2: Faithfulness
        faithfulness = compute_faithfulness(p["generated_answer"], p.get("context", ""))
        time.sleep(1)

        # Metric 3: Context Relevance
        ctx_relevance = compute_context_relevance(p["question"], p.get("context", ""))
        time.sleep(1)

        # Metric 4: Context Recall
        ctx_recall = compute_context_recall(p["gold_answer"], p.get("context", ""))
        time.sleep(1)

        # Metric 5: Answer Relevance
        ans_relevance = compute_answer_relevance(p["question"], p["generated_answer"])
        time.sleep(1)

        # Metric 6: ROUGE-L (no LLM needed)
        rouge_l = compute_rouge_l(p["generated_answer"], p["gold_answer"])

        elapsed = time.time() - t0
        score_entry = {
            "id": p["id"],
            "question_type": p["question_type"],
            "answer_correctness": acc_result["acc"],
            "factuality_f1": acc_result["factuality_f1"],
            "semantic_similarity": acc_result["semantic_sim"],
            "faithfulness": faithfulness,
            "context_relevance": ctx_relevance,
            "context_recall": ctx_recall,
            "answer_relevance": ans_relevance,
            "rouge_l": rouge_l,
        }
        scored.append(score_entry)
        done_count += 1

        # Checkpoint every 5
        if done_count % 5 == 0:
            with open(checkpoint_path, "w") as f:
                json.dump(scored, f, ensure_ascii=False)

        if done_count % 10 == 0 or done_count == total:
            wall = time.time() - start_time
            rate = (done_count - len(done_ids)) / max(wall, 1)
            eta = (total - done_count) / max(rate, 0.001)
            log.info(
                "[%d/%d] %.0fs/q | ETA %.0fmin | ACC=%.2f Faith=%.2f CtxRel=%.2f | %s...",
                done_count, total, elapsed, eta / 60,
                acc_result["acc"], faithfulness, ctx_relevance,
                p["question"][:35]
            )

    # Final save
    with open(checkpoint_path, "w") as f:
        json.dump(scored, f, indent=2, ensure_ascii=False)

    return scored


def aggregate_scores(scored: List[Dict], mode: str) -> Dict:
    """Aggregate scores by question type."""
    type_map = {
        "Fact Retrieval": "fact_retrieval",
        "Complex Reasoning": "complex_reasoning",
        "Contextual Summarize": "contextual_summarize",
        "Creative Generation": "creative_generation",
    }
    metrics = ["answer_correctness", "faithfulness", "context_relevance",
               "context_recall", "answer_relevance", "rouge_l"]

    by_type = {}
    for s in scored:
        key = type_map.get(s["question_type"], "other")
        by_type.setdefault(key, []).append(s)

    summary = {"mode": mode}
    for type_key, items in by_type.items():
        summary[type_key] = {}
        for m in metrics:
            vals = [i[m] for i in items if i[m] is not None]
            summary[type_key][m] = float(np.mean(vals)) if vals else 0.0
        summary[type_key]["n"] = len(items)

    # Overall
    summary["overall"] = {}
    for m in metrics:
        vals = [s[m] for s in scored if s[m] is not None]
        summary["overall"][m] = float(np.mean(vals)) if vals else 0.0
    summary["overall"]["n"] = len(scored)

    return summary


def print_report(trad_summary: Dict, graph_summary: Dict):
    """Print comparison report."""
    metrics = ["answer_correctness", "faithfulness", "context_relevance",
               "context_recall", "answer_relevance", "rouge_l"]
    metric_labels = {
        "answer_correctness": "Answer Correctness",
        "faithfulness": "Faithfulness",
        "context_relevance": "Context Relevance",
        "context_recall": "Context Recall",
        "answer_relevance": "Answer Relevance",
        "rouge_l": "ROUGE-L",
    }
    types = ["fact_retrieval", "complex_reasoning", "contextual_summarize", "creative_generation", "overall"]
    type_labels = {
        "fact_retrieval": "Fact Retrieval",
        "complex_reasoning": "Complex Reasoning",
        "contextual_summarize": "Ctx Summarize",
        "creative_generation": "Creative Gen",
        "overall": "OVERALL",
    }

    print("\n" + "=" * 90)
    print("  EVALUATION REPORT: Traditional RAG vs Graph RAG (Agentic)")
    print("=" * 90)

    for m in metrics:
        label = metric_labels[m]
        print(f"\n{'─' * 90}")
        print(f"  {label}")
        print(f"{'─' * 90}")
        print(f"  {'Type':<20} {'Traditional':>12} {'Graph RAG':>12} {'Delta':>10}")
        print(f"  {'-'*60}")
        for t in types:
            t_val = trad_summary.get(t, {}).get(m, 0) * 100
            g_val = graph_summary.get(t, {}).get(m, 0) * 100
            delta = g_val - t_val
            sign = "+" if delta >= 0 else ""
            marker = " *" if abs(delta) > 3 else ""
            print(f"  {type_labels[t]:<20} {t_val:>11.1f}% {g_val:>11.1f}% {sign}{delta:>8.1f}%{marker}")

    print("\n" + "=" * 90)
    print("  SUMMARY (Overall Averages)")
    print("=" * 90)
    print(f"  {'Metric':<22} {'Traditional':>12} {'Graph RAG':>12} {'Delta':>10} {'Winner':>8}")
    print(f"  {'-'*70}")
    for m in metrics:
        t_val = trad_summary.get("overall", {}).get(m, 0) * 100
        g_val = graph_summary.get("overall", {}).get(m, 0) * 100
        delta = g_val - t_val
        sign = "+" if delta >= 0 else ""
        winner = "GRAPH" if delta > 1 else ("TRAD" if delta < -1 else "TIE")
        print(f"  {metric_labels[m]:<22} {t_val:>11.1f}% {g_val:>11.1f}% {sign}{delta:>8.1f}%  {winner:>6}")
    print("=" * 90)


def main():
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    trad_path = RESULTS_DIR / "predictions_200_traditional.json"
    graph_path = RESULTS_DIR / "predictions_200_graph.json"

    if not trad_path.exists() or not graph_path.exists():
        log.error("Prediction files not found! Run batch_200.py first.")
        sys.exit(1)

    # Score Traditional RAG
    log.info("=" * 60)
    log.info("SCORING: Traditional RAG (200 questions, 6 metrics)")
    log.info("=" * 60)
    trad_scored = score_file(trad_path, RESULTS_DIR / "scores_traditional_checkpoint.json")
    trad_summary = aggregate_scores(trad_scored, "traditional")
    with open(RESULTS_DIR / "scores_traditional_summary.json", "w") as f:
        json.dump(trad_summary, f, indent=2)
    log.info("Traditional scoring complete: %d items", len(trad_scored))

    # Score Graph RAG
    log.info("=" * 60)
    log.info("SCORING: Graph RAG (200 questions, 6 metrics)")
    log.info("=" * 60)
    graph_scored = score_file(graph_path, RESULTS_DIR / "scores_graph_checkpoint.json")
    graph_summary = aggregate_scores(graph_scored, "graph")
    with open(RESULTS_DIR / "scores_graph_summary.json", "w") as f:
        json.dump(graph_summary, f, indent=2)
    log.info("Graph scoring complete: %d items", len(graph_scored))

    # Print comparison
    print_report(trad_summary, graph_summary)

    # Save report to file
    import io
    from contextlib import redirect_stdout
    buf = io.StringIO()
    with redirect_stdout(buf):
        print_report(trad_summary, graph_summary)
    report_text = buf.getvalue()
    with open(RESULTS_DIR / "evaluation_report.txt", "w") as f:
        f.write(report_text)
    log.info("Report saved to results/evaluation_report.txt")


if __name__ == "__main__":
    main()
