"""
HotpotQA 400-question evaluation (questions 101-500): Graph RAG vs Traditional RAG

Extends the initial 100-question eval with 400 more bridge questions.
Builds its own corpus from these 400 questions' contexts.
Checkpoints every 5 questions.

Usage:
    python -m scripts.hotpotqa_eval_400
"""

import json
import sys
import time
import logging
import signal
import numpy as np
from pathlib import Path
from typing import List, Dict
from dataclasses import dataclass

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import GOOGLE_API_KEY, MODEL_NAME, EMBEDDING_MODEL

logging.basicConfig(
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    level=logging.INFO,
    datefmt="%H:%M:%S",
)
log = logging.getLogger("hotpot400")

DATA_DIR = Path(__file__).resolve().parent.parent / "data" / "hotpotqa"
RESULTS_DIR = Path(__file__).resolve().parent.parent / "results" / "hotpotqa"

from google import genai

_client = None


def get_client():
    global _client
    if _client is None:
        _client = genai.Client(api_key=GOOGLE_API_KEY)
    return _client


def llm_call(prompt: str, max_retries: int = 5) -> str:
    def _timeout(signum, frame):
        raise TimeoutError()

    client = get_client()
    for attempt in range(max_retries):
        try:
            signal.signal(signal.SIGALRM, _timeout)
            signal.alarm(90)
            resp = client.models.generate_content(
                model=MODEL_NAME,
                contents=prompt,
                config={"temperature": 0.0, "max_output_tokens": 2048},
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
            log.warning("Timeout attempt %d", attempt + 1)
            time.sleep(5)
        except Exception as e:
            signal.alarm(0)
            if "429" in str(e) or "quota" in str(e).lower():
                time.sleep(15 * (attempt + 1))
            else:
                time.sleep(5 * (attempt + 1))
    return ""


def embed_texts(texts: List[str], batch_size: int = 50) -> List[List[float]]:
    client = get_client()
    all_emb = []
    for i in range(0, len(texts), batch_size):
        batch = texts[i:i+batch_size]
        for attempt in range(5):
            try:
                result = client.models.embed_content(model=EMBEDDING_MODEL, contents=batch)
                all_emb.extend([list(e.values) for e in result.embeddings])
                break
            except Exception as e:
                if "429" in str(e):
                    time.sleep(15 * (attempt + 1))
                else:
                    time.sleep(5)
                    if attempt == 4:
                        all_emb.extend([[0.0]*768 for _ in batch])
        time.sleep(0.3)
    return all_emb


def cosine_sim(a, b):
    a, b = np.array(a), np.array(b)
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-10))


class GeminiLLM:
    def generate(self, prompt: str) -> str:
        result = llm_call(prompt)
        time.sleep(1)
        if result.startswith("```"):
            lines = result.split("\n")
            lines = [l for l in lines if not l.strip().startswith("```")]
            result = "\n".join(lines).strip()
        return result


class GeminiEmbedding:
    def embed_text(self, text: str) -> List[float]:
        return embed_texts([text])[0]

    def embed_batch(self, texts: List[str]) -> List[List[float]]:
        return embed_texts(texts)


# ─── Data ────────────────────────────────────────────────────────────

def load_hotpotqa():
    cache_path = DATA_DIR / "hotpot_dev_distractor.json"
    with open(cache_path) as f:
        return json.load(f)


def get_batch_questions(data: List[Dict], batch_start: int, batch_size: int) -> List[Dict]:
    """Get a batch of bridge questions starting from offset."""
    bridge = [q for q in data if q.get("type") == "bridge"]
    selected = bridge[batch_start:batch_start + batch_size]
    log.info("Selected questions %d-%d (%d total bridge questions)",
             batch_start + 1, batch_start + len(selected), len(selected))
    return selected


def build_corpus(questions: List[Dict]) -> List[Dict]:
    """Build corpus from questions' contexts."""
    corpus = []
    seen_titles = set()
    for q in questions:
        for title, sentences in q["context"]:
            if title not in seen_titles:
                seen_titles.add(title)
                text = " ".join(sentences)
                corpus.append({"doc_id": title, "text": text, "title": title})
    log.info("Corpus: %d unique documents from %d questions", len(corpus), len(questions))
    return corpus


# ─── Vector Store ────────────────────────────────────────────────────

@dataclass
class VectorStore:
    chunks: List[str]
    embeddings: np.ndarray
    metadata: List[Dict]

    def search(self, query_embedding: List[float], top_k: int = 5) -> List[Dict]:
        q = np.array(query_embedding)
        sims = np.dot(self.embeddings, q) / (
            np.linalg.norm(self.embeddings, axis=1) * np.linalg.norm(q) + 1e-10
        )
        top_idx = np.argsort(sims)[::-1][:top_k]
        return [
            {"text": self.chunks[i], "score": float(sims[i]), **self.metadata[i]}
            for i in top_idx
        ]


def build_vector_store(corpus: List[Dict], cache_name: str) -> VectorStore:
    store_path = DATA_DIR / f"{cache_name}_vector_store.json"

    if store_path.exists():
        log.info("Loading vector store from cache...")
        with open(store_path) as f:
            data = json.load(f)
        return VectorStore(
            chunks=data["chunks"],
            embeddings=np.array(data["embeddings"]),
            metadata=data["metadata"],
        )

    log.info("Building vector store (%d documents)...", len(corpus))
    chunks = []
    metadata = []
    for doc in corpus:
        text = doc["text"]
        chunk_size = 300
        overlap = 50
        if len(text) <= chunk_size:
            chunks.append(text)
            metadata.append({"doc_id": doc["doc_id"], "title": doc["title"]})
        else:
            for start in range(0, len(text), chunk_size - overlap):
                chunk = text[start:start + chunk_size]
                if len(chunk) > 50:
                    chunks.append(chunk)
                    metadata.append({"doc_id": doc["doc_id"], "title": doc["title"]})

    log.info("Embedding %d chunks...", len(chunks))
    embeddings = embed_texts(chunks)

    store = VectorStore(chunks=chunks, embeddings=np.array(embeddings), metadata=metadata)
    with open(store_path, "w") as f:
        json.dump({
            "chunks": chunks,
            "embeddings": [e if isinstance(e, list) else e.tolist() for e in embeddings],
            "metadata": metadata,
        }, f)
    log.info("Vector store saved (%d chunks)", len(chunks))
    return store


# ─── Graph Building ──────────────────────────────────────────────────

def build_graph(corpus: List[Dict], cache_name: str):
    graph_path = DATA_DIR / f"{cache_name}_graph.json"

    if graph_path.exists():
        log.info("Loading graph from cache...")
        from atomicrag.models.graph import KnowledgeGraph
        graph = KnowledgeGraph.from_json(graph_path)
        log.info("Graph: %s", graph.stats())
        return graph

    log.info("Building AtomicRAG graph (%d documents)...", len(corpus))
    from atomicrag import IndexPipeline, AtomicRAGConfig

    config = AtomicRAGConfig(
        chunk_size=500,
        chunk_overlap=100,
        ku_extraction_method="sentence",
        embedding_batch_size=50,
        verbose=True,
    )

    pipeline = IndexPipeline(
        llm=GeminiLLM(),
        embedding=GeminiEmbedding(),
        config=config,
    )

    documents = [{"text": d["text"], "doc_id": d["doc_id"]} for d in corpus]
    graph = pipeline.run(documents)

    graph.to_json(graph_path)
    log.info("Graph built: %s", graph.stats())
    return graph


# ─── Retrieval & Generation ──────────────────────────────────────────

def retrieve_traditional(question: str, store: VectorStore, top_k: int = 5) -> str:
    q_emb = embed_texts([question])[0]
    results = store.search(q_emb, top_k=top_k)
    return "\n\n".join([r["text"] for r in results])


_retrieve_pipeline = None


def retrieve_graph(question: str, graph) -> str:
    global _retrieve_pipeline
    from atomicrag import RetrievePipeline, AtomicRAGConfig

    if _retrieve_pipeline is None:
        config = AtomicRAGConfig(
            traversal_depth=2,
            beam_size=10,
            anchor_top_k=5,
            query_update_weight=1.0,
            result_top_n=10,
            verbose=False,
        )
        _retrieve_pipeline = RetrievePipeline(
            graph=graph,
            llm=GeminiLLM(),
            embedding=GeminiEmbedding(),
            config=config,
        )

    result = _retrieve_pipeline.search(question)
    return "\n\n".join([item.content for item in result.items if item.content])


ANSWER_PROMPT = """Based on the following context, answer the question concisely.
If the context doesn't contain enough information, say "I cannot determine this from the given context."

Context:
{context}

Question: {question}

Answer (1-3 sentences):"""

SCORE_PROMPT = """Rate the generated answer's correctness against the gold answer.

Question: {question}
Generated: {generated}
Gold: {gold}

Score 0.0-1.0:
- 1.0: Fully correct
- 0.7-0.9: Mostly correct, key facts match
- 0.4-0.6: Partially correct
- 0.1-0.3: Mostly wrong
- 0.0: Completely wrong

Respond ONLY with JSON: {{"score": <float>, "reason": "<brief>"}}"""


def generate_answer(question: str, context: str) -> str:
    return llm_call(ANSWER_PROMPT.format(context=context, question=question))


def score_answer(question: str, generated: str, gold: str) -> float:
    resp = llm_call(SCORE_PROMPT.format(question=question, generated=generated, gold=gold))
    try:
        data = json.loads(resp.strip())
        llm_score = float(data.get("score", 0.0))
    except:
        llm_score = 0.5

    gen_emb = embed_texts([generated[:300]])[0]
    gold_emb = embed_texts([gold[:300]])[0]
    sem_sim = cosine_sim(gen_emb, gold_emb)

    return 0.75 * llm_score + 0.25 * max(0, sem_sim)


# ─── Main ────────────────────────────────────────────────────────────

# Process in batches of 100 to keep graph size manageable
BATCH_SIZE = 100
TOTAL_QUESTIONS = 400
START_OFFSET = 100  # Skip first 100 (already evaluated)


def main():
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    checkpoint_path = RESULTS_DIR / "hotpotqa_400_checkpoint.json"

    all_data = load_hotpotqa()
    bridge = [q for q in all_data if q.get("type") == "bridge"]
    log.info("Total bridge questions available: %d", len(bridge))

    # Load checkpoint
    all_results = []
    done_ids = set()
    if checkpoint_path.exists():
        with open(checkpoint_path) as f:
            all_results = json.load(f)
        done_ids = {r["id"] for r in all_results}
        log.info("Checkpoint: %d already done", len(done_ids))

    start_time = time.time()

    # Process in batches of 100
    for batch_idx in range(TOTAL_QUESTIONS // BATCH_SIZE):
        batch_start = START_OFFSET + batch_idx * BATCH_SIZE
        batch_end = batch_start + BATCH_SIZE
        batch_name = f"batch_{batch_start}_{batch_end}"

        # Check if entire batch is done
        batch_ids = {f"q{i+1}" for i in range(batch_start, batch_end)}
        if batch_ids.issubset(done_ids):
            log.info("Batch %d-%d already complete, skipping", batch_start+1, batch_end)
            continue

        log.info("=" * 60)
        log.info("BATCH %d-%d", batch_start + 1, batch_end)
        log.info("=" * 60)

        # Get questions for this batch
        questions = bridge[batch_start:batch_end]
        if not questions:
            log.warning("No more questions available at offset %d", batch_start)
            break

        # Build corpus and RAG systems for this batch
        corpus = build_corpus(questions)
        store = build_vector_store(corpus, batch_name)
        graph = build_graph(corpus, batch_name)

        # Reset retrieval pipeline for new graph
        global _retrieve_pipeline
        _retrieve_pipeline = None

        # Evaluate each question
        for i, q in enumerate(questions):
            global_idx = batch_start + i
            qid = f"q{global_idx + 1}"
            if qid in done_ids:
                continue

            question = q["question"]
            gold = q["answer"]

            t0 = time.time()

            # Traditional RAG
            trad_ctx = retrieve_traditional(question, store)
            trad_answer = generate_answer(question, trad_ctx)
            time.sleep(1)

            # Graph RAG
            graph_ctx = retrieve_graph(question, graph)
            graph_answer = generate_answer(question, graph_ctx)
            time.sleep(1)

            # Score
            trad_score = score_answer(question, trad_answer, gold)
            time.sleep(1)
            graph_score = score_answer(question, graph_answer, gold)
            time.sleep(1)

            elapsed = time.time() - t0

            result = {
                "id": qid,
                "question": question,
                "gold_answer": gold,
                "type": q["type"],
                "level": q["level"],
                "trad_answer": trad_answer,
                "graph_answer": graph_answer,
                "trad_score": trad_score,
                "graph_score": graph_score,
                "batch": batch_name,
            }
            all_results.append(result)
            done_ids.add(qid)

            # Checkpoint every 5
            if len(all_results) % 5 == 0:
                with open(checkpoint_path, "w") as f:
                    json.dump(all_results, f, ensure_ascii=False)

            total_done = len(all_results)
            if total_done % 10 == 0 or total_done == TOTAL_QUESTIONS:
                wall = time.time() - start_time
                trad_avg = np.mean([r["trad_score"] for r in all_results]) * 100
                graph_avg = np.mean([r["graph_score"] for r in all_results]) * 100
                eta_min = (TOTAL_QUESTIONS - total_done) * (wall / max(total_done, 1)) / 60
                log.info(
                    "[%d/%d] %.0fs/q | T:%.1f%% G:%.1f%% (Δ%+.1f%%) | ETA:%.0fmin | %s",
                    total_done, TOTAL_QUESTIONS, elapsed, trad_avg, graph_avg,
                    graph_avg - trad_avg, eta_min, question[:35]
                )

    # Final save
    with open(checkpoint_path, "w") as f:
        json.dump(all_results, f, indent=2, ensure_ascii=False)

    # Print summary
    trad_scores = [r["trad_score"] for r in all_results]
    graph_scores = [r["graph_score"] for r in all_results]
    wins_g = sum(1 for r in all_results if r["graph_score"] > r["trad_score"] + 0.02)
    wins_t = sum(1 for r in all_results if r["trad_score"] > r["graph_score"] + 0.02)

    print("\n" + "=" * 70)
    print(f"  HotpotQA {len(all_results)}-Question Evaluation: Traditional RAG vs Graph RAG")
    print("=" * 70)
    print(f"\n  Traditional RAG ACC: {np.mean(trad_scores)*100:.1f}%")
    print(f"  Graph RAG ACC:       {np.mean(graph_scores)*100:.1f}%")
    print(f"  Delta:               {(np.mean(graph_scores)-np.mean(trad_scores))*100:+.1f}%")
    print(f"\n  Graph wins: {wins_g}/{len(all_results)}  |  Trad wins: {wins_t}/{len(all_results)}  |  Ties: {len(all_results)-wins_g-wins_t}/{len(all_results)}")

    # Per-batch breakdown
    print(f"\n  {'Batch':<15} {'Trad':>8} {'Graph':>8} {'Delta':>8}")
    print(f"  {'-'*45}")
    for batch_idx in range(TOTAL_QUESTIONS // BATCH_SIZE):
        batch_start = START_OFFSET + batch_idx * BATCH_SIZE
        batch_end = batch_start + BATCH_SIZE
        batch_name = f"batch_{batch_start}_{batch_end}"
        batch_results = [r for r in all_results if r.get("batch") == batch_name]
        if batch_results:
            t = np.mean([r["trad_score"] for r in batch_results]) * 100
            g = np.mean([r["graph_score"] for r in batch_results]) * 100
            print(f"  Q{batch_start+1}-{batch_end:<8} {t:>7.1f}% {g:>7.1f}% {g-t:>+7.1f}%")

    print("=" * 70)

    # Save summary
    summary = {
        "n_questions": len(all_results),
        "traditional_avg": float(np.mean(trad_scores) * 100),
        "graph_avg": float(np.mean(graph_scores) * 100),
        "delta": float((np.mean(graph_scores) - np.mean(trad_scores)) * 100),
        "graph_wins": wins_g,
        "trad_wins": wins_t,
        "ties": len(all_results) - wins_g - wins_t,
    }
    with open(RESULTS_DIR / "hotpotqa_400_summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    log.info("Done! Results saved to results/hotpotqa/")


if __name__ == "__main__":
    main()
