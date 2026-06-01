"""
HotpotQA Multi-Hop Demo: Graph RAG vs Traditional RAG

This script:
1. Downloads HotpotQA (distractor dev set)
2. Builds AtomicRAG knowledge graph on a subset of paragraphs
3. Builds a traditional vector store on the same corpus
4. Runs 10 multi-hop questions through both systems
5. Scores with Answer Correctness (ACC)

Multi-hop questions are where Graph RAG shines because they require
connecting facts across multiple documents/entities.

Usage:
    python -m scripts.hotpotqa_demo
"""

import json
import sys
import time
import logging
import numpy as np
from pathlib import Path
from typing import List, Dict, Optional
from dataclasses import dataclass

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import GOOGLE_API_KEY, MODEL_NAME, EMBEDDING_MODEL

logging.basicConfig(
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    level=logging.INFO,
    datefmt="%H:%M:%S",
)
log = logging.getLogger("hotpotqa_demo")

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
    client = get_client()
    for attempt in range(max_retries):
        try:
            resp = client.models.generate_content(
                model=MODEL_NAME,
                contents=prompt,
                config={"temperature": 0.0, "max_output_tokens": 2048},
            )
            return resp.text or ""
        except Exception as e:
            if "429" in str(e) or "quota" in str(e).lower():
                wait = 15 * (attempt + 1)
                log.warning("Rate limited, wait %ds", wait)
                time.sleep(wait)
            else:
                time.sleep(5 * (attempt + 1))
    return ""


def embed_texts(texts: List[str], batch_size: int = 50) -> List[List[float]]:
    client = get_client()
    all_embeddings = []
    for i in range(0, len(texts), batch_size):
        batch = texts[i:i+batch_size]
        for attempt in range(5):
            try:
                result = client.models.embed_content(
                    model=EMBEDDING_MODEL, contents=batch
                )
                all_embeddings.extend([list(e.values) for e in result.embeddings])
                break
            except Exception as e:
                if "429" in str(e):
                    time.sleep(15 * (attempt + 1))
                else:
                    time.sleep(5)
                    if attempt == 4:
                        all_embeddings.extend([[0.0]*768 for _ in batch])
        time.sleep(0.5)
    return all_embeddings


def cosine_sim(a, b):
    a, b = np.array(a), np.array(b)
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-10))


# ─── Step 1: Download & Prepare HotpotQA ─────────────────────────────

def download_hotpotqa():
    """Download HotpotQA distractor dev set via HuggingFace."""
    cache_path = DATA_DIR / "hotpot_dev_distractor.json"
    if cache_path.exists():
        log.info("HotpotQA already downloaded (%s)", cache_path)
        with open(cache_path) as f:
            return json.load(f)

    log.info("Downloading HotpotQA dev set via HuggingFace datasets...")
    from datasets import load_dataset
    ds = load_dataset("hotpotqa/hotpot_qa", "distractor", split="validation")

    data = []
    for item in ds:
        data.append({
            "question": item["question"],
            "answer": item["answer"],
            "type": item["type"],
            "level": item["level"],
            "context": list(zip(item["context"]["title"], item["context"]["sentences"])),
            "supporting_facts": list(zip(
                item["supporting_facts"]["title"],
                item["supporting_facts"]["sent_id"],
            )),
        })

    with open(cache_path, "w") as f:
        json.dump(data, f)
    log.info("Downloaded %d questions to %s", len(data), cache_path)
    return data


def select_questions(data: List[Dict], n: int = 10) -> List[Dict]:
    """Select n hard multi-hop questions (bridge type preferred)."""
    bridge_qs = [q for q in data if q.get("type") == "bridge" and q.get("level") == "hard"]
    if len(bridge_qs) < n:
        bridge_qs = [q for q in data if q.get("type") == "bridge"]

    # Pick diverse questions
    selected = bridge_qs[:n]
    log.info("Selected %d multi-hop bridge questions", len(selected))
    return selected


def build_corpus_for_questions(questions: List[Dict]) -> List[Dict]:
    """Extract all paragraphs (supporting + distractors) for selected questions."""
    corpus_docs = []
    seen_titles = set()

    for q in questions:
        for title, sentences in q["context"]:
            if title not in seen_titles:
                seen_titles.add(title)
                text = " ".join(sentences)
                corpus_docs.append({"doc_id": title, "text": text, "title": title})

    log.info("Corpus: %d unique documents from %d questions", len(corpus_docs), len(questions))
    return corpus_docs


# ─── Step 2: Build AtomicRAG Graph ───────────────────────────────────

class GeminiLLM:
    """AtomicRAG-compatible LLM wrapper that strips markdown code fences."""
    def generate(self, prompt: str) -> str:
        result = llm_call(prompt)
        time.sleep(1)
        # Strip markdown code fences that Gemini adds around JSON
        if result.startswith("```"):
            lines = result.split("\n")
            # Remove first line (```json) and last line (```)
            lines = [l for l in lines if not l.strip().startswith("```")]
            result = "\n".join(lines).strip()
        return result


class GeminiEmbedding:
    """AtomicRAG-compatible embedding wrapper."""
    def embed_text(self, text: str) -> List[float]:
        results = embed_texts([text])
        return results[0] if results else [0.0] * 768

    def embed_batch(self, texts: List[str]) -> List[List[float]]:
        return embed_texts(texts)


def build_graph_rag(corpus_docs: List[Dict]):
    """Build AtomicRAG knowledge graph from corpus using sentence-based KU + manual entity extraction."""
    graph_path = DATA_DIR / "hotpotqa_graph.json"

    if graph_path.exists():
        log.info("Loading existing AtomicRAG graph from %s", graph_path)
        from atomicrag.models.graph import KnowledgeGraph
        graph = KnowledgeGraph.from_json(graph_path)
        log.info("Graph loaded: %s", graph.stats())
        return graph

    log.info("Building AtomicRAG knowledge graph (%d documents)...", len(corpus_docs))
    from atomicrag import IndexPipeline, AtomicRAGConfig

    # Use sentence method - pure NLP, no LLM calls for KU extraction
    # Then we'll extract entities ourselves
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

    documents = [{"text": d["text"], "doc_id": d["doc_id"]} for d in corpus_docs]
    graph = pipeline.run(documents)

    # If no entities were extracted, do it manually
    if not graph.entities:
        log.info("Extracting entities manually from %d KUs...", len(graph.knowledge_units))
        graph = _add_entities_to_graph(graph)

    graph.to_json(graph_path)
    log.info("Graph built and saved: %s", graph.stats())
    return graph


def _add_entities_to_graph(graph):
    """Extract entities from KUs using simple NLP (capitalized noun phrases)."""
    import re
    from atomicrag.models.graph import Entity, KnowledgeGraph

    entity_names = {}  # normalized_name -> Entity
    ku_entity_map = {}  # ku_id -> [entity_ids]

    for ku in graph.knowledge_units:
        text = ku.content
        # Extract capitalized multi-word phrases (likely proper nouns/entities)
        candidates = re.findall(r'\b([A-Z][a-z]+(?:\s+[A-Z][a-z]+)*)\b', text)
        # Also extract single capitalized words > 2 chars that aren't sentence starters
        singles = re.findall(r'(?<=[.!?]\s)([A-Z][a-z]+)|(?<=\s)([A-Z][a-z]{2,})', text)
        singles = [s[0] or s[1] for s in singles if s[0] or s[1]]
        candidates.extend(singles)

        # Deduplicate
        seen = set()
        entity_ids = []
        for name in candidates:
            if not name or len(name) < 3:
                continue
            key = name.lower().strip()
            if key in seen:
                continue
            seen.add(key)

            if key not in entity_names:
                entity = Entity(name=name, entity_type="UNKNOWN")
                entity_names[key] = entity
            entity_ids.append(entity_names[key].id)

        ku_entity_map[ku.id] = entity_ids
        ku.entity_ids = entity_ids

    entities = list(entity_names.values())
    log.info("Extracted %d unique entities from KUs", len(entities))

    # Embed entities
    if entities:
        log.info("Embedding %d entities...", len(entities))
        ent_texts = [e.name for e in entities]
        ent_embeddings = embed_texts(ent_texts)
        for ent, emb in zip(entities, ent_embeddings):
            ent.embedding = emb

    # Build edges (ku -> entity)
    edges = []
    for ku_id, ent_ids in ku_entity_map.items():
        for ent_id in ent_ids:
            edges.append((ku_id, ent_id))

    return KnowledgeGraph(
        chunks=graph.chunks,
        knowledge_units=graph.knowledge_units,
        entities=entities,
        edges=edges,
    )


# ─── Step 3: Build Traditional Vector Store ──────────────────────────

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


def build_traditional_rag(corpus_docs: List[Dict]) -> VectorStore:
    """Build traditional vector store from corpus."""
    store_path = DATA_DIR / "hotpotqa_vector_store.json"

    if store_path.exists():
        log.info("Loading existing vector store from %s", store_path)
        with open(store_path) as f:
            data = json.load(f)
        return VectorStore(
            chunks=data["chunks"],
            embeddings=np.array(data["embeddings"]),
            metadata=data["metadata"],
        )

    log.info("Building traditional vector store (%d documents)...", len(corpus_docs))

    # Chunk documents into smaller pieces
    chunks = []
    metadata = []
    for doc in corpus_docs:
        text = doc["text"]
        # Split into ~300 char chunks with overlap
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

    log.info("Created %d chunks from %d documents", len(chunks), len(corpus_docs))

    # Embed all chunks
    log.info("Embedding %d chunks...", len(chunks))
    embeddings = embed_texts(chunks)

    store = VectorStore(
        chunks=chunks,
        embeddings=np.array(embeddings),
        metadata=metadata,
    )

    # Save
    with open(store_path, "w") as f:
        json.dump({
            "chunks": chunks,
            "embeddings": [e.tolist() if hasattr(e, 'tolist') else e for e in embeddings],
            "metadata": metadata,
        }, f)
    log.info("Vector store built and saved")
    return store


# ─── Step 4: Retrieval & Generation ──────────────────────────────────

def retrieve_traditional(question: str, store: VectorStore, top_k: int = 5) -> str:
    """Retrieve context using traditional vector similarity."""
    q_emb = embed_texts([question])[0]
    results = store.search(q_emb, top_k=top_k)
    context = "\n\n".join([r["text"] for r in results])
    return context


_retrieve_pipeline = None


def retrieve_graph_rag(question: str, graph, top_k: int = 10) -> str:
    """Retrieve context using AtomicRAG graph traversal."""
    global _retrieve_pipeline
    from atomicrag import RetrievePipeline, AtomicRAGConfig

    if _retrieve_pipeline is None:
        config = AtomicRAGConfig(
            traversal_depth=2,
            beam_size=10,
            anchor_top_k=5,
            query_update_weight=1.0,
            result_top_n=top_k,
            verbose=True,
        )
        _retrieve_pipeline = RetrievePipeline(
            graph=graph,
            llm=GeminiLLM(),
            embedding=GeminiEmbedding(),
            config=config,
        )

    result = _retrieve_pipeline.search(question)

    context_parts = [item.content for item in result.items if item.content]
    return "\n\n".join(context_parts)


ANSWER_PROMPT = """Based on the following context, answer the question concisely and accurately.
If the context doesn't contain enough information, say "I cannot determine this from the given context."

Context:
{context}

Question: {question}

Answer (be concise, 1-3 sentences):"""


def generate_answer(question: str, context: str) -> str:
    """Generate answer from context."""
    prompt = ANSWER_PROMPT.format(context=context, question=question)
    return llm_call(prompt)


# ─── Step 5: Scoring ─────────────────────────────────────────────────

SCORE_PROMPT = """You are evaluating an answer against a gold (correct) answer.

Question: {question}
Generated Answer: {generated}
Gold Answer: {gold}

Rate the generated answer's correctness on a scale of 0.0 to 1.0:
- 1.0: Fully correct, matches the gold answer
- 0.7-0.9: Mostly correct, captures the key facts
- 0.4-0.6: Partially correct, some relevant info but missing key parts
- 0.1-0.3: Mostly wrong, but has minor relevant elements
- 0.0: Completely wrong or irrelevant

Respond with ONLY a JSON object: {{"score": <float>, "reason": "<brief explanation>"}}"""


def score_answer(question: str, generated: str, gold: str) -> Dict:
    """Score a generated answer against gold."""
    resp = llm_call(SCORE_PROMPT.format(question=question, generated=generated, gold=gold))
    # Also compute embedding similarity
    gen_emb = embed_texts([generated[:300]])[0]
    gold_emb = embed_texts([gold[:300]])[0]
    sem_sim = cosine_sim(gen_emb, gold_emb)

    try:
        if resp.startswith("```"):
            resp = "\n".join(l for l in resp.split("\n") if not l.strip().startswith("```"))
        data = json.loads(resp.strip())
        llm_score = float(data.get("score", 0.0))
        reason = data.get("reason", "")
    except:
        llm_score = 0.5
        reason = "parse error"

    acc = 0.75 * llm_score + 0.25 * sem_sim
    return {"acc": acc, "llm_score": llm_score, "sem_sim": sem_sim, "reason": reason}


# ─── Main ────────────────────────────────────────────────────────────

def main():
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    # Step 1: Download HotpotQA
    log.info("=" * 60)
    log.info("STEP 1: Download HotpotQA")
    log.info("=" * 60)
    data = download_hotpotqa()
    log.info("Total questions: %d", len(data))

    # Select 10 hard multi-hop questions
    questions = select_questions(data, n=10)

    # Build corpus from these questions' contexts
    corpus_docs = build_corpus_for_questions(questions)

    # Step 2: Build AtomicRAG graph
    log.info("=" * 60)
    log.info("STEP 2: Build AtomicRAG Knowledge Graph")
    log.info("=" * 60)
    graph = build_graph_rag(corpus_docs)

    # Step 3: Build traditional vector store
    log.info("=" * 60)
    log.info("STEP 3: Build Traditional Vector Store")
    log.info("=" * 60)
    store = build_traditional_rag(corpus_docs)

    # Step 4: Run both RAG systems on 10 questions
    log.info("=" * 60)
    log.info("STEP 4: Run 10 Multi-Hop Questions")
    log.info("=" * 60)

    results = []
    for i, q in enumerate(questions):
        question = q["question"]
        gold_answer = q["answer"]
        supporting_facts = q.get("supporting_facts", [])

        log.info("\n[Q%d] %s", i+1, question)
        log.info("  Gold: %s", gold_answer)
        log.info("  Type: %s | Level: %s | Hops: %d supporting docs",
                 q.get("type", "?"), q.get("level", "?"), len(set(sf[0] for sf in supporting_facts)))

        # Traditional RAG
        t0 = time.time()
        trad_context = retrieve_traditional(question, store)
        trad_answer = generate_answer(question, trad_context)
        trad_time = time.time() - t0
        time.sleep(2)

        # Graph RAG
        t0 = time.time()
        graph_context = retrieve_graph_rag(question, graph)
        graph_answer = generate_answer(question, graph_context)
        graph_time = time.time() - t0
        time.sleep(2)

        # Score both
        trad_score = score_answer(question, trad_answer, gold_answer)
        time.sleep(1)
        graph_score = score_answer(question, graph_answer, gold_answer)
        time.sleep(1)

        result = {
            "id": i+1,
            "question": question,
            "gold_answer": gold_answer,
            "type": q.get("type", ""),
            "level": q.get("level", ""),
            "n_supporting_docs": len(set(sf[0] for sf in supporting_facts)),
            "traditional": {
                "answer": trad_answer,
                "context_preview": trad_context[:200],
                "score": trad_score,
                "time_s": trad_time,
            },
            "graph": {
                "answer": graph_answer,
                "context_preview": graph_context[:200],
                "score": graph_score,
                "time_s": graph_time,
            },
        }
        results.append(result)

        log.info("  TRAD: %s (ACC=%.2f)", trad_answer[:80], trad_score["acc"])
        log.info("  GRAPH: %s (ACC=%.2f)", graph_answer[:80], graph_score["acc"])
        log.info("  %s", ">>> GRAPH WINS" if graph_score["acc"] > trad_score["acc"] else
                 (">>> TRAD WINS" if trad_score["acc"] > graph_score["acc"] else ">>> TIE"))

    # Step 5: Summary
    log.info("\n" + "=" * 60)
    log.info("RESULTS SUMMARY")
    log.info("=" * 60)

    trad_scores = [r["traditional"]["score"]["acc"] for r in results]
    graph_scores = [r["graph"]["score"]["acc"] for r in results]

    print("\n" + "=" * 70)
    print("  HotpotQA Multi-Hop: Traditional RAG vs Graph RAG (10 questions)")
    print("=" * 70)
    print(f"\n{'#':<4} {'Question':<45} {'Trad ACC':>10} {'Graph ACC':>10} {'Winner':>8}")
    print("-" * 80)
    for r in results:
        q_short = r["question"][:42] + "..." if len(r["question"]) > 42 else r["question"]
        t_acc = r["traditional"]["score"]["acc"]
        g_acc = r["graph"]["score"]["acc"]
        winner = "GRAPH" if g_acc > t_acc + 0.02 else ("TRAD" if t_acc > g_acc + 0.02 else "TIE")
        print(f"{r['id']:<4} {q_short:<45} {t_acc:>9.2f} {g_acc:>9.2f} {winner:>8}")

    print("-" * 80)
    print(f"{'AVG':<4} {'':45} {np.mean(trad_scores):>9.3f} {np.mean(graph_scores):>9.3f}")
    print(f"\n  Traditional RAG AVG ACC: {np.mean(trad_scores)*100:.1f}%")
    print(f"  Graph RAG AVG ACC:       {np.mean(graph_scores)*100:.1f}%")
    delta = (np.mean(graph_scores) - np.mean(trad_scores)) * 100
    print(f"  Delta:                   {'+' if delta >= 0 else ''}{delta:.1f}%")
    print(f"\n  Graph RAG wins: {sum(1 for r in results if r['graph']['score']['acc'] > r['traditional']['score']['acc'] + 0.02)}/10")
    print(f"  Traditional wins: {sum(1 for r in results if r['traditional']['score']['acc'] > r['graph']['score']['acc'] + 0.02)}/10")
    print(f"  Ties: {sum(1 for r in results if abs(r['graph']['score']['acc'] - r['traditional']['score']['acc']) <= 0.02)}/10")
    print("=" * 70)

    # Save results
    with open(RESULTS_DIR / "hotpotqa_10q_results.json", "w") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    log.info("Results saved to results/hotpotqa/hotpotqa_10q_results.json")


if __name__ == "__main__":
    main()
