# Evaluation Results

## HotpotQA Multi-Hop Reasoning (Primary Benchmark)

**100 bridge-type questions** requiring connecting facts across 2+ documents.

| | Traditional RAG | Graph RAG (AtomicRAG) |
|--|:-:|:-:|
| **Answer Correctness** | 70.9% | **79.4%** |
| **Wins** | 4/100 | **20/100** |
| **Ties** | 76/100 | 76/100 |
| **Delta** | — | **+8.5%** |

### Why Graph RAG Wins Here

HotpotQA questions are multi-hop by design — they require reasoning across multiple documents:
- "What government position was held by the woman who portrayed Corliss Archer?" (actress → role)
- "The director of Big Stone Gap is based in which neighborhood?" (film → director → location)

Traditional vector search finds one hop but misses the connection. Graph traversal follows entity links to gather the complete evidence chain.

### Graph Statistics
- **Corpus**: 1,000 Wikipedia paragraphs (100 questions × 10 contexts each)
- **Knowledge Graph**: 4,984 KUs, 29,256 entities, 76,063 edges
- **Vector Store**: 2,584 chunks embedded with Gemini

---

## Medical Dataset (GraphRAG-Bench)

**200 questions** across 4 types, scored on 6 metrics using LLM-as-judge.

### Overall Scores

| Metric | Traditional RAG | Graph RAG | Delta |
|--------|:-:|:-:|:-:|
| Answer Correctness | **54.2%** | 52.8% | -1.4% |
| Faithfulness | **72.8%** | 45.7% | -27.1% |
| Context Relevance | **82.0%** | 53.3% | -28.7% |
| Context Recall | **69.7%** | 45.2% | -24.5% |
| Answer Relevance | **88.1%** | 84.6% | -3.5% |
| ROUGE-L | 21.0% | 20.4% | -0.6% |

### By Question Type (Answer Correctness)

| Type | Traditional | Graph RAG | Delta |
|------|:-:|:-:|:-:|
| Fact Retrieval | **68.4%** | 60.4% | -8.0% |
| Complex Reasoning | **59.3%** | 52.6% | -6.7% |
| Contextual Summarize | 54.6% | **59.3%** | +4.7% |
| Creative Generation | 36.3% | **40.4%** | +4.0% |

### Analysis

The medical dataset is primarily single-hop factual lookups where vector similarity excels. Graph RAG shows advantages on:
- **Contextual Summarize** (+4.7%): Needs broader context from connected entities
- **Creative Generation** (+4.0%): Benefits from diverse knowledge paths

The lower Faithfulness/Context Relevance scores for Graph RAG reflect that graph traversal returns broader (more connected) context rather than narrowly similar chunks — the answer quality remains comparable but the retrieved context is less "focused."

---

## Reproduction

```bash
# HotpotQA (primary — shows Graph RAG advantage)
python -m scripts.hotpotqa_eval_100

# Medical dataset
python -m scripts.run_evaluation
python -m scripts.run_scoring
```

Results are checkpointed and can resume from interruptions.
