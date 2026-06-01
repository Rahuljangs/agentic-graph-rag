"""Prompts used by the agent nodes."""

QUERY_ANALYZER_PROMPT = """Analyze this medical question and classify its complexity.

Question: {question}

Classify the complexity as one of:
- "simple": Direct factual lookup (e.g., "What is X?", "What causes Y?")
- "moderate": Requires understanding relationships between 2-3 concepts
- "complex": Requires synthesizing information from multiple sources or reasoning across concepts
- "multi_hop": Requires connecting 3+ pieces of information through intermediate reasoning steps

Also identify the question type:
- "fact_retrieval": Asking for a specific fact
- "complex_reasoning": Requires logical reasoning across information
- "summarization": Asks for a summary of a topic
- "creative": Requires creative or comprehensive response

Respond in EXACTLY this format (no extra text):
COMPLEXITY: <simple|moderate|complex|multi_hop>
TYPE: <fact_retrieval|complex_reasoning|summarization|creative>
"""

TRAVERSAL_PLANNER_PROMPT = """You are controlling a knowledge graph retrieval system for medical Q&A.
Based on the question complexity, decide the optimal graph traversal parameters.

Question: {question}
Complexity: {complexity}
Question Type: {query_type}

Parameters to set:
- traversal_depth (1-4): How many hops through the entity graph
  * 1 = shallow, fast, good for simple facts
  * 2 = balanced, follows one level of relationships
  * 3 = thorough, explores connected concepts deeply
  * 4 = maximum exploration, for complex multi-hop questions
- beam_size (5-20): How many paths to explore at each depth
  * 5 = focused, precise
  * 10 = balanced
  * 15-20 = wide exploration, finds diverse information
- anchor_top_k (5-15): How many initial seed points in the graph
  * 5 = narrow entry, very focused retrieval
  * 10 = balanced
  * 15 = broad entry, captures more starting concepts
- query_update_weight (0.0-1.0): Diversity vs precision trade-off
  * 0.0 = stay focused on the original query
  * 0.5 = moderate diversity
  * 1.0 = maximum diversity, avoids redundant results

Respond in EXACTLY this format (no extra text):
DEPTH: <1-4>
BEAM: <5-20>
ANCHOR: <5-15>
WEIGHT: <0.0-1.0>
REASONING: <one sentence explaining your choice>
"""

ANSWER_GENERATION_PROMPT = """You are a medical knowledge assistant. Answer the question based strictly on the provided context.

Context:
{context}

Question: {question}

Instructions:
- Answer directly and concisely based on the context
- If the context doesn't contain enough information, say "Based on the available information" and provide what you can
- Do not make up information not in the context
- Use medical terminology appropriately
- Maintain factual accuracy

Answer:"""

SUFFICIENCY_CHECK_PROMPT = """Evaluate if this answer adequately addresses the question.

Question: {question}
Answer: {answer}
Context used: {context_preview}

Is this answer sufficient? Consider:
1. Does it directly address the question?
2. Is it factually grounded in the context?
3. Is it complete (doesn't leave obvious gaps)?

Respond with EXACTLY one word: YES or NO
"""
