"""Central configuration for the Agentic Graph RAG demo."""

import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"

GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY", "")
MODEL_NAME = os.getenv("MODEL_NAME", "gemini-2.5-flash")
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "models/gemini-embedding-001")

PGVECTOR_HOST = os.getenv("PGVECTOR_HOST", "localhost")
PGVECTOR_PORT = int(os.getenv("PGVECTOR_PORT", "5432"))
PGVECTOR_DB = os.getenv("PGVECTOR_DB", "agentic_rag")
PGVECTOR_USER = os.getenv("PGVECTOR_USER", "postgres")
PGVECTOR_PASSWORD = os.getenv("PGVECTOR_PASSWORD", "postgres")

PGVECTOR_URL = (
    f"postgresql://{PGVECTOR_USER}:{PGVECTOR_PASSWORD}"
    f"@{PGVECTOR_HOST}:{PGVECTOR_PORT}/{PGVECTOR_DB}"
)

ATOMICRAG_PATH = Path("/Users/rjangir/Documents/projects/atomicrag/atomicrag")
BENCHMARK_PATH = Path("/Users/rjangir/Documents/projects/atomicrag/benchmark")
MEDICAL_CORPUS_PATH = BENCHMARK_PATH / "datasets" / "graphrag_bench" / "Datasets" / "Corpus" / "medical.json"
MEDICAL_QUESTIONS_PATH = BENCHMARK_PATH / "datasets" / "graphrag_bench" / "Datasets" / "Questions" / "medical_questions.json"
MEDICAL_GRAPH_PATH = BENCHMARK_PATH / "atomicrag_workspace" / "Medical_graph_vocab.json"

CHUNK_SIZE = 1000
CHUNK_OVERLAP = 200
RETRIEVAL_TOP_K = 8
