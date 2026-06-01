"""Setup Traditional RAG: chunk the medical corpus, embed it, and store locally.

Usage:
    python -m scripts.setup_pgvector
"""

import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.traditional_rag.chunker import chunk_medical_corpus
from src.traditional_rag.vector_store import LocalVectorStore, embed_texts

logging.basicConfig(
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    level=logging.INFO,
    datefmt="%H:%M:%S",
)
log = logging.getLogger("setup_traditional_rag")


def main():
    store = LocalVectorStore()

    if store.is_populated():
        count = store.count()
        log.info("Vector store already populated with %d chunks. Skipping.", count)
        log.info("Delete data/traditional_rag_store.json to rebuild.")
        return

    log.info("Chunking medical corpus...")
    chunks = chunk_medical_corpus()
    log.info("Created %d chunks", len(chunks))

    log.info("Embedding chunks (this may take a few minutes)...")
    texts = [c["text"] for c in chunks]
    embeddings = embed_texts(texts)
    log.info("Generated %d embeddings (dim=%d)", len(embeddings), len(embeddings[0]))

    log.info("Storing in local vector store...")
    store.insert_chunks(chunks, embeddings)

    final_count = store.count()
    log.info("Done! Vector store now has %d chunks.", final_count)


if __name__ == "__main__":
    main()
