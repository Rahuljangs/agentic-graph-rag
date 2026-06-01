"""Text chunking for traditional RAG pipeline."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import List

from src.config import CHUNK_SIZE, CHUNK_OVERLAP, MEDICAL_CORPUS_PATH

logger = logging.getLogger(__name__)


def load_medical_corpus() -> str:
    """Load the medical corpus text from GraphRAG-Bench."""
    with open(MEDICAL_CORPUS_PATH, "r", encoding="utf-8") as f:
        data = json.load(f)
    return data[0]["context"]


def recursive_chunk(
    text: str,
    chunk_size: int = CHUNK_SIZE,
    overlap: int = CHUNK_OVERLAP,
) -> List[str]:
    """Split text into overlapping chunks using recursive character splitting."""
    separators = ["\n\n", "\n", ". ", "? ", "! ", "; ", ", ", " "]
    return _split(text, separators, chunk_size, overlap)


def _split(text: str, separators: List[str], chunk_size: int, overlap: int) -> List[str]:
    """Recursively split text by trying separators in order."""
    if len(text) <= chunk_size:
        return [text.strip()] if text.strip() else []

    # Try each separator until we find one that exists in the text
    sep = None
    for s in separators:
        if s in text:
            sep = s
            break

    if sep is None:
        # No separator found, force split at chunk_size
        chunks = []
        for i in range(0, len(text), chunk_size - overlap):
            chunk = text[i : i + chunk_size]
            if chunk.strip():
                chunks.append(chunk.strip())
        return chunks

    # Split by the separator
    parts = text.split(sep)
    chunks = []
    current = ""

    for part in parts:
        # If adding this part exceeds chunk_size, save current and start new
        candidate = current + sep + part if current else part
        if len(candidate) > chunk_size:
            if current.strip():
                chunks.append(current.strip())
            # Start new chunk with overlap from previous
            if overlap > 0 and current:
                overlap_text = current[-overlap:]
                current = overlap_text + sep + part
            else:
                current = part
            # If the new current is still too big, recursively split it
            if len(current) > chunk_size:
                remaining_seps = separators[separators.index(sep) + 1:]
                if remaining_seps:
                    sub_chunks = _split(current, remaining_seps, chunk_size, overlap)
                    if sub_chunks:
                        chunks.extend(sub_chunks[:-1])
                        current = sub_chunks[-1] if sub_chunks else ""
                    else:
                        current = ""
                else:
                    # Force split
                    for i in range(0, len(current), chunk_size - overlap):
                        ch = current[i : i + chunk_size]
                        if ch.strip():
                            chunks.append(ch.strip())
                    current = ""
        else:
            current = candidate

    if current.strip():
        chunks.append(current.strip())

    return chunks


def chunk_medical_corpus() -> List[dict]:
    """Load and chunk the medical corpus, returning list of {id, text} dicts."""
    corpus_text = load_medical_corpus()
    chunks = recursive_chunk(corpus_text)
    avg_len = sum(len(c) for c in chunks) // max(len(chunks), 1)
    logger.info("Chunked medical corpus into %d chunks (avg %d chars)", len(chunks), avg_len)
    return [{"id": f"chunk-{i:04d}", "text": chunk} for i, chunk in enumerate(chunks)]
