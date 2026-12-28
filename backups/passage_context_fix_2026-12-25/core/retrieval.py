"""Dual-profile retrieval over the supplied embeddings (rag/plain, rag/metadata).

Both profiles are exposed behind one function with a `profile` switch so every
investigation/orchestration strategy can select, compare or ensemble them without
duplicating the search code — this IS the "both retrieval profiles" comparison
surface required in Task 1/3's component ablation.

The query encoder (bge-m3, see rag/encoder.json) is loaded lazily and cached, so
importing this module — or running anything that never needs a *new* query
encoded (e.g. replaying the four supplied example questions) — costs nothing.
"""
from __future__ import annotations

import json
from functools import lru_cache
from typing import Literal

import numpy as np

from core import config

Profile = Literal["plain", "metadata"]

_PROFILE_DIRS = {"plain": config.RAG_PLAIN_DIR, "metadata": config.RAG_METADATA_DIR}


def _load_jsonl(path) -> list:
    with path.open(encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


@lru_cache(maxsize=2)
def _load_profile(profile: Profile):
    directory = _PROFILE_DIRS[profile]
    chunks = _load_jsonl(directory / "chunks.jsonl")
    vectors = np.load(directory / "embeddings.npy", allow_pickle=False)
    norms = np.linalg.norm(vectors, axis=1)
    return chunks, vectors, norms


@lru_cache(maxsize=2)
def load_profile_documents(profile: Profile) -> dict:
    """document_id -> full-text record for a RAG profile's own source capture (rag_plain /
    rag_metadata), used to structurally verify claims whose evidence cites that version
    rather than clean_v1. Offsets must never be mixed across profiles/versions."""
    directory = _PROFILE_DIRS[profile]
    rows = _load_jsonl(directory / "documents.jsonl")
    return {r["document_id"]: r for r in rows}


@lru_cache(maxsize=1)
def _encoder():
    """Lazy-loaded bge-m3 (CPU). Only imported/downloaded on first *new* query encode,
    so replaying the four supplied example questions (which already have saved vectors)
    never requires this — keeping smoke tests and example replay dependency-light."""
    from sentence_transformers import SentenceTransformer

    settings = json.loads(config.RAG_ENCODER_INFO.read_text(encoding="utf-8"))
    return SentenceTransformer(
        settings["model_id"],
        revision=settings["compatible_query_encoder_revision"],
        device="cpu",
    )


def encode_query(text: str) -> np.ndarray:
    model = _encoder()
    return model.encode(text, normalize_embeddings=True, convert_to_numpy=True)


def load_example_query(index: int) -> tuple:
    """Returns (query_text, query_vector) for one of the four ungraded loading examples,
    using the saved query_embeddings.npy — no encoder download needed."""
    queries = _load_jsonl(config.RAG_QUERY_EXAMPLES)
    vectors = np.load(config.RAG_QUERY_EMBEDDINGS, allow_pickle=False)
    return queries[index]["query"], vectors[index]


def search(query_vector: np.ndarray, profile: Profile = "plain", top_k: int = 5,
           document_id_filter=None) -> list:
    """Cosine similarity search (saved vectors are ~unit norm but we normalize defensively,
    per DATA_FORMAT.md: 'small differences from unit length remain')."""
    chunks, vectors, norms = _load_profile(profile)
    qnorm = float(np.linalg.norm(query_vector)) or 1.0
    scores = (vectors @ query_vector) / (norms * qnorm)
    order = np.argsort(-scores)
    results = []
    for i in order:
        chunk = chunks[int(i)]
        if document_id_filter and chunk["document_id"] not in document_id_filter:
            continue
        results.append({
            "profile": profile,
            "chunk_id": chunk["chunk_id"],
            "document_id": chunk["document_id"],
            "source_version": chunk["source_version"],
            "score": float(scores[i]),
            "text": chunk["text"],  # the actual quotable passage
            "source_start": chunk["source_start"],
            "source_end": chunk["source_end"],
            "source_text_sha256": chunk["source_text_sha256"],
            "context_text": chunk.get("context_text"),  # generated prefix; NOT a court quotation
        })
        if len(results) >= top_k:
            break
    return results


# --- Tool schema for Gemini function-calling ---
RETRIEVE_TOOL_DECLARATION = {
    "name": "retrieve_passages",
    "description": (
        "Semantic search over the 230-court-record library. Two profiles: 'plain' (ordinary "
        "chunk embeddings) and 'metadata' (chunks embedded with a generated document-context "
        "prefix — the prefix is a discovery aid, never a court quotation). Returns the "
        "quotable source passage, its document_id and exact offsets for citation."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "query": {"type": "string"},
            "profile": {"type": "string", "enum": ["plain", "metadata"]},
            "top_k": {"type": "integer"},
        },
        "required": ["query", "profile"],
    },
}


def retrieve_passages(query: str, profile: Profile = "plain", top_k: int = 5) -> dict:
    vector = encode_query(query)
    return {"query": query, "profile": profile, "results": search(vector, profile=profile, top_k=top_k)}
