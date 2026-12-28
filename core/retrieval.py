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
import re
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


# --- Whole passages for a prompt ---
# The supplied chunks are fixed 2,000-character windows that usually start and end mid-sentence.
# These helpers only choose positions. The text is always source[start:end], so a passage's label
# can never differ from the text sent with it.

_PARAGRAPH_BREAK = re.compile(r"\n\s*\n")
_SENTENCE_END = re.compile(r"[.?!][\"'”’)\]]*(?=\s)")


def expand_range(text: str, start: int, end: int) -> tuple:
    """Grow a range, never shrink it, by up to PASSAGE_REACH_CHARS on each side: to the nearest
    paragraph edge or the document's own edge, else a sentence edge, else a word edge."""
    low, high = max(0, start - config.PASSAGE_REACH_CHARS), min(len(text), end + config.PASSAGE_REACH_CHARS)
    if start > 0:
        paragraphs = [m.end() for m in _PARAGRAPH_BREAK.finditer(text, low, start)]
        sentences = [m.end() for m in _SENTENCE_END.finditer(text, low, start)]
        if paragraphs:
            start = paragraphs[-1]
        elif low == 0:
            start = 0
        elif sentences:
            start = sentences[0]
        else:
            start = text.rfind(" ", low, start) + 1 or start
    if end < len(text):
        paragraph = _PARAGRAPH_BREAK.search(text, max(0, end - 2), high)
        sentences = [m.end() for m in _SENTENCE_END.finditer(text, end, high)]
        if paragraph:
            end = max(end, paragraph.start())
        elif high == len(text):
            end = high
        elif sentences:
            end = sentences[-1]
        else:
            space = text.find(" ", end, high)
            end = space if space != -1 else end
    return start, end


def split_range(text: str, start: int, end: int) -> list:
    """Split a range at paragraph breaks, and any paragraph over PASSAGE_MAX_CHARS at a sentence
    or word edge. Only whitespace falls between the returned (start, end) ranges."""
    edges = [start] + [m.end() for m in _PARAGRAPH_BREAK.finditer(text, start, end)] + [end]
    ranges = []
    for left, right in zip(edges, edges[1:]):
        while left < right:
            stop = right
            if right - left > config.PASSAGE_MAX_CHARS:
                limit = left + config.PASSAGE_MAX_CHARS
                sentences = [m.end() for m in _SENTENCE_END.finditer(text, left, limit)]
                space = text.rfind(" ", left + 1, limit)
                stop = sentences[-1] if sentences else space if space != -1 else limit
            piece = text[left:stop]
            if piece.strip():
                first = left + len(piece) - len(piece.lstrip())
                ranges.append((first, first + len(piece.strip())))
            left = stop
    return ranges


def whole_passages(retrieved: list, get_text) -> tuple:
    """Turn retrieved chunks, best first, into complete passages in the same order.
    `get_text(document_id, source_version)` returns the full source text, or None.

    A passage is removed as a duplicate only when it lies entirely inside another one from the
    same document and version. Partly overlapping passages are both kept."""
    passages, expanded, duplicates, unreadable = [], 0, 0, []
    for chunk in retrieved:
        doc_id, version = chunk["document_id"], chunk["source_version"]
        start, end = chunk["source_start"], chunk["source_end"]
        text = get_text(doc_id, version)
        if text is None or not 0 <= start < end:
            unreadable.append({"document_id": doc_id, "source_version": version, "start": start, "end": end,
                                "reason": "source text not found"})
            continue
        end = min(end, len(text))
        wide = expand_range(text, start, end)
        expanded += wide != (start, end)
        for first, last in split_range(text, *wide):
            new = {"document_id": doc_id, "source_version": version, "start": first, "end": last,
                   "text": text[first:last]}
            same = [p for p in passages if (p["document_id"], p["source_version"]) == (doc_id, version)]
            if any(p["start"] <= first and last <= p["end"] for p in same):
                duplicates += 1
                continue
            inside = [p for p in same if first <= p["start"] and p["end"] <= last]
            if inside:  # the longer passage takes the better-ranked place of what it contains
                duplicates += len(inside)
                passages[passages.index(inside[0])] = new
                passages = [p for p in passages if not any(p is q for q in inside)]
            else:
                passages.append(new)
    return passages, {"expanded": expanded, "duplicates_removed": duplicates, "unreadable": unreadable}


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
