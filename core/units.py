"""The eight independently-addressable, read-only NLP units (units/manifest.json),
plus the two files they anchor against: documents/judgments.jsonl (clean_v1 court
text) and documents/sentences.jsonl (sentence_id -> exact offsets, used to resolve
evidence_ids and to verify claims against source text in Task 3).

Contract from DATA_FORMAT.md: "An unavailable unit should not disable unrelated
units" and "do not invent a result" for a missing document_id — both enforced by
get_unit() returning an explicit unavailable marker rather than raising or
guessing, and callers treating each unit call independently.
"""
from __future__ import annotations

import json
from functools import lru_cache
from typing import Optional

from core import config

UNIT_NAMES = (
    "metadata", "document_type", "ner", "citations",
    "rhetorical_roles", "extractive_summaries", "abstractive_summaries", "conclusions",
)


def _load_jsonl(path) -> list:
    with path.open(encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


@lru_cache(maxsize=1)
def load_judgments() -> dict:
    """document_id -> {document_id, case_family_id, title, decision_date, text, word_count,
    text_sha256, source_version}."""
    rows = _load_jsonl(config.DOCUMENTS_DIR / "judgments.jsonl")
    return {r["document_id"]: r for r in rows}


@lru_cache(maxsize=1)
def load_sentences() -> dict:
    """document_id -> {sentence_id -> {sentence_id, text, start, end}}."""
    rows = _load_jsonl(config.DOCUMENTS_DIR / "sentences.jsonl")
    out = {}
    for row in rows:
        out[row["document_id"]] = {s["sentence_id"]: s for s in row["sentences"]}
    return out


@lru_cache(maxsize=1)
def load_source_mapping() -> dict:
    rows = _load_jsonl(config.DOCUMENTS_DIR / "source_mapping.jsonl")
    return {r["document_id"]: r for r in rows}


@lru_cache(maxsize=8)
def _load_unit_table(unit_name: str) -> dict:
    if unit_name not in UNIT_NAMES:
        raise ValueError(f"unknown unit: {unit_name}")
    rows = _load_jsonl(config.ANNOTATIONS_DIR / f"{unit_name}.jsonl")
    return {r["document_id"]: r for r in rows}


def get_unit(unit_id: str, document_id: str) -> dict:
    """Returns the unit's saved record, or an explicit unavailable marker — never a
    fabricated result. Callers (agent/tools layer) must surface 'available': False
    to the model rather than silently omitting it, per "report missing records,
    invalid inputs and unavailable units explicitly."
    """
    judgments = load_judgments()
    if document_id not in judgments:
        return {"available": False, "unit_id": unit_id, "document_id": document_id,
                "reason": "unknown document_id"}
    try:
        table = _load_unit_table(unit_id)
    except ValueError as exc:
        return {"available": False, "unit_id": unit_id, "document_id": document_id, "reason": str(exc)}
    row = table.get(document_id)
    if row is None:
        return {"available": False, "unit_id": unit_id, "document_id": document_id,
                "reason": "no record for this document in this unit"}
    return {
        "available": True,
        "unit_id": unit_id,
        "document_id": row["document_id"],
        "source_version": row["source_version"],
        "source_text_sha256": row["source_text_sha256"],
        "annotation_status": row["annotation_status"],
        "data": row["data"],
    }


def resolve_evidence_text(document_id: str, sentence_ids: list) -> Optional[list]:
    """Resolve evidence_ids against documents/sentences.jsonl — the mechanical check used
    throughout Task 3's claim verification (does the cited span exist and what does it say)."""
    table = load_sentences().get(document_id)
    if table is None:
        return None
    out = []
    for sid in sentence_ids:
        s = table.get(sid)
        if s is None:
            return None
        out.append(s["text"])
    return out


# --- Tool schema for Gemini function-calling (shared by every orchestration strategy) ---
UNIT_TOOL_DECLARATION = {
    "name": "get_unit",
    "description": (
        "Fetch a saved, precomputed NLP output for one public court document. "
        "Read-only, independent per unit; an unavailable unit does not affect others. "
        "Model-generated aid, not checked truth — verify important claims against source text."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "unit_id": {"type": "string", "enum": list(UNIT_NAMES)},
            "document_id": {"type": "string", "description": "A document_id from documents/judgments.jsonl"},
        },
        "required": ["unit_id", "document_id"],
    },
}

READ_JUDGMENT_TOOL_DECLARATION = {
    "name": "read_judgment_text",
    "description": "Read the clean_v1 full text (or a character span of it) of one public court judgment by document_id.",
    "parameters": {
        "type": "object",
        "properties": {
            "document_id": {"type": "string"},
            "start": {"type": "integer", "description": "optional zero-based start offset"},
            "end": {"type": "integer", "description": "optional end offset (exclusive)"},
        },
        "required": ["document_id"],
    },
}


def read_judgment_text(document_id: str, start: Optional[int] = None, end: Optional[int] = None) -> dict:
    judgments = load_judgments()
    doc = judgments.get(document_id)
    if doc is None:
        return {"available": False, "document_id": document_id, "reason": "unknown document_id"}
    text = doc["text"]
    if start is not None and end is not None:
        text = text[start:end]
    return {
        "available": True,
        "document_id": document_id,
        "source_version": doc["source_version"],
        "source_text_sha256": doc["text_sha256"],
        "text": text,
    }
