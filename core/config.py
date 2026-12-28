"""Paths, environment loading, and the explicit evaluator-only firewall list.

Everything here resolves relative to the data pack root (this repo root), so the
same code works regardless of current working directory (CLI adapter, UI, tests).
"""
from __future__ import annotations

import os
from pathlib import Path

try:
    from dotenv import load_dotenv
except ImportError:  # pragma: no cover - optional until requirements-app.txt is installed
    load_dotenv = None

ROOT = Path(__file__).resolve().parent.parent

if load_dotenv is not None:
    load_dotenv(ROOT / ".env")

# --- Dataset paths (read-only; never write into these) ---
DOCUMENTS_DIR = ROOT / "documents"
ANNOTATIONS_DIR = ROOT / "annotations"
UNITS_MANIFEST = ROOT / "units" / "manifest.json"
RAG_PLAIN_DIR = ROOT / "rag" / "plain"
RAG_METADATA_DIR = ROOT / "rag" / "metadata"
RAG_ENCODER_INFO = ROOT / "rag" / "encoder.json"
RAG_QUERY_EXAMPLES = ROOT / "rag" / "query_examples.jsonl"
RAG_QUERY_EMBEDDINGS = ROOT / "rag" / "query_embeddings.npy"
STORY_DIR = ROOT / "story"
RESEARCH_DIR = ROOT / "research"
COMMON_DIR = ROOT / "common"

# Files that must NEVER be imported, read, or passed into the agent, its tools,
# memory or the prompt optimiser. Only offline scoring/report-writing code may
# touch these, and only after a run has produced its own independent output.
EVALUATOR_ONLY_FILES = {
    COMMON_DIR / "expected.json",
    RESEARCH_DIR / "reference_evidence.json",
}

# --- App-owned paths (new; safe to write) ---
RUNS_DIR = ROOT / "runs"
RESULTS_DIR = ROOT / "results"
RUNS_DIR.mkdir(exist_ok=True)
RESULTS_DIR.mkdir(exist_ok=True)

# --- Judgment passages sent to the model in Task 3 (used by core/retrieval.py and core/investigate.py) ---
# Whole passages only: one that does not fit the budget is left out and recorded, never cut.
RESEARCH_CONTEXT_CHARS = int(os.environ.get("RESEARCH_CONTEXT_CHARS", "24000"))
PASSAGE_REACH_CHARS = 1000  # how far a retrieved chunk may grow on each side to end cleanly
PASSAGE_MAX_CHARS = 2400  # longest single passage
# Cited text sent to one support check, also in whole passages only.
SUPPORT_EVIDENCE_CHARS = int(os.environ.get("SUPPORT_EVIDENCE_CHARS", "12000"))

# --- Model configuration (Task 2 "two model configurations" lives here) ---
GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY", "")
# Model history for this project's key, verified live on 2026-12-24 (see PROJECT_README.md's
# status section for the full account — this is a real, reportable free-tier constraint):
#   gemini-2.5-flash       -> 404 "no longer available to new users"
#   gemini-3.5-flash       -> worked, but its free-tier quota is 20 requests/DAY and was
#                             exhausted after ~9 calls into the very first benchmark case.
#   gemini-3.5-flash-lite  -> worked, 500 requests/day, exhausted after the 36-case matrix
#                             plus two investigation-matrix runs (~550+ real calls that day).
#   gemini-3.1-flash-lite  -> verified working with its own separate daily quota bucket once
#                             the above were exhausted; used for both configs below.
# Both model configs point at the SAME model (gemini-3.1-flash-lite) with different settings —
# explicitly permitted ("Different model configurations may use the same underlying model,
# with different settings") and the only way to keep both configs usable within one key's
# daily quota after two other models were exhausted by real experimentation in one session.
GEMINI_MODEL_PRIMARY = os.environ.get("GEMINI_MODEL_PRIMARY", "gemini-3.1-flash-lite")
GEMINI_MODEL_SECONDARY = os.environ.get("GEMINI_MODEL_SECONDARY", "gemini-3.1-flash-lite")

# bge-m3 is the ONLY compatible query encoder for the supplied vectors (rag/encoder.json).
# Loaded lazily in core/retrieval.py so importing config.py never triggers a model download.
COMPATIBLE_ENCODER_INFO_PATH = RAG_ENCODER_INFO


def assert_no_evaluator_leak(obj_repr: str) -> None:
    """Defence-in-depth: raise if a trace/prompt accidentally stringifies an evaluator-only path."""
    for forbidden in EVALUATOR_ONLY_FILES:
        if forbidden.name in obj_repr:
            raise RuntimeError(f"Evaluator-only file reference leaked into agent-facing content: {forbidden.name}")
