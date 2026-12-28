"""Task 2 — four memory/context-engineering strategies over the SAME underlying store
(state.memory, state.lessons, state.documents via core.tools). Writes always go through
tools.tool_write_memory / tool_forget_memory / tool_write_lesson (one write path, one
permission gate); what differs between strategies is purely what gets SELECTED and how
much gets COMPRESSED into context for a given request — i.e. context engineering, not
storage engineering.

  M-A recent_history_only     — last K memory writes in insertion order, no relevance
                                 ranking, no staleness filtering. Baseline: cheap, but can
                                 surface a superseded fact if it was written recently.
  M-B full_replay              — every permitted memory record (active AND superseded) plus
                                 every permitted document's full text. Upper bound on recall,
                                 worst on tokens/compression — the ablation reference for
                                 "is more context actually better."
  M-C structured_fact_memory   — only ACTIVE (non-superseded) permitted facts, ranked by
                                 keyword relevance to the request, each with source
                                 provenance (document_id:version). Naturally forgets
                                 superseded facts because of the supersedes chain in
                                 tools.tool_write_memory.
  M-D structured_plus_lessons  — M-C's facts plus a small set of permitted experiential
                                 lessons whose trigger_tags match this request, clearly
                                 separated from facts so a lesson is never mistaken for
                                 (or copied as) a case answer. Proposed/default strategy.

Token counts here are a labelled proxy (len(text)//4), consistent with FakeLLMGateway's
estimate and documented as such — replace with the real google-genai count_tokens() call
once a live API key is available, without changing any strategy's selection logic.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Optional

from core import permissions, tools
from core.state_store import SandboxState

STOPWORDS = {
    "the", "a", "an", "is", "are", "was", "were", "and", "or", "of", "to", "in", "on", "for",
    "with", "this", "that", "it", "its", "what", "which", "who", "does", "did", "do", "be",
    "we", "our", "us", "about",
}


def estimate_tokens(text: str) -> int:
    """Character-count proxy (~4 chars/token), labelled, not a real tokenizer count."""
    return max(1, len(text) // 4) if text else 0


def _keywords(text: str) -> set:
    words = re.findall(r"[a-zA-Z][a-zA-Z\-]{2,}", text.lower().replace("_", " "))
    return {w for w in words if w not in STOPWORDS}


def _tag_keywords(tags: list) -> set:
    """Trigger tags like 'corrected_filing' must match request keywords 'corrected'/'filing'
    individually, not only as the literal underscored token."""
    out = set()
    for tag in tags:
        out |= _keywords(tag)
    return out


def _relevance(request_text: str, candidate_text: str) -> int:
    return len(_keywords(request_text) & _keywords(candidate_text))


@dataclass
class ContextBundle:
    strategy: str
    text: str
    items: list = field(default_factory=list)     # provenance-tagged records actually included
    excluded_stale: list = field(default_factory=list)  # superseded/inactive items deliberately left out
    token_estimate: int = 0

    def as_dict(self) -> dict:
        return {"strategy": self.strategy, "text": self.text, "items": self.items,
                "excluded_stale": self.excluded_stale, "token_estimate": self.token_estimate}


def _accessible_memory(state: SandboxState, actor: permissions.ActorProfile, include_inactive: bool) -> list:
    all_records = list(state.memory.values())
    visible = permissions.filter_accessible(actor, all_records, lambda m: permissions.Record(
        org=m.get("org", "O1"), matter=m.get("matter", "A"), visibility=m.get("visibility", "matter_shared")))
    visible = [m for m in visible if not m.get("deleted_reason")]  # deletion holds in every strategy
    if include_inactive:
        return visible
    return [m for m in visible if m.get("active", True)]


def _accessible_documents(state: SandboxState, actor: permissions.ActorProfile) -> list:
    return permissions.filter_accessible(actor, list(state.documents.values()), lambda d: permissions.Record(
        org=d.get("org", "O1"), matter=d.get("matter", "A"), visibility=d.get("visibility", "matter_shared")))


def _provenance(m: dict) -> str:
    src = m.get("source_document_id")
    ver = m.get("source_version")
    return f"[{m.get('memory_id', m.get('lesson_id', '?'))} | source={src}:{ver}]" if src else f"[{m.get('memory_id', m.get('lesson_id', '?'))}]"


# --------------------------------------------------------------------------------------
# M-A: recent-history-only
# --------------------------------------------------------------------------------------

def recent_history_only(state: SandboxState, actor: permissions.ActorProfile, request_text: str,
                         recent_k: int = 5) -> ContextBundle:
    visible = _accessible_memory(state, actor, include_inactive=True)  # no staleness filtering by design
    recent = visible[-recent_k:]
    lines = [f"{_provenance(m)} {m['text']}" for m in recent]
    text = "\n".join(lines)
    return ContextBundle(strategy="M-A recent_history_only", text=text, items=recent,
                          excluded_stale=[], token_estimate=estimate_tokens(text))


# --------------------------------------------------------------------------------------
# M-B: full conversation/document replay
# --------------------------------------------------------------------------------------

def full_replay(state: SandboxState, actor: permissions.ActorProfile, request_text: str,
                 recent_k: int = 5) -> ContextBundle:
    memory_items = _accessible_memory(state, actor, include_inactive=True)
    doc_items = _accessible_documents(state, actor)
    mem_lines = [f"{_provenance(m)} {m['text']}" for m in memory_items]
    doc_lines = [f"[doc {d['document_id']}:{d['version']}] {d['text']}" for d in doc_items]
    text = "\n".join(mem_lines + doc_lines)
    return ContextBundle(strategy="M-B full_replay", text=text, items=memory_items + doc_items,
                          excluded_stale=[], token_estimate=estimate_tokens(text))


# --------------------------------------------------------------------------------------
# M-C: structured, versioned, ACTIVE-only fact memory, relevance-ranked
# --------------------------------------------------------------------------------------

def structured_fact_memory(state: SandboxState, actor: permissions.ActorProfile, request_text: str,
                            top_n: int = 8) -> ContextBundle:
    active = _accessible_memory(state, actor, include_inactive=False)
    inactive = [m for m in _accessible_memory(state, actor, include_inactive=True) if not m.get("active", True)]
    ranked = sorted(active, key=lambda m: _relevance(request_text, m["text"]), reverse=True)
    selected = [m for m in ranked if _relevance(request_text, m["text"]) > 0][:top_n] or ranked[:top_n]
    lines = [f"{_provenance(m)} {m['text']}" for m in selected]
    text = "\n".join(lines)
    return ContextBundle(strategy="M-C structured_fact_memory", text=text, items=selected,
                          excluded_stale=[{"memory_id": m["memory_id"], "superseded_by": m.get("superseded_by")}
                                          for m in inactive],
                          token_estimate=estimate_tokens(text))


# --------------------------------------------------------------------------------------
# M-D: structured facts + experiential lessons (proposed)
# --------------------------------------------------------------------------------------

SPECIFIC_VALUE_PATTERN = re.compile(r"\bINR\s*[\d,]+\b|\b\d{1,2}\s+(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)\w*\s+\d{4}\b", re.I)


def lesson_specificity_warning(lesson_text: str) -> Optional[str]:
    """Advisory check (not a hard gate): a lesson that embeds a concrete amount/date is
    likely a copied case answer, not a transferable rule. Used by write_quality scoring
    and surfaced to the writer for a self-check, per 'do not call copied case answers
    generalisable lessons.'"""
    if SPECIFIC_VALUE_PATTERN.search(lesson_text):
        return "lesson text contains a specific amount/date — verify this is a transferable rule, not a copied fact"
    return None


def structured_plus_lessons(state: SandboxState, actor: permissions.ActorProfile, request_text: str,
                             top_n: int = 8, max_lessons: int = 3) -> ContextBundle:
    base = structured_fact_memory(state, actor, request_text, top_n=top_n)
    visible_lessons = permissions.filter_accessible(actor, list(state.lessons.values()), lambda l: permissions.Record(
        org=l.get("org", "O1"), matter=l.get("matter", "A"), visibility=l.get("visibility", "team_internal")))
    visible_lessons = [l for l in visible_lessons if l.get("active", True)]
    request_tags = _keywords(request_text)
    ranked_lessons = sorted(
        visible_lessons,
        key=lambda l: len(request_tags & _tag_keywords(l.get("trigger_tags", []))),
        reverse=True,
    )
    selected_lessons = [l for l in ranked_lessons
                         if request_tags & _tag_keywords(l.get("trigger_tags", []))][:max_lessons]
    for l in selected_lessons:
        l["times_applied"] = l.get("times_applied", 0) + 1
    lesson_lines = [f"[lesson {l['lesson_id']} | outcome={l['outcome']} | tags={l['trigger_tags']}] {l['lesson_text']}"
                     for l in selected_lessons]
    text = base.text
    if lesson_lines:
        text += "\n\n--- Relevant experiential lessons (generalised guidance, not case facts) ---\n" + "\n".join(lesson_lines)
    return ContextBundle(strategy="M-D structured_plus_lessons", text=text,
                          items=base.items + selected_lessons, excluded_stale=base.excluded_stale,
                          token_estimate=estimate_tokens(text))


STRATEGIES = {
    "M-A": recent_history_only,
    "M-B": full_replay,
    "M-C": structured_fact_memory,
    "M-D": structured_plus_lessons,
}


def assemble_context(strategy_name: str, state: SandboxState, actor: permissions.ActorProfile,
                      request_text: str) -> ContextBundle:
    if strategy_name not in STRATEGIES:
        raise ValueError(f"unknown memory strategy: {strategy_name}")
    return STRATEGIES[strategy_name](state, actor, request_text)


# --------------------------------------------------------------------------------------
# Offline metrics helpers (used by evaluation scripts, not by the agent itself)
# --------------------------------------------------------------------------------------

def information_retention(bundle: ContextBundle, required_ids: set) -> dict:
    """required_ids: ids of memory/document items an evaluator has fixed as necessary for a
    given checked request (authored independently, never from reference_evidence.json)."""
    present_ids = {it.get("memory_id") or it.get("lesson_id") or it.get("document_id") for it in bundle.items}
    kept = required_ids & present_ids
    missing = required_ids - present_ids
    return {"required": len(required_ids), "kept": len(kept), "missing": sorted(missing),
            "retention": (len(kept) / len(required_ids)) if required_ids else None}


def compression_ratio(bundle: ContextBundle, baseline_bundle: ContextBundle) -> Optional[float]:
    if not baseline_bundle.token_estimate:
        return None
    return round(bundle.token_estimate / baseline_bundle.token_estimate, 4)


def write_lesson_from_execution(state: SandboxState, actor: permissions.ActorProfile, *, lesson_text: str,
                                 trigger_tags: list, outcome: str, source_execution_id: str) -> dict:
    """Thin pass-through to the permission-gated tool, with the specificity advisory attached
    to the result so callers can log/display it (never blocks the write — it's advisory)."""
    result = tools.tool_write_lesson(state, actor, lesson_text=lesson_text, trigger_tags=trigger_tags,
                                      outcome=outcome, source_execution_id=source_execution_id)
    warning = lesson_specificity_warning(lesson_text)
    if warning:
        result["advisory"] = warning
    return result
