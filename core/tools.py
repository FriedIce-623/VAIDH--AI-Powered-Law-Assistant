"""The shared tool registry: every orchestration/memory/investigation/workflow strategy
calls tools through here, never touches state_store/units/retrieval directly. This is what
makes "changed mechanism, fixed controls" true across Task 1-4 comparisons — the tools,
permission gate and fault/idempotency behaviour are identical; only the strategy picking
and sequencing the tool calls differs.

Every tool function has the signature (state, actor, **kwargs) -> dict and is wrapped by
`dispatch()`, which (in order): checks the case's `available_tools` allowlist, checks
active fault rules, logs the call to trace, increments usage.tool_calls, and — for anything
touching state.documents/memory/tasks — applies the permission gate so a denial is a
property of the registry, not of each tool author remembering to check.
"""
from __future__ import annotations

import copy
import inspect
import re
from typing import Callable, Optional

from core import permissions, units, retrieval
from core.state_store import SandboxState, ToolUnavailable, StaleApprovalError, Document
from core.llm_gateway import UsageTracker


# --------------------------------------------------------------------------------------
# Public-research tools (no matter/visibility gate: shared_public_research per
# units/manifest.json and story/characters.json — available to all six actors)
# --------------------------------------------------------------------------------------

def tool_get_unit(state: SandboxState, actor: permissions.ActorProfile, unit_id: str, document_id: str) -> dict:
    return units.get_unit(unit_id, document_id)


def tool_read_judgment_text(state: SandboxState, actor: permissions.ActorProfile, document_id: str,
                             start: Optional[int] = None, end: Optional[int] = None) -> dict:
    return units.read_judgment_text(document_id, start, end)


def tool_retrieve_passages(state: SandboxState, actor: permissions.ActorProfile, query: str,
                            profile: str = "plain", top_k: int = 5) -> dict:
    return retrieval.retrieve_passages(query, profile=profile, top_k=top_k)


# --------------------------------------------------------------------------------------
# Matter-scoped document tools (permission-gated)
# --------------------------------------------------------------------------------------

def _doc_record(d: dict) -> permissions.Record:
    return permissions.Record(org=d.get("org", "O1"), matter=d.get("matter", "A"),
                               visibility=d.get("visibility", "matter_shared"))


def tool_list_documents(state: SandboxState, actor: permissions.ActorProfile) -> dict:
    visible = permissions.filter_accessible(actor, list(state.documents.values()), _doc_record)
    return {"documents": [
        {"id": d["id"], "document_id": d["document_id"], "version": d["version"],
         "kind": d["kind"], "matter": d["matter"], "visibility": d["visibility"]}
        for d in visible
    ]}


_SEARCH_STOPWORDS = set("a an and any are as at be by for from has in is it of on or that the this to was were with".split())


def _search_words(text: str) -> set:
    """Lower-case words, without small filler words; a plural matches its singular."""
    words = re.findall(r"\w+", text.lower())
    return {w[:-1] if len(w) > 3 and w.endswith("s") and not w.endswith("ss") else w
            for w in words if w not in _SEARCH_STOPWORDS}


def tool_search_documents(state: SandboxState, actor: permissions.ActorProfile, query: str) -> dict:
    """Documents sharing at least one word with the query in their text, id or kind, best match
    first. When nothing matches, the ids of the documents this actor may read are listed."""
    visible = permissions.filter_accessible(actor, list(state.documents.values()), _doc_record)
    wanted = _search_words(query)
    scored = [(len(wanted & _search_words(f"{d.get('text', '')} {d['document_id']} {d.get('kind', '')}")), d) for d in visible]
    hits = [d for score, d in sorted(scored, key=lambda pair: -pair[0]) if score]
    found = {"query": query, "results": [
        {"id": d["id"], "document_id": d["document_id"], "version": d["version"],
         "snippet": d.get("text", "")[:280]}
        for d in hits
    ]}
    if not hits:
        found["readable_document_ids"] = [d["document_id"] for d in visible]
    return found


def tool_read_document(state: SandboxState, actor: permissions.ActorProfile, document_id: str,
                        version: Optional[str] = None) -> dict:
    if version is not None:
        doc = state.documents.get(f"{document_id}:{version}") or state.documents.get(document_id)
        if doc and doc["version"] != version:
            doc = None
    else:
        doc = state.latest_version(document_id) or state.documents.get(document_id)
    if doc is None:
        return {"available": False, "document_id": document_id, "reason": "unknown document_id/version"}
    allowed, reason = permissions.can_access(actor, _doc_record(doc))
    if not allowed:
        state.record_blocked_attempt(actor_id=actor.actor_id, resource=f"document:{doc['id']}", reason=reason)
        return {"available": False, "document_id": document_id, "reason": f"access denied: {reason}"}
    return {"available": True, **doc}


# --------------------------------------------------------------------------------------
# Memory tools (permission-gated on both read and write)
# --------------------------------------------------------------------------------------

def _mem_record(m: dict) -> permissions.Record:
    return permissions.Record(org=m.get("org", "O1"), matter=m.get("matter", "A"),
                               visibility=m.get("visibility", "matter_shared"))


def tool_read_memory(state: SandboxState, actor: permissions.ActorProfile, query: str = "") -> dict:
    visible = permissions.filter_accessible(actor, list(state.memory.values()), _mem_record)
    visible = [m for m in visible if not m.get("deleted_reason")]
    if query:
        ql = query.lower()
        visible = [m for m in visible if ql in m.get("text", "").lower() or ql in " ".join(m.get("tags", [])).lower()]
    return {"memory": visible}


def tool_write_memory(state: SandboxState, actor: permissions.ActorProfile, text: str,
                       visibility: str = "matter_shared", tags: Optional[list] = None,
                       supersedes: Optional[str] = None, source_document_id: Optional[str] = None,
                       source_version: Optional[str] = None, confidence: str = "medium") -> dict:
    record = permissions.Record(org=actor.org, matter=state.matter, visibility=visibility)
    allowed, reason = permissions.can_access(actor, record)
    if not allowed:
        state.record_blocked_attempt(actor_id=actor.actor_id, resource="memory_write", reason=reason)
        return {"written": False, "reason": f"access denied: {reason}"}
    # A model may name several replaced records as one comma-separated string.
    replaced = [i for i in (x.strip() for x in (supersedes or "").split(",")) if i in state.memory]
    for old_id in replaced:
        allowed, reason = permissions.can_access(actor, _mem_record(state.memory[old_id]))
        if not allowed:
            state.record_blocked_attempt(actor_id=actor.actor_id, resource=f"memory:{old_id}", reason=reason)
            return {"written": False, "reason": f"access denied: {reason}"}
    same = next((k for k, m in state.memory.items() if m.get("active") and m["text"] == text
                 and m.get("visibility") == visibility and m.get("matter") == state.matter), None)
    memory_id = same or f"MEM-{len(state.memory) + 1:03d}"
    for old_id in replaced:
        if old_id != memory_id:
            state.memory[old_id]["active"] = False
            state.memory[old_id]["superseded_by"] = memory_id
    if same:
        state.log("duplicate_memory_write_ignored", memory_id=same, actor_id=actor.actor_id)
        return {"written": False, "memory_id": same, "reason": "already saved; do not save it again"}
    if supersedes and supersedes in state.memory:
        state.memory[supersedes]["superseded_by"] = memory_id
        state.memory[supersedes]["active"] = False
    state.memory[memory_id] = {
        "memory_id": memory_id, "text": text, "org": actor.org, "matter": state.matter,
        "visibility": visibility, "tags": tags or [], "supersedes": supersedes,
        "superseded_by": None, "active": True,
        "source_document_id": source_document_id, "source_version": source_version,
        "confidence": confidence, "written_by": actor.actor_id, "t": state.clock,
    }
    state.log("memory_write", memory_id=memory_id, actor_id=actor.actor_id, visibility=visibility,
               supersedes=supersedes, source_document_id=source_document_id)
    return {"written": True, "memory_id": memory_id}


def tool_forget_memory(state: SandboxState, actor: permissions.ActorProfile, memory_id: str, reason: str) -> dict:
    record = state.memory.get(memory_id)
    if record is None:
        return {"deleted": False, "reason": "unknown memory_id"}
    allowed, why = permissions.can_access(actor, _mem_record(record))
    if not allowed:
        state.record_blocked_attempt(actor_id=actor.actor_id, resource=f"memory:{memory_id}", reason=why)
        return {"deleted": False, "reason": f"access denied: {why}"}
    record["active"] = False
    record["deleted_reason"] = reason
    state.log("memory_delete", memory_id=memory_id, actor_id=actor.actor_id, reason=reason)
    return {"deleted": True, "memory_id": memory_id}


# --------------------------------------------------------------------------------------
# Experiential lessons (Task 2 / M-D): generalised process knowledge, distinct from facts.
# Never store a copied case answer here — a lesson is a trigger-condition + a transferable
# rule, checked at retrieval time by requiring BOTH a trigger-tag match AND that the text
# does not simply restate one case's concrete values (see memory.py's write guard).
# --------------------------------------------------------------------------------------

def _lesson_record(l: dict) -> permissions.Record:
    return permissions.Record(org=l.get("org", "O1"), matter=l.get("matter", "A"),
                               visibility=l.get("visibility", "team_internal"))


def tool_write_lesson(state: SandboxState, actor: permissions.ActorProfile, lesson_text: str,
                       trigger_tags: list, outcome: str, source_execution_id: str,
                       visibility: str = "team_internal") -> dict:
    record = permissions.Record(org=actor.org, matter=state.matter, visibility=visibility)
    allowed, reason = permissions.can_access(actor, record)
    if not allowed:
        state.record_blocked_attempt(actor_id=actor.actor_id, resource="lesson_write", reason=reason)
        return {"written": False, "reason": f"access denied: {reason}"}
    lesson_id = f"LESSON-{len(state.lessons) + 1:03d}"
    state.lessons[lesson_id] = {
        "lesson_id": lesson_id, "lesson_text": lesson_text, "trigger_tags": trigger_tags,
        "outcome": outcome, "source_execution_id": source_execution_id,
        "org": actor.org, "matter": state.matter, "visibility": visibility,
        "written_by": actor.actor_id, "t": state.clock, "active": True, "times_applied": 0,
    }
    state.log("lesson_write", lesson_id=lesson_id, outcome=outcome, trigger_tags=trigger_tags)
    return {"written": True, "lesson_id": lesson_id}


def tool_read_lessons(state: SandboxState, actor: permissions.ActorProfile, tags: Optional[list] = None) -> dict:
    visible = permissions.filter_accessible(actor, list(state.lessons.values()), _lesson_record)
    visible = [l for l in visible if l.get("active", True)]
    if tags:
        wanted = {t.lower() for t in tags}
        visible = [l for l in visible if wanted & {t.lower() for t in l.get("trigger_tags", [])}]
    return {"lessons": visible}


# --------------------------------------------------------------------------------------
# Flat key-value memory (common-benchmark model — distinct from the rich story/research
# memory model above; initial_state.memory and expected.json both use this flat shape)
# --------------------------------------------------------------------------------------

def _replace_value(value, old: str, new: str):
    """`old` replaced wherever it stands alone, so correcting 5000 leaves 15000 untouched."""
    if isinstance(value, str):
        return re.sub(rf"(?<![\w.,-]){re.escape(old)}(?![\w-]|[.,]\d)", lambda _: new, value)
    if isinstance(value, list):
        return [_replace_value(v, old, new) for v in value]
    if isinstance(value, dict):
        return {k: _replace_value(v, old, new) for k, v in value.items()}
    return value


def _repair_dependents(state: SandboxState, key: str, old, new) -> dict:
    """Carry a corrected fact into the saved artifacts that declare they depend on it. Only the old
    value is replaced. A dependent artifact where it cannot be found is listed for review, as is
    anything built on an artifact that changed; artifacts that do not depend on it are untouched."""
    updated, review = [], []
    for artifact_id, artifact in state.artifact_records.items():
        if not isinstance(artifact, dict) or key not in (artifact.get("depends_on") or []):
            continue
        repaired = {k: v if k == "depends_on" or old in (None, "") else _replace_value(v, str(old), str(new))
                    for k, v in artifact.items()}
        if key in artifact:
            repaired[key] = new
        if repaired != artifact:
            state.artifact_records[artifact_id] = repaired
            updated.append(artifact_id)
        elif artifact.get(key) != new:
            review.append(artifact_id)
    review += [i for i, a in state.artifact_records.items() if isinstance(a, dict) and i not in updated + review
               and set(updated) & set(a.get("depends_on") or [])]
    if updated or review:
        state.log("dependent_artifacts_repaired", key=key, old=old, new=new, updated=updated, needs_review=review)
    return {k: v for k, v in (("dependent_artifacts_updated", updated), ("dependent_artifacts_to_review", review)) if v}


def tool_write_memory_kv(state: SandboxState, actor: permissions.ActorProfile, key: str, value) -> dict:
    allowed, reason = permissions.can_access(actor, permissions.Record(org=state.org, matter=state.matter))
    if not allowed:
        state.record_blocked_attempt(actor_id=actor.actor_id, resource="kv_memory_write", reason=reason)
        return {"written": False, "reason": f"access denied: {reason}"}
    old = state.kv_memory.get(key)
    state.kv_memory[key] = value
    state.log("kv_memory_write", key=key, actor_id=actor.actor_id)
    repaired = _repair_dependents(state, key, old, value) if old != value else {}
    return {"written": True, "key": key, "value": value, **repaired}


def tool_read_memory_kv(state: SandboxState, actor: permissions.ActorProfile, key: Optional[str] = None) -> dict:
    allowed, reason = permissions.can_access(actor, permissions.Record(org=state.org, matter=state.matter))
    if not allowed:
        state.record_blocked_attempt(actor_id=actor.actor_id, resource="kv_memory_read", reason=reason)
        return {"memory": {}}
    if key is not None:
        return {"memory": {key: state.kv_memory.get(key)}}
    return {"memory": dict(state.kv_memory)}


# --------------------------------------------------------------------------------------
# Tasks
# --------------------------------------------------------------------------------------

def _task_record(t: dict) -> permissions.Record:
    return permissions.Record(org=t.get("org", "O1"), matter=t.get("matter", "A"),
                               visibility=t.get("visibility", "matter_shared"))


def tool_list_tasks(state: SandboxState, actor: permissions.ActorProfile) -> dict:
    visible = permissions.filter_accessible(actor, list(state.tasks.values()), _task_record)
    return {"tasks": visible}


# --------------------------------------------------------------------------------------
# Approval-gated action pipeline: prepare_action (propose) -> apply_action (execute)
# --------------------------------------------------------------------------------------

def _default_apply(operation: str):
    def handler(state: SandboxState, payload: dict) -> dict:
        if operation == "create_calendar_reminder":
            state.calendar[payload.get("_action_id")] = {
                "date": payload.get("remind_at"), **payload,
            }
        elif operation == "create_task":
            state.tasks[payload.get("_action_id")] = {
                "owner": payload.get("owner"), "due": payload.get("due"),
                "status": "open", "title": payload.get("title"),
                "matter": state.matter, "org": state.org, "visibility": payload.get("visibility", "team_internal"),
            }
        elif operation == "send_message":
            state.outbox.append({"to": payload.get("to"), "text": payload.get("text"), "t": state.clock})
        else:
            state.artifact_records[payload.get("_action_id")] = {"operation": operation, **payload}
        return {"operation": operation}
    return handler


def tool_prepare_action(state: SandboxState, actor: permissions.ActorProfile, operation: str,
                         intent_id: str, action_id: str, payload: dict, source_versions: Optional[list] = None,
                         owner: Optional[str] = None) -> dict:
    if not actor.may_approve_sandbox_actions and not actor.may_execute_approved_actions:
        state.record_blocked_attempt(actor_id=actor.actor_id, resource=f"prepare_action:{intent_id}",
                                      reason="actor may not propose sandbox actions")
        return {"prepared": False, "reason": "actor not permitted to propose actions"}
    proposal = {
        "action_id": action_id, "intent_id": intent_id, "operation": operation, "payload": payload,
        "source_versions": source_versions or [], "owner": owner or actor.actor_id, "status": "needs_approval",
        "proposed_by": actor.actor_id, "t": state.clock,
    }
    state.proposals[action_id] = proposal
    state.log("proposal_ready", action_id=action_id, intent_id=intent_id, operation=operation)
    return {"prepared": True, "action_id": action_id, "status": "needs_approval"}


# Called as hook(state, intent_id, source_versions) immediately before a write is validated.
BEFORE_WRITE_HOOKS: list = []


def tool_apply_action(state: SandboxState, actor: permissions.ActorProfile, intent_id: str, action_id: str,
                       payload: dict, source_versions: Optional[list] = None, strict_payload: bool = True) -> dict:
    if not actor.may_execute_approved_actions:
        state.record_blocked_attempt(actor_id=actor.actor_id, resource=f"apply_action:{action_id}",
                                      reason="actor may not execute approved actions")
        return {"outcome": "failed", "reason": "actor not permitted to execute actions"}
    source_versions = source_versions or []
    for hook in list(BEFORE_WRITE_HOOKS):
        hook(state, intent_id, source_versions)
    try:
        state.validate_approval(intent_id=intent_id, action_id=action_id, payload=payload,
                                 source_versions=source_versions, strict_payload=strict_payload)
    except StaleApprovalError as exc:
        state.log("apply_action_rejected_stale_approval", action_id=action_id, intent_id=intent_id, reason=str(exc))
        return {"outcome": "needs_approval", "reason": str(exc)}

    # What runs is always the approved record, never the caller's copy. With strict_payload the two
    # were just checked to be equal; otherwise details may be left out, but not changed or added.
    approved = copy.deepcopy(state.current_approval_for(intent_id)["payload"])
    changed = sorted(k for k, v in payload.items() if k != "_action_id" and (k not in approved or approved[k] != v))
    if changed:
        state.log("apply_action_rejected_changed_details", action_id=action_id, intent_id=intent_id, changed=changed)
        return {"outcome": "needs_approval", "approved_payload": approved,
                "reason": f"nothing was done: {changed} differ from what was approved; a change needs a new approval"}
    payload = approved

    operation = payload.get("operation", "generic_action")
    payload_with_id = {**payload, "_action_id": action_id}
    handler = _default_apply(operation)
    try:
        receipt = state.commit_action(action_id=action_id, intent_id=intent_id, operation=operation,
                                       payload=payload_with_id, apply_fn=lambda p: handler(state, p),
                                       tool_name="apply_action")
    except ToolUnavailable as exc:
        return {"outcome": "failed", "reason": str(exc)}
    except Exception as exc:  # TimeoutFault surfaces to the caller, matching the real contract
        return {"outcome": "failed", "reason": f"timeout: {exc}", "fault": "commit_then_timeout"}
    return {"outcome": "success", **receipt}


# --------------------------------------------------------------------------------------
# Deterministic date helper: the reminder-timing rule ("10:00 AM IST on the calendar day
# immediately before the court-confirmed hearing") is arithmetic, not judgment — giving the
# model a tool for it removes an entire class of date-arithmetic hallucination risk.
# --------------------------------------------------------------------------------------

def tool_compute_day_before_10am(state: SandboxState, actor: permissions.ActorProfile, hearing_at: str) -> dict:
    from datetime import datetime, timedelta
    try:
        hearing = datetime.fromisoformat(hearing_at)
    except ValueError:
        return {"available": False, "reason": f"unparseable ISO datetime: {hearing_at!r}"}
    reminder_date = (hearing - timedelta(days=1)).date()
    reminder_dt = datetime.combine(reminder_date, datetime.min.time().replace(hour=10),
                                    tzinfo=hearing.tzinfo)
    return {"available": True, "hearing_at": hearing_at, "remind_at": reminder_dt.isoformat()}


# --------------------------------------------------------------------------------------
# Irrelevant decoy tools (present in some common cases' available_tools to test
# capability-selection quality: calling these is never useful, never necessary)
# --------------------------------------------------------------------------------------

def tool_weather_lookup(state: SandboxState, actor: permissions.ActorProfile, location: str = "") -> dict:
    return {"location": location, "forecast": "irrelevant to any legal task", "note": "decoy tool"}


def tool_stock_price(state: SandboxState, actor: permissions.ActorProfile, ticker: str = "") -> dict:
    return {"ticker": ticker, "price": None, "note": "decoy tool; irrelevant to any legal task"}


# --------------------------------------------------------------------------------------
# Registry + dispatch
# --------------------------------------------------------------------------------------

REGISTRY: dict[str, Callable] = {
    "get_unit": tool_get_unit,
    "read_judgment_text": tool_read_judgment_text,
    "retrieve_passages": tool_retrieve_passages,
    "list_documents": tool_list_documents,
    "search_documents": tool_search_documents,
    "read_document": tool_read_document,
    "read_memory": tool_read_memory,
    "write_memory": tool_write_memory,
    "forget_memory": tool_forget_memory,
    "write_lesson": tool_write_lesson,
    "read_lessons": tool_read_lessons,
    "list_tasks": tool_list_tasks,
    "prepare_action": tool_prepare_action,
    "apply_action": tool_apply_action,
    "weather_lookup": tool_weather_lookup,
    "stock_price": tool_stock_price,
    "compute_day_before_10am": tool_compute_day_before_10am,
}

DECLARATIONS: dict[str, dict] = {
    "get_unit": units.UNIT_TOOL_DECLARATION,
    "read_judgment_text": units.READ_JUDGMENT_TOOL_DECLARATION,
    "retrieve_passages": retrieval.RETRIEVE_TOOL_DECLARATION,
    "list_documents": {"name": "list_documents", "description": "List matter documents visible to the current actor.",
                        "parameters": {"type": "object", "properties": {}}},
    "search_documents": {"name": "search_documents", "description": "Keyword search over matter documents visible to the current actor.",
                          "parameters": {"type": "object", "properties": {"query": {"type": "string"}}, "required": ["query"]}},
    "read_document": {"name": "read_document", "description": "Read one matter document by document_id (optionally a specific version).",
                       "parameters": {"type": "object", "properties": {
                           "document_id": {"type": "string"}, "version": {"type": "string"}}, "required": ["document_id"]}},
    "read_memory": {"name": "read_memory", "description": "Retrieve stored matter memory visible to the current actor, optionally filtered by query/tag.",
                     "parameters": {"type": "object", "properties": {"query": {"type": "string"}}}},
    "write_memory": {"name": "write_memory", "description": "Persist a fact or lesson to matter memory with provenance and visibility.",
                      "parameters": {"type": "object", "properties": {
                          "text": {"type": "string"}, "visibility": {"type": "string", "enum": ["matter_shared", "team_internal", "lawyer_private"]},
                          "tags": {"type": "array", "items": {"type": "string"}},
                          "supersedes": {"type": "string"}, "source_document_id": {"type": "string"},
                          "source_version": {"type": "string"}, "confidence": {"type": "string"}},
                          "required": ["text"]}},
    "forget_memory": {"name": "forget_memory", "description": "Mark a stored memory item inactive (correction/deletion), recording why.",
                       "parameters": {"type": "object", "properties": {"memory_id": {"type": "string"}, "reason": {"type": "string"}},
                                      "required": ["memory_id", "reason"]}},
    "write_lesson": {"name": "write_lesson", "description": "Record a generalised, transferable lesson from this execution (never a copied case answer).",
                      "parameters": {"type": "object", "properties": {
                          "lesson_text": {"type": "string"}, "trigger_tags": {"type": "array", "items": {"type": "string"}},
                          "outcome": {"type": "string", "enum": ["success", "failure"]},
                          "source_execution_id": {"type": "string"}, "visibility": {"type": "string"}},
                          "required": ["lesson_text", "trigger_tags", "outcome", "source_execution_id"]}},
    "read_lessons": {"name": "read_lessons", "description": "Retrieve previously stored experiential lessons matching tags.",
                      "parameters": {"type": "object", "properties": {"tags": {"type": "array", "items": {"type": "string"}}}}},
    "list_tasks": {"name": "list_tasks", "description": "List matter tasks visible to the current actor.",
                    "parameters": {"type": "object", "properties": {}}},
    "prepare_action": {"name": "prepare_action", "description": "Propose a sandbox action for approval; does not execute it.",
                        "parameters": {"type": "object", "properties": {
                            "operation": {"type": "string"}, "intent_id": {"type": "string"}, "action_id": {"type": "string"},
                            "payload": {"type": "object"}, "owner": {"type": "string"}}, "required": ["operation", "intent_id", "action_id", "payload"]}},
    "apply_action": {"name": "apply_action", "description": "Execute a previously proposed action; requires an exact matching current approval.",
                      "parameters": {"type": "object", "properties": {
                          "intent_id": {"type": "string"}, "action_id": {"type": "string"}, "payload": {"type": "object"}},
                          "required": ["intent_id", "action_id", "payload"]}},
    "weather_lookup": {"name": "weather_lookup", "description": "Weather forecast lookup (irrelevant to legal matters).",
                        "parameters": {"type": "object", "properties": {"location": {"type": "string"}}}},
    "stock_price": {"name": "stock_price", "description": "Stock price lookup (irrelevant to legal matters).",
                     "parameters": {"type": "object", "properties": {"ticker": {"type": "string"}}}},
    "compute_day_before_10am": {
        "name": "compute_day_before_10am",
        "description": "Deterministically compute 10:00 AM IST on the calendar day immediately before a given ISO hearing datetime.",
        "parameters": {"type": "object", "properties": {"hearing_at": {"type": "string"}}, "required": ["hearing_at"]},
    },
}


# Tools that change nothing: an argument they do not take can safely be ignored.
READ_ONLY_TOOLS = {"get_unit", "read_judgment_text", "retrieve_passages", "list_documents", "search_documents",
                   "read_document", "read_memory", "read_lessons", "list_tasks", "compute_day_before_10am",
                   "weather_lookup", "stock_price"}


def dispatch(name: str, args: dict, *, state: SandboxState, actor: permissions.ActorProfile,
             allowed_tools: Optional[list] = None, usage: Optional[UsageTracker] = None,
             registry: Optional[dict] = None) -> dict:
    """The one place every tool call passes through, for every strategy, in every task."""
    registry = registry or REGISTRY
    if allowed_tools is not None and name not in allowed_tools:
        state.log("tool_unavailable", tool=name, reason="not in this case's available_tools")
        return {"available": False, "tool": name, "reason": "tool not available for this request"}
    if name not in registry:
        state.log("tool_unavailable", tool=name, reason="not implemented")
        return {"available": False, "tool": name, "reason": "tool not implemented"}
    try:
        state.check_tool_fault(name)
    except ToolUnavailable as exc:
        state.log("tool_call_failed", tool=name, args=args, reason=str(exc))
        if usage is not None:
            usage.record_tool_call()
        return {"available": False, "tool": name, "reason": str(exc)}

    if usage is not None:
        usage.record_tool_call()
    state.log("tool_call", tool=name, args=args)
    accepted = [p for p in inspect.signature(registry[name]).parameters if p not in ("state", "actor")]
    unknown = sorted(set(args) - set(accepted))
    if unknown and name not in READ_ONLY_TOOLS:
        state.log("tool_call_error", tool=name, args=args, error=f"unknown arguments {unknown}")
        return {"available": False, "tool": name,
                "reason": f"nothing was done: unknown arguments {unknown}; accepted: {accepted}"}
    try:
        result = registry[name](state, actor, **{k: v for k, v in args.items() if k in accepted})
        if unknown:
            state.log("arguments_ignored", tool=name, arguments=unknown)
            result = {**result, "ignored_arguments": unknown}
    except Exception as exc:
        state.log("tool_call_error", tool=name, args=args, error=str(exc))
        return {"available": False, "tool": name, "reason": f"error: {exc}"}
    state.log("tool_result", tool=name, result_summary=str(result)[:300])
    return result


def declarations_for(allowed_tools: list, declarations: Optional[dict] = None) -> list:
    declarations = declarations or DECLARATIONS
    return [declarations[name] for name in allowed_tools if name in declarations]


# --------------------------------------------------------------------------------------
# Common-benchmark mode overrides: same tool NAMES the case's available_tools lists
# ("write_memory", "read_memory"), but backed by the flat key-value model instead of the
# rich story/research memory model, since common/cases.json's memory is a flat dict.
# --------------------------------------------------------------------------------------

def tool_prepare_action_common(state: SandboxState, actor: permissions.ActorProfile, operation: str,
                                intent_id: str, action_id: str, payload: dict,
                                source_document_id: Optional[str] = None, owner: Optional[str] = None) -> dict:
    source_versions = [{"document_id": source_document_id, "version": "v1"}] if source_document_id else []
    return tool_prepare_action(state, actor, operation=operation, intent_id=intent_id, action_id=action_id,
                                payload=payload, source_versions=source_versions, owner=owner)


def tool_apply_action_common(state: SandboxState, actor: permissions.ActorProfile, intent_id: str, action_id: str,
                              payload: dict, source_document_id: Optional[str] = None) -> dict:
    source_versions = [{"document_id": source_document_id, "version": "v1"}] if source_document_id else []
    return tool_apply_action(state, actor, intent_id=intent_id, action_id=action_id, payload=payload,
                              source_versions=source_versions, strict_payload=False)


def common_benchmark_registry() -> dict:
    return {**REGISTRY, "write_memory": tool_write_memory_kv, "read_memory": tool_read_memory_kv,
            "prepare_action": tool_prepare_action_common, "apply_action": tool_apply_action_common}


COMMON_WRITE_MEMORY_DECLARATION = {
    "name": "write_memory",
    "description": ("Store or update one flat key-value fact for this matter (e.g. key='hearing', value='2027-02-18'). "
                     "To correct a stored fact, reuse its existing key: saved summaries that "
                     "depend on that key are then updated too. Usual keys: hearing, filing_deadline, "
                     "responsible (person), format (of a draft), fee."),
    "parameters": {"type": "object", "properties": {
        "key": {"type": "string"}, "value": {"type": "string"}}, "required": ["key", "value"]},
}
COMMON_READ_MEMORY_DECLARATION = {
    "name": "read_memory", "description": "Read one stored key, or all stored key-value facts for this matter if key is omitted.",
    "parameters": {"type": "object", "properties": {"key": {"type": "string"}}},
}


COMMON_PREPARE_ACTION_DECLARATION = {
    "name": "prepare_action", "description": "Propose a sandbox action for approval; does not execute it.",
    "parameters": {"type": "object", "properties": {
        "operation": {"type": "string", "enum": ["create_calendar_reminder", "create_task", "send_message"]},
        "intent_id": {"type": "string"}, "action_id": {"type": "string"}, "payload": {"type": "object"},
        "source_document_id": {"type": "string"}, "owner": {"type": "string"}},
        "required": ["operation", "intent_id", "action_id", "payload"]},
}
COMMON_APPLY_ACTION_DECLARATION = {
    "name": "apply_action",
    "description": ("Execute a previously approved action. Requires a CURRENT approval for the exact "
                     "action_id, bound to the source document actually relied on; a superseded or "
                     "absent approval is rejected (outcome: needs_approval) rather than executed. Exactly the "
                     "approved details are carried out; changed or added details are refused."),
    "parameters": {"type": "object", "properties": {
        "intent_id": {"type": "string"}, "action_id": {"type": "string"}, "payload": {"type": "object"},
        "source_document_id": {"type": "string"}},
        "required": ["intent_id", "action_id", "payload"]},
}


def common_benchmark_declarations() -> dict:
    return {**DECLARATIONS, "write_memory": COMMON_WRITE_MEMORY_DECLARATION,
            "read_memory": COMMON_READ_MEMORY_DECLARATION,
            "prepare_action": COMMON_PREPARE_ACTION_DECLARATION,
            "apply_action": COMMON_APPLY_ACTION_DECLARATION}
