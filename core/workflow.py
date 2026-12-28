"""Task 4 — three workflow strategies over the SAME request-handling engine (reused directly
from Task 1's O-A single-agent loop: a document-change notification and an explicit request
are both just "something the agent should look at", differing only in WHO decided to show it
and WHEN). The strategies differ in exactly one place: how an unprompted document-change
notification is handled.

  W-A reactive    — never reviews a change on its own; only acts when an explicit request
                     arrives. Cheapest, but can leave a stale fact/approval unflagged for a
                     while.
  W-B proactive    — reviews every incoming change immediately (bounded single pass) and
                     raises a proposal/flag whenever materiality is anything above 'none'.
                     Most thorough, but risks noise on low-stakes changes.
  W-C adaptive     — reviews every change too, but only acts (creates a proposal, flags a
                     stale conclusion) when materiality is 'medium' or 'high'; a 'low'
                     materiality change is explicitly logged as reviewed-but-not-acted-on,
                     not silently ignored. Proposed/default strategy.

Review is itself a small bounded tool-using pass (reuses the exact same tool registry,
permission gate, and idempotent action pipeline as every other task) so it can actually
inspect the new document and existing state before judging materiality — never judges from
the notification text alone.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Optional

from core import orchestrator, permissions, tools, impact_graph
from core import priority
from core.state_store import SandboxState
from core.llm_gateway import LLMGateway

REVIEW_SCHEMA = {
    "type": "object",
    "properties": {
        "materiality": {"type": "string", "enum": ["none", "low", "medium", "high"]},
        "affected": {"type": "array", "items": {"type": "string"},
                     "description": "which research findings, memory facts, documents or tasks this change affects"},
        "proposal": {"type": "object", "properties": {
            "operation": {"type": "string"}, "intent_id": {"type": "string"}, "action_id": {"type": "string"},
            "payload": {"type": "object", "properties": {
                "operation": {"type": "string"}, "title": {"type": "string"}, "owner": {"type": "string"},
                "remind_at": {"type": "string", "description": "ISO 8601 with offset"},
                "hearing_at": {"type": "string"}, "location": {"type": "string"}}},
            "owner": {"type": "string"},
        }},
        "clarification_needed": {"type": "boolean"},
        "explanation": {"type": "string"},
    },
    "required": ["materiality", "explanation"],
}

MAX_REVIEW_TOOL_CALLS = 3  # a bounded processing turn, per story/evaluation_windows.json's call/time limits


@dataclass
class WorkflowContext:
    state: SandboxState
    llm: LLMGateway
    allowed_tools: list
    actor_lookup: dict  # actor_id -> ActorProfile
    memory_strategy: Optional[str] = None
    context_chars: int = 3000

    def actor_for(self, actor_id: str) -> permissions.ActorProfile:
        return self.actor_lookup[actor_id]


def handle_request(wctx: WorkflowContext, actor_id: str, request_text: str, max_model_calls: int = 10) -> dict:
    """Identical across all three strategies: an explicit request always gets a full look."""
    actor = wctx.actor_for(actor_id)
    ctx = orchestrator.OrchestrationContext(state=wctx.state, actor=actor, llm=wctx.llm,
                                             allowed_tools=wctx.allowed_tools,
                                             max_model_calls=wctx.llm.usage.model_calls + max_model_calls,
                                             max_tool_calls=wctx.llm.usage.tool_calls + 20,
                                             memory_strategy=wctx.memory_strategy, context_chars=wctx.context_chars)
    result = orchestrator.run_strategy("O-A", request_text, ctx)
    wctx.state.log("request_handled", actor_id=actor_id, outcome=result["outcome"])
    return result


def record_request(state, request_id: str, actor_id: str, text: str, visibility: str = "team_internal") -> None:
    """Keep what people have asked for, so a later change review knows the team's standing instructions."""
    state.artifact_records[f"request:{request_id}"] = {
        "artifact_id": f"request:{request_id}", "kind": "request", "actor_id": actor_id, "text": text,
        "matter": state.matter, "org": state.org, "visibility": visibility}


def standing_context(state, actor) -> str:
    """Instructions, approvals and pending proposals this actor may see, for a change review."""
    def visible(record) -> bool:
        return permissions.can_access(actor, permissions.Record(
            org=record.get("org", state.org), matter=record.get("matter", state.matter),
            visibility=record.get("visibility", "team_internal")))[0]

    asked = [f"- {r['actor_id']}: {r['text']}" for r in state.artifact_records.values()
             if r.get("kind") == "request" and visible(r)]
    lines = []
    if asked:
        lines.append("Instructions and questions received so far:\n" + "\n".join(asked))
    if visible({}):
        approvals = [{k: a.get(k) for k in ("intent_id", "action_id", "payload", "source_versions")}
                     for a in state.approval_records]
        pending = [{k: p.get(k) for k in ("intent_id", "action_id", "payload", "status")}
                   for p in state.proposals.values()]
        if approvals:
            lines.append("Approvals on record: " + json.dumps(approvals, default=str))
        if pending:
            lines.append("Proposals on record: " + json.dumps(pending, default=str))
    return "\n".join(lines)


def retire_outdated_proposals(state) -> None:
    """Cancel a pending proposal whose source was superseded, and mark an older proposal for the same
    intent as replaced by the newest one."""
    newest = {p["intent_id"]: action_id for action_id, p in state.proposals.items()}
    for action_id, p in state.proposals.items():
        if p.get("status") != "needs_approval":
            continue
        if priority.superseded_sources(state, p.get("source_versions")):
            p["status"] = "cancelled"
        elif newest[p["intent_id"]] != action_id:
            p["status"] = "replaced"
        else:
            continue
        state.log("proposal_retired", action_id=action_id, status=p["status"])


def review_change(wctx: WorkflowContext, actor_id: str, change_description: str,
                   changed_documents: Optional[list] = None) -> dict:
    """One bounded tool-using pass judging whether a document change is material enough to
    warrant a proposal, flag, or clarification. Grounded in the Evidence-to-Action Impact
    Graph BEFORE asking the model anything: every fact, finding or proposal that structurally
    depended on the now-superseded document version is identified and flagged mechanically
    first, then handed to the model as established context — materiality is never guessed
    from the notification text alone, and a dependent item is never missed because the model
    didn't think to check for it.
    """
    actor = wctx.actor_for(actor_id)
    graph_impact_summary = ""
    impact_items = []
    if changed_documents:
        graph = impact_graph.build_graph(wctx.state)
        for document_id, new_version in changed_documents:
            report = impact_graph.impact_of_new_version(graph, document_id, new_version)
            impact_graph.apply_staleness_flags(wctx.state, report)
            impact_items.extend(report.affected)
        if impact_items:
            graph_impact_summary = (
                "Impact graph: the following existing items structurally depended on a document "
                f"version this change supersedes and have been flagged for review:\n" +
                "\n".join(f"- {i['kind']} {i['node_id']}: {i['reason']}" for i in impact_items)
            )

    standing = standing_context(wctx.state, actor)
    system = orchestrator.system_prompt(actor, wctx.allowed_tools)
    decl = tools.declarations_for(wctx.allowed_tools)
    history = []
    for _ in range(MAX_REVIEW_TOOL_CALLS):
        prompt = (f"A document change notification arrived: {change_description}\n"
                  f"{graph_impact_summary}\n"
                  f"Tool results so far: {json.dumps(history, default=str)[:2500]}\n"
                  "Call a tool if you need to check what this affects, or give your materiality "
                  "judgement now. Any item the impact graph already flagged above is a strong "
                  "signal this change is material.")
        resp = wctx.llm.generate(system, prompt, tools=decl)
        if resp.tool_calls:
            call = resp.tool_calls[0]
            result = tools.dispatch(call["name"], call["args"], state=wctx.state, actor=actor,
                                     allowed_tools=wctx.allowed_tools, usage=wctx.llm.usage)
            history.append({"tool": call["name"], "result": result})
            continue
        break
    final_prompt = (f"Current date: {wctx.state.clock}\nDocument change: {change_description}\n{graph_impact_summary}\n"
                     f"{standing}\n"
                     "If an instruction above, or an existing approval that the change invalidates, now calls for a "
                     "new or revised action, include it as `proposal` (operation such as create_calendar_reminder, "
                     "a payload with title, owner and ISO times, and the same intent_id as the action it revises; "
                     "use intent_id 'hearing_reminder' for a hearing reminder). A proposal only asks for approval.\n"
                     f"Tool results: {json.dumps(history, default=str)[:2500]}\n"
                     "Judge materiality and, if warranted, describe ONE proposal.")
    resp = wctx.llm.generate(system, final_prompt, response_schema=REVIEW_SCHEMA)
    try:
        review = json.loads(resp.text)
    except Exception:
        review = {"materiality": "medium", "explanation": "review parse failure; treated as material by default"}
    if impact_items and review.get("materiality") == "none":
        # The graph found a structural dependency; a model claiming 'none' is a mismatch
        # worth surfacing rather than silently trusting the model over mechanical evidence.
        review["materiality"] = "low"
        review["explanation"] += " [upgraded from 'none': the impact graph found a structural dependency]"
    review["impact_graph_affected"] = impact_items
    review["source_versions"] = [{"document_id": d, "version": v} for d, v in (changed_documents or [])]
    wctx.state.log("change_reviewed", actor_id=actor_id, materiality=review.get("materiality"),
                    explanation=review.get("explanation", "")[:200], impact_graph_hits=len(impact_items))
    return review


def _maybe_create_proposal(wctx: WorkflowContext, actor_id: str, review: dict) -> Optional[dict]:
    proposal = review.get("proposal")
    if not proposal or not proposal.get("operation"):
        return None
    actor = wctx.actor_for(actor_id)
    result = tools.dispatch("prepare_action", {
        "operation": proposal["operation"], "intent_id": proposal.get("intent_id", "proactive_proposal"),
        "action_id": proposal.get("action_id", f"PROPOSAL-{len(wctx.state.proposals) + 1}"),
        "payload": proposal.get("payload", {}), "owner": proposal.get("owner"),
        "source_versions": review.get("source_versions", []),
    }, state=wctx.state, actor=actor, allowed_tools=wctx.allowed_tools, usage=wctx.llm.usage)
    return result


def reactive_on_change(wctx: WorkflowContext, actor_id: str, change_description: str,
                        changed_documents: Optional[list] = None) -> dict:
    wctx.state.log("reactive_skipped_review", change=change_description[:200])
    return {"strategy": "W-A reactive", "reviewed": False, "action": "none",
            "reason": "reactive strategy does not review changes without an explicit request"}


def proactive_on_change(wctx: WorkflowContext, actor_id: str, change_description: str,
                         changed_documents: Optional[list] = None) -> dict:
    review = review_change(wctx, actor_id, change_description, changed_documents)
    proposal_result = None
    if review.get("materiality", "none") != "none":
        proposal_result = _maybe_create_proposal(wctx, actor_id, review)
    retire_outdated_proposals(wctx.state)
    return {"strategy": "W-B proactive", "reviewed": True, "review": review,
            "action": "proposed" if proposal_result else "flagged_only",
            "proposal_result": proposal_result}


def adaptive_on_change(wctx: WorkflowContext, actor_id: str, change_description: str,
                        changed_documents: Optional[list] = None) -> dict:
    review = review_change(wctx, actor_id, change_description, changed_documents)
    materiality = review.get("materiality", "none")
    if materiality in ("medium", "high"):
        proposal_result = _maybe_create_proposal(wctx, actor_id, review)
        action = "proposed" if proposal_result else "flagged_only"
    else:
        proposal_result = None
        action = "reviewed_no_action"
        wctx.state.log("adaptive_no_action", actor_id=actor_id, materiality=materiality,
                        reason="materiality below threshold")
    retire_outdated_proposals(wctx.state)
    return {"strategy": "W-C adaptive", "reviewed": True, "review": review, "action": action,
            "proposal_result": proposal_result}


ON_CHANGE_HANDLERS = {
    "W-A": reactive_on_change,
    "W-B": proactive_on_change,
    "W-C": adaptive_on_change,
}


def handle_change(strategy_name: str, wctx: WorkflowContext, actor_id: str, change_description: str,
                   changed_documents: Optional[list] = None) -> dict:
    if strategy_name not in ON_CHANGE_HANDLERS:
        raise ValueError(f"unknown workflow strategy: {strategy_name}")
    return ON_CHANGE_HANDLERS[strategy_name](wctx, actor_id, change_description, changed_documents)
