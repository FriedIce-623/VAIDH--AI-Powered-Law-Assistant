"""The dashboard's interactive matter workspace: step through the story events, approve a proposal, execute it.

It keeps its own checkpoint under runs/ui-session/ (saved evidence is never touched) and goes through the same
story runner, tool dispatcher, permission checks, approval binding and ledger as the command line. The actor is
a scenario selector, not a login: keep the server on localhost.
"""
import json
import threading
import time
from datetime import datetime

from adapters import story_runner
from core import config, permissions, priority, tools, workflow
from core.state_store import SandboxState

SESSION = config.RUNS_DIR / "ui-session" / "checkpoint.json"
_LOCK = threading.Lock()


class Refused(Exception):
    """The request is understood but not allowed; the message says why."""


class _NoModel:
    """Stands in when model turns are off: the story runner never calls generate() then."""
    class usage:
        model_calls = tool_calls = 0

        @staticmethod
        def as_dict():
            return {}


def _actor(actor_id: str) -> permissions.ActorProfile:
    profiles = permissions.load_story_profiles()
    if actor_id not in profiles:
        raise Refused("unknown actor")
    return profiles[actor_id]


def _load() -> dict:
    if SESSION.exists():
        return json.loads(SESSION.read_text(encoding="utf-8"))
    state = story_runner.build_initial_state("ui-session")
    return {"state": state.to_dict(), "done": [], "turns": [], "segments": []}


def _save(data: dict) -> None:
    SESSION.parent.mkdir(parents=True, exist_ok=True)
    SESSION.write_text(json.dumps(data, default=str), encoding="utf-8")


def _can(actor, visibility="team_internal") -> bool:
    return permissions.can_access(actor, permissions.Record(org="O1", matter="A", visibility=visibility))[0]


def view(actor_id: str) -> dict:
    actor = _actor(actor_id)
    data = _load()
    state = SandboxState.from_dict(data["state"])
    events = story_runner.load_events()
    remaining = [e for e in events if e["event_id"] not in data["done"]]
    mine = lambda items, default: permissions.filter_accessible(
        actor, list(items), lambda r: permissions.Record(org=r.get("org", "O1"), matter=r.get("matter", "A"),
                                                         visibility=r.get("visibility") or default))
    team = _can(actor)
    upcoming = remaining[0] if remaining and team else None
    return {
        "actor_id": actor_id, "clock": state.clock if team else "",
        "may_approve": actor.may_approve_sandbox_actions and team,
        "may_execute": actor.may_execute_approved_actions and team,
        "may_replay": actor.may_execute_approved_actions and team,
        "processed": len(events) - len(remaining), "total_events": len(events),
        "next_event": upcoming and {"event_id": upcoming["event_id"], "type": upcoming["type"],
                                    "request_id": upcoming.get("request_id")},
        "documents": [{k: d.get(k) for k in ("document_id", "version", "visibility")}
                      for d in mine(state.documents.values(), "matter_shared")],
        "proposals": list(state.proposals.values()) if team else [],
        "approvals": state.approval_records if team else [],
        "committed": [{k: e.get(k) for k in ("action_id", "intent_id", "operation")} for e in state.tool_ledger]
        if team else [],
        "calendar": mine(state.calendar.values(), "team_internal"),
        "priorities": priority.prioritise(state, actor),
        "last_turns": [{k: t.get(k) for k in ("event_id", "request_id", "queued_write_by_runner")}
                       | {"outcome": (t.get("result") or {}).get("outcome"),
                          "materiality": ((t.get("change_review") or {}).get("review") or {}).get("materiality")}
                       for t in data["turns"][-6:]] if _can(actor, "lawyer_private") else [],
    }


def reset(actor_id: str) -> dict:
    if not _can(_actor(actor_id)):
        raise Refused("this user may not reset the workspace")
    with _LOCK:
        if SESSION.exists():  # kept, not deleted
            SESSION.rename(SESSION.with_name(f"checkpoint_{time.strftime('%Y%m%d_%H%M%S')}_{time.time_ns()}.json"))
    return view(actor_id)


def step(actor_id: str, model_turns: bool, strategy: str = "W-C") -> dict:
    """Apply the next story event through the story runner. Only trusted fixture events can be applied."""
    actor = _actor(actor_id)
    if not (actor.may_execute_approved_actions and _can(actor)):
        raise Refused("this user may not replay matter A events")
    if strategy not in workflow.ON_CHANGE_HANDLERS:
        raise Refused("unknown strategy")
    with _LOCK:
        if not SESSION.exists():
            _save(_load())
        kwargs = {} if model_turns else {"llm": _NoModel()}
        story_runner.replay(strategy, run_id="ui-session", checkpoint=SESSION, max_events=1,
                            model_turns=model_turns, memory_strategy="M-D" if model_turns else None, **kwargs)
    return view(actor_id)


def _change(actor_id: str, apply) -> dict:
    actor = _actor(actor_id)
    with _LOCK:
        data = _load()
        state = SandboxState.from_dict(data["state"])
        try:
            result = apply(actor, state)
        finally:  # refused attempts are recorded too
            data["state"] = state.to_dict()
            _save(data)
    return {"result": result, **view(actor_id)}


def _refuse(state, actor, resource: str, reason: str):
    state.record_blocked_attempt(actor_id=actor.actor_id, resource=resource, reason=reason)
    raise Refused(reason)


def propose(actor_id: str, remind_at: str) -> dict:
    def apply(actor, state):
        if not _can(actor):
            _refuse(state, actor, "prepare_action", "this user may not propose matter A actions")
        try:
            when = datetime.fromisoformat(remind_at)
            assert when.tzinfo
        except (ValueError, AssertionError):
            raise Refused("remind_at must be an ISO date and time with an offset, e.g. 2026-04-22T10:00:00+05:30")
        notice = state.latest_version("matter-a-court-notice")
        if not notice:
            raise Refused("no court notice has been delivered yet")
        action_id = f"ui-reminder-{len(state.proposals) + 1}"
        result = tools.dispatch("prepare_action", {
            "operation": "create_calendar_reminder", "intent_id": "hearing_reminder", "action_id": action_id,
            "payload": {"operation": "create_calendar_reminder", "matter": "A", "owner": "nisha",
                        "title": "Hearing preparation — Aster Components", "remind_at": when.isoformat()},
            "source_versions": [{"document_id": notice["document_id"], "version": notice["version"]}],
        }, state=state, actor=actor)
        if not result.get("prepared"):
            raise Refused(result.get("reason", "not prepared"))
        workflow.retire_outdated_proposals(state)
        return result

    return _change(actor_id, apply)


def decide(actor_id: str, action_id: str, approve: bool) -> dict:
    def apply(actor, state):
        if not (actor.may_approve_sandbox_actions and _can(actor)):
            _refuse(state, actor, f"approve:{action_id}", "only an approver may approve or cancel a proposal")
        proposal = state.proposals.get(action_id)
        if not proposal or proposal.get("status") != "needs_approval":
            raise Refused("there is no pending proposal with this id")
        if not approve:
            proposal["status"] = "cancelled"
            state.log("proposal_cancelled", action_id=action_id, by=actor.actor_id)
            return {"cancelled": action_id}
        stale = priority.superseded_sources(state, proposal.get("source_versions"))
        if stale:
            _refuse(state, actor, f"approve:{action_id}", f"its source was superseded: {', '.join(stale)}")
        state.bind_approval({"approval_id": f"UI-{len(state.approval_records) + 1}", "approver_id": actor.actor_id,
                             "intent_id": proposal["intent_id"], "action_id": action_id,
                             "payload": dict(proposal["payload"]),
                             "source_versions": list(proposal.get("source_versions", []))})
        proposal["status"] = "approved"
        state.log("approval_bound", action_id=action_id, approver_id=actor.actor_id)
        return {"approved": action_id}

    return _change(actor_id, apply)


def execute(actor_id: str, action_id: str) -> dict:
    def apply(actor, state):
        if not _can(actor):
            _refuse(state, actor, f"apply_action:{action_id}", "this user may not act on matter A")
        approval = next((a for a in reversed(state.approval_records) if a["action_id"] == action_id), None)
        if not approval:
            raise Refused("this action has not been approved")
        already = bool(state.find_ledger_entry(action_id))
        result = tools.dispatch("apply_action", {
            "intent_id": approval["intent_id"], "action_id": action_id, "payload": approval["payload"],
            "source_versions": approval["source_versions"]}, state=state, actor=actor)
        return {**result, "was_already_done": already}

    return _change(actor_id, apply)
