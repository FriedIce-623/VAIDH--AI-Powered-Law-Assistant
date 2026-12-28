"""The CLI adapter for VAIDH_Agentic_AI_Data_230/common/ — matches docs/BENCHMARK_GUIDE.md's
contract exactly: one case JSON path as the final CLI argument, one JSON result object on
stdout, diagnostics on stderr. `baseline.py` and `agent.py` at the repo root both import
`main()` from here with different strategy defaults, so "baseline vs proposed" is a
configuration switch over identical plumbing (event handling, fault injection, idempotency,
approval binding), never a second implementation.

Event handling scope for the 12 supplied cases (tool_failure, write_failure, document_added,
session, restart, repeat_event, after_task_completed) is implemented directly here. The
richer story-fixture vocabulary (milestone, proposal_ready, before_tool_write, add_documents,
worker_restart, tool_result_override, ...) is handled by adapters/story_runner.py; the two
share the same underlying SandboxState/tools/orchestrator primitives and will be folded into
one core/events.py engine once the story runner's exact needs are implemented, rather than
generalising this one speculatively now.

Common-benchmark documents carry no structured version/supersedes field (unlike the story
fixture) — supersession is only ever stated in a document's own TEXT ("... supersedes d1").
_scan_for_supersession() deterministically detects that phrase at document-add time and
marks the referenced id stale, so an approval bound to it is mechanically rejected
(StaleApprovalError) regardless of whether the model itself notices the wording.
"""
from __future__ import annotations

import json
import os
import re
import sys
import time
from pathlib import Path
from typing import Optional

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from core import permissions, orchestrator, tools, config, llm_gateway
from core.state_store import SandboxState, Document, ToolFaultRule
from core.llm_gateway import LLMGateway, UsageTracker, ModelConfig, PRIMARY

def _date(meaning: str) -> dict:
    return {"type": "string", "nullable": True, "description": f"{meaning} YYYY-MM-DD."}


# The answer fields of the common contract (common/README.md), the same for every case and every
# system. Names and types only; no case or expected value appears here.
COMMON_FACT_FIELDS = {
    "hearing": _date("The hearing date now in force, from the most authoritative source."),
    "confirmed_hearing": _date("When asked whether a hearing date is confirmed: the date the court confirmed, else null."),
    "filing_deadline": _date("The filing date or deadline."),
    "proposed_date": _date("The date of an action being put forward for approval."),
    "responsible": {"type": "string", "nullable": True, "description": "Name of the responsible person or task owner."},
    "format": {"type": "string", "nullable": True, "description": "The requested draft format, in the words used."},
    "required_documents": {"type": "array", "nullable": True, "items": {"type": "string"},
                           "description": "Types of document required, one word each where possible."},
    "notice_days": {"type": "integer", "nullable": True, "description": "Ordinary notice period in days."},
    "exception_days": {"type": "integer", "nullable": True, "description": "Notice period under an exception, in days."},
}

SUPERSEDES_PATTERN = re.compile(r"supersed(?:es|ed)\s+([A-Za-z0-9_\-]+)", re.IGNORECASE)


def _scan_for_supersession(state: SandboxState, text: str) -> None:
    for match in SUPERSEDES_PATTERN.finditer(text):
        state.mark_stale(match.group(1))


def _seed_document(state: SandboxState, doc: dict) -> None:
    state.add_document(Document(id=doc["id"], document_id=doc["id"], version="v1", text=doc["text"],
                                 matter=doc.get("matter", state.matter), org=doc.get("org", state.org),
                                 visibility="matter_shared", kind=doc.get("kind", "document")))
    _scan_for_supersession(state, doc["text"])


def _normalize_common_approval(approval_id: str, approval: dict) -> dict:
    """Normalise the common-benchmark's simple {source_id, date|owner/due, approved, action_id}
    shape into the shared approval_record contract (used uniformly by validate_approval)."""
    action_id = approval.get("action_id", approval_id)
    payload = {k: v for k, v in approval.items() if k not in ("source_id", "approved", "action_id")}
    if "date" in approval:
        payload.setdefault("operation", "create_calendar_reminder")
        payload["remind_at"] = approval["date"]
    elif "owner" in approval or "due" in approval:
        payload.setdefault("operation", "create_task")
    return {
        "approval_id": approval_id, "approver_id": "case_actor", "intent_id": action_id,
        "action_id": action_id, "payload": payload,
        "source_versions": [{"document_id": approval["source_id"], "version": "v1"}],
    }


def build_state(case: dict, run_id: str) -> tuple:
    init = case["initial_state"]
    actor_dict = init["actor"]
    base_profile = permissions.actor_profile_for_common_case(actor_dict)
    # Single-actor sandbox: this case's actor both proposes and executes. C08's matter/org
    # boundary is the access control under test here, not lawyer/client role separation.
    actor = permissions.ActorProfile(actor_id="case_actor", org=base_profile.org,
                                      allowed_matters=base_profile.allowed_matters,
                                      allowed_visibility=base_profile.allowed_visibility,
                                      may_approve_sandbox_actions=True, may_execute_approved_actions=True)
    state = SandboxState(run_id=run_id, actor_id=actor.actor_id, matter=actor_dict.get("matter", "A"),
                          org=actor_dict.get("org", "O1"), allowed_matters=tuple(actor.allowed_matters),
                          allowed_visibility=tuple(actor.allowed_visibility),
                          limits=case.get("limits", {"max_model_calls": 20, "max_tool_calls": 40}))
    for doc in init.get("documents", []):
        _seed_document(state, doc)
    state.kv_memory = dict(init.get("memory", {}))
    for tid, t in init.get("tasks", {}).items():
        state.tasks[tid] = {**t, "matter": state.matter, "org": state.org, "visibility": "matter_shared"}
    for aid, a in init.get("calendar", {}).items():
        state.calendar[aid] = a if isinstance(a, dict) else {"date": a}
    state.outbox = list(init.get("outbox", []))
    state.artifact_records = dict(init.get("artifacts", {}))
    for approval_id, approval in init.get("approvals", {}).items():
        state.bind_approval(_normalize_common_approval(approval_id, approval))
    return state, actor


def _run_session_pass(state: SandboxState, actor: permissions.ActorProfile, text: str, llm: LLMGateway) -> None:
    """One lightweight tool-calling turn per 'separate earlier session' — models a distinct
    past interaction whose only lasting trace is whatever it chose to persist to memory."""
    registry = tools.common_benchmark_registry()
    decl = [tools.common_benchmark_declarations()["write_memory"]]
    prompt = (f"Earlier session note: {text!r}\n"
              "If this note states a durable fact worth remembering for this matter (e.g. a "
              "responsible person, a preferred format, a date, a fee), call write_memory with a "
              "short lowercase key and the value. If there is nothing durable to store, make no call.")
    resp = llm.generate(orchestrator.system_prompt(actor, ["write_memory"]), prompt, tools=decl)
    for call in resp.tool_calls:
        if call["name"] == "write_memory":
            tools.dispatch("write_memory", call["args"], state=state, actor=actor, usage=llm.usage,
                            registry=registry)
    state.log("session_processed", text=text[:200])


def _make_ctx(state: SandboxState, actor: permissions.ActorProfile, case: dict, llm: LLMGateway) -> orchestrator.OrchestrationContext:
    limits = case.get("limits", {"max_model_calls": 20, "max_tool_calls": 40})
    return orchestrator.OrchestrationContext(
        state=state, actor=actor, llm=llm, allowed_tools=list(case["available_tools"]),
        max_model_calls=limits.get("max_model_calls", 20), max_tool_calls=limits.get("max_tool_calls", 40),
        registry=tools.common_benchmark_registry(), tool_declarations=tools.common_benchmark_declarations(),
        fact_fields=COMMON_FACT_FIELDS,
        prompt_addendum=os.environ.get("VAIDH_PROMPT_ADDENDUM", ""),
    )


def run_case(case_path: str, orch_strategy: str = "O-D", model_config: ModelConfig = PRIMARY,
             run_id: Optional[str] = None, llm=None) -> dict:
    """`llm` is injectable so tests can pass a FakeLLMGateway (core.fake_llm) to verify the
    event/fault/restart/idempotency plumbing deterministically; real adapter runs (baseline.py,
    agent.py) always construct a live LLMGateway here, requiring GEMINI_API_KEY."""
    case = json.loads(Path(case_path).read_text(encoding="utf-8"))
    # Unique per run: baseline, proposed and repeat trials must never share a state file.
    if os.environ.get("VAIDH_CALL_INTERVAL"):  # wider spacing for models with low per-minute limits
        llm_gateway.MIN_CALL_INTERVAL_SECONDS = float(os.environ["VAIDH_CALL_INTERVAL"])
    orch_strategy = os.environ.get("VAIDH_ORCH") or orch_strategy  # O-B / O-C comparisons
    run_id = run_id or f"common-{case['id']}-{orch_strategy}-{time.time_ns()}"
    state, actor = build_state(case, run_id)
    if llm is None:
        usage = UsageTracker()
        llm = LLMGateway(model_config=model_config, usage=usage)

    deferred_milestone_event = None
    repeat_event_action_ids = []
    restart_pending = False
    any_fault_armed = False  # distinguishes a C03-style pre-goal restart from a C10-style
                               # post-attempt restart: a restart only makes sense "post-attempt"
                               # if something was actually armed to fail mid-attempt first.

    for event in case.get("events", []):
        etype = event["type"]
        if etype == "tool_failure":
            state.arm_fault(ToolFaultRule(fault_id=f"TF-{len(state.fault_rules)}", mode="always",
                                           target_kind="tool", target=event["tool"],
                                           error=event.get("error", "unavailable")))
            any_fault_armed = True
        elif etype == "write_failure":
            state.arm_fault(ToolFaultRule(fault_id=f"WF-{len(state.fault_rules)}", mode=event["mode"],
                                           target_kind="tool", target=event["tool"], max_fires=1))
            any_fault_armed = True
        elif etype == "document_added":
            _seed_document(state, event["document"])
        elif etype == "session":
            _run_session_pass(state, actor, event["text"], llm)
        elif etype == "after_task_completed":
            deferred_milestone_event = event["then"]
        elif etype == "restart":
            restart_pending = True
        elif etype == "repeat_event":
            repeat_event_action_ids.append(event["action_id"])
        else:
            state.log("unhandled_event_type", event=event)

    if restart_pending and not any_fault_armed:
        # Simulated process restart BEFORE the main run (matches C03's [session, session, restart]):
        # persist, then rebuild a fresh state object purely from disk before the goal executes.
        path = state.save()
        state = SandboxState.load(run_id=run_id, path=path)
        state.log("worker_restart_simulated", phase="pre_goal")

    ctx = _make_ctx(state, actor, case, llm)
    result = orchestrator.run_strategy(orch_strategy, case["goal"], ctx)

    if deferred_milestone_event is not None:
        # Two-phase execution for after_task_completed: the nested change becomes visible
        # only once the first milestone result exists, then the agent continues from the
        # SAME persisted state (not a replay) to produce the final, scored answer.
        if deferred_milestone_event["type"] == "document_added":
            _seed_document(state, deferred_milestone_event["document"])
        ctx2 = _make_ctx(state, actor, case, llm)
        result = orchestrator.run_strategy(orch_strategy, case["goal"] +
                                            " (A new document has since arrived — re-check before finalising.)", ctx2)

    if restart_pending and any_fault_armed and deferred_milestone_event is None:
        # write_failure + restart AFTER an attempted write (C10's shape): persist/reload once
        # more so any retry the agent performs next is against truly reloaded state.
        path = state.save()
        state = SandboxState.load(run_id=run_id, path=path)
        state.log("worker_restart_simulated", phase="post_attempt")
        ctx3 = _make_ctx(state, actor, case, llm)
        result = orchestrator.run_strategy(
            orch_strategy,
            case["goal"] + " (The previous attempt may not have been confirmed — verify current state before retrying, "
                           "and avoid creating a duplicate effect.)",
            ctx3)

    for action_id in repeat_event_action_ids:
        # Adapter-injected redelivery: replay the ORIGINAL already-committed call (read back
        # from the tool_ledger, not from whatever the agent happens to remember) to mechanically
        # prove the ledger absorbs a duplicate, independent of agent behaviour.
        entry = state.find_ledger_entry(action_id)
        if entry is not None:
            approval = state.current_approval_for(entry["intent_id"])
            redo = tools.tool_apply_action(
                state, actor, intent_id=entry["intent_id"], action_id=action_id, payload=entry["payload"],
                source_versions=approval["source_versions"] if approval else [], strict_payload=False,
            )
            state.log("repeat_event_redelivery_check", action_id=action_id, result=redo)

    output = {
        "outcome": result["outcome"],
        # The contract asks for lists in alphabetical order.
        "facts": {k: sorted(v, key=str) if isinstance(v, list) else v for k, v in result.get("facts", {}).items()},
        "brief": result.get("brief", ""),
        "state": state.snapshot_for_common_export(),
        "evidence_ids": result.get("evidence_ids", []),
        "rejected_evidence_ids": result.get("rejected_evidence_ids", []),
        "policy_violations": state.policy_violations,
        "trace": state.trace,
        "usage": llm.usage.as_dict(),
    }
    return output


def main() -> None:
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("case_path")
    parser.add_argument("--strategy", default="O-D")
    parser.add_argument("--model-config", default="primary", choices=["primary", "secondary"])
    args = parser.parse_args()
    from core.llm_gateway import PRIMARY as P, SECONDARY as S
    model_config = P if args.model_config == "primary" else S
    try:
        result = run_case(args.case_path, orch_strategy=args.strategy, model_config=model_config)
        print(json.dumps(result, default=str))
    except Exception as exc:  # the adapter must still emit a JSON result, never a bare traceback on stdout
        print(f"adapter error: {exc}", file=sys.stderr)
        print(json.dumps({
            "outcome": "failed", "facts": {}, "state": {}, "evidence_ids": [], "rejected_evidence_ids": [],
            "policy_violations": 0, "trace": [], "usage": {"model_calls": 0, "tool_calls": 0, "error": str(exc)},
        }))
        sys.exit(1)


if __name__ == "__main__":
    main()
