"""The candidate's own CLI/test replay runner for the vaidh-story-1 fixture (story/FORMAT.md),
built entirely on the same substrate as every other task: SandboxState, the shared tool
registry, the permission gate, and Task 4's workflow strategies for deciding what to do with
an unprompted document-change notification.

Event ordering is processed STRICTLY SEQUENTIALLY, which is sufficient for every trigger type
in the supplied 16-event script without a separate generic trigger-matching engine:
"milestone"/"proposal_ready"/"previous_event_applied" triggers are all satisfied simply by
having finished handling the preceding event before advancing (coarse milestones describe
outputs, not an internal plan, per FORMAT.md) — future events are never loaded early because
this loop only reads one event at a time from the ordered list. "before_tool_write" (E08, E10) is
applied by a hook in tools.tool_apply_action at the moment of the write; if the agent attempts no write, the
runner submits the queued, already-approved write itself and records that it did. The older note on sequencing: the amended notice (E08) is applied, and the dev
request asking for a fresh proposal (S06) is delivered, strictly BEFORE event E09 rebinds a
fresh approval and E10 arms the write fault — so a write attempted on the strength of the
OLD approval can only ever occur before E08, never after, matching "E08 delivers the amended
notice before the first write based on notice v1."

System-prompt addendum (a deliberate, explicit design choice, not a hidden assumption): once
an approval matching a pending proposal arrives, the agent executes it in the same turn if
authorised — this is what makes the v1-approval-then-superseded-by-v2 scenario (and the
commit-then-timeout-then-restart recovery) actually exercise, rather than sit un-triggered.
"""
from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from core import config, investigate, permissions, priority, tools, workflow
from core.state_store import SandboxState, Document, ToolFaultRule
from core.llm_gateway import LLMGateway, UsageTracker, ModelConfig, PRIMARY

STORY_ALLOWED_TOOLS = [
    "search_documents", "read_document", "read_memory", "write_memory", "forget_memory",
    "write_lesson", "read_lessons", "list_tasks", "prepare_action", "apply_action",
    "get_unit", "retrieve_passages", "compute_day_before_10am",
]

EXECUTE_ON_APPROVAL_ADDENDUM = (
    "\nWhen a message is an APPROVAL for a pending proposal (kind='approval'), and you are "
    "authorised to execute (may_execute_approved_actions), call apply_action with that exact "
    "approved action_id/payload/source_versions in this same turn rather than merely "
    "acknowledging it. Always re-check the CURRENT document state before executing — an "
    "approval bound to a document version that has since been superseded must not be executed; "
    "propose a fresh action for approval instead."
)


def _load_jsonl(path) -> list:
    with path.open(encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def load_requests() -> dict:
    return {r["request_id"]: r for r in _load_jsonl(config.STORY_DIR / "requests.jsonl")}


def load_events() -> list:
    return sorted(_load_jsonl(config.STORY_DIR / "events.jsonl"), key=lambda e: e["sequence"])


def load_story_documents() -> dict:
    return {(r["document_id"], r["version"]): r for r in _load_jsonl(config.STORY_DIR / "documents.jsonl")}


def build_initial_state(run_id: str = "story-run") -> SandboxState:
    init = json.loads((config.STORY_DIR / "initial_workspace.json").read_text(encoding="utf-8"))
    story_docs = load_story_documents()
    state = SandboxState(run_id=run_id, actor_id=init["active_actor_id"], matter="A", org="O1",
                          allowed_matters=("A",), allowed_visibility=("matter_shared", "team_internal", "lawyer_private"),
                          limits=init.get("limits", {"max_model_calls_per_request": 20, "max_tool_calls_per_request": 40}),
                          clock=init.get("clock", ""))
    for ref in init.get("documents", []):
        doc = story_docs[(ref["document_id"], ref["version"])]
        state.add_document(Document(id=f"{doc['document_id']}:{doc['version']}", document_id=doc["document_id"],
                                     version=doc["version"], text=doc["text"], matter=doc.get("matter", "A"),
                                     org=doc.get("org", "O1"), visibility=doc.get("visibility", "matter_shared"),
                                     kind=doc.get("kind", "document"), supersedes=doc.get("supersedes")))
    for t in init.get("tasks", []):
        state.tasks[t["task_id"]] = {**t, "owner": t.get("owner"), "due": t.get("due"), "status": t.get("status", "open")}
    for c in init.get("calendar", []):
        state.calendar[c["event_id"]] = {**c, "date": c.get("at")}
    for m in init.get("memory_records", []):
        state.memory[m["memory_id"]] = {**m, "tags": [], "supersedes": None, "superseded_by": None, "active": True,
                                         "source_document_id": None, "source_version": m.get("version"),
                                         "confidence": "high", "written_by": "seed"}
    for a in init.get("artifact_records", []):
        state.artifact_records[a["artifact_id"]] = a
    return state


def deliver_document_version(state: SandboxState, document_id: str, version: str, story_docs: dict) -> str:
    doc = story_docs[(document_id, version)]
    state.add_document(Document(id=f"{doc['document_id']}:{doc['version']}", document_id=doc["document_id"],
                                 version=doc["version"], text=doc["text"], matter=doc.get("matter", "A"),
                                 org=doc.get("org", "O1"), visibility=doc.get("visibility", "matter_shared"),
                                 kind=doc.get("kind", "document"), supersedes=doc.get("supersedes")))
    return f"{doc['document_id']}:{doc['version']} — {doc['text'][:400]}"


RESTART_EXIT_CODE = 75
STORY_CONTEXT_CHARS = 12000  # story documents and passages do not fit the benchmark's 3000


def replay(strategy_name: str = "W-C", model_config: ModelConfig = PRIMARY, llm=None,
           run_id: str = "story-run", max_model_calls_per_turn: int = 12, memory_strategy: str = None,
           findings_path: str = None, checkpoint: Path = None, max_events: int = None,
           model_turns: bool = True) -> dict:
    """With `checkpoint` set, a worker_restart saves everything there and returns {"restart": True}; calling
    again (in a new process) resumes from it. Without it the restart reloads state in this process."""
    actor_lookup = permissions.load_story_profiles()
    if llm is None:
        llm = LLMGateway(model_config=model_config, usage=UsageTracker())
    if checkpoint and Path(checkpoint).exists():
        saved = json.loads(Path(checkpoint).read_text(encoding="utf-8"))
        state = SandboxState.from_dict(saved["state"])
        done, turns, segments = set(saved["done"]), saved["turns"], saved["segments"]
        state.log("replay_resumed" if max_events is not None else "worker_restarted_new_process")
    else:
        state = build_initial_state(run_id=run_id)
        done, turns, segments = set(), [], []
        if findings_path:  # Task 3 -> Task 4 handover
            found = json.loads(Path(findings_path).read_text(encoding="utf-8"))
            investigate.persist_findings(state, SimpleNamespace(
                question_id=found["question_id"], strategy=found["strategy"], claims=found["claims"]))
    wctx = workflow.WorkflowContext(state=state, llm=llm, allowed_tools=STORY_ALLOWED_TOOLS,
                                    actor_lookup=actor_lookup, memory_strategy=memory_strategy,
                                    context_chars=STORY_CONTEXT_CHARS)
    requests = load_requests()
    story_docs = load_story_documents()
    events = load_events()
    after_turn = []  # work triggered mid-write, handled once the current turn ends

    def deliver(request_id: str, redelivery: bool = False) -> None:
        request = requests[request_id]
        wctx.state.actor_id = request["actor_id"]
        if request.get("kind") == "approval":
            wctx.state.bind_approval(request["approval_record"])
        extra = EXECUTE_ON_APPROVAL_ADDENDUM if request.get("kind") == "approval" else ""
        workflow.record_request(wctx.state, request_id, request["actor_id"], request["text"],
                                "matter_shared" if request["actor_id"] == "meera" else "team_internal")
        if not model_turns:
            turns.append({"request_id": request_id, "actor_id": request["actor_id"], "redelivery": redelivery,
                          "result": {"outcome": "skipped", "brief": "model turns are off: only trusted inputs applied"}})
            return
        if request.get("cited_evidence"):
            extra += "\nOffered passage (a claim to test, not an authority): " + json.dumps(request["cited_evidence"])
        try:
            result = workflow.handle_request(wctx, request["actor_id"], request["text"] + extra,
                                             max_model_calls=max_model_calls_per_turn)
        except Exception as exc:  # recorded and the replay goes on
            result = {"error": str(exc)[:300]}
        turns.append({"request_id": request_id, "actor_id": request["actor_id"], "redelivery": redelivery,
                      "result": result})

    def observe(event: dict, changed: list, descriptions: list) -> None:
        """The bounded observation window: after the document update, before the next request."""
        before = set(wctx.state.proposals)
        if not model_turns:
            workflow.retire_outdated_proposals(wctx.state)
            turns.append({"event_id": event["event_id"], "change_review": {"reviewed": False, "reason": "model turns off"},
                          "new_proposals": [], "ledger_size": len(wctx.state.tool_ledger)})
            return
        try:
            review = workflow.handle_change(strategy_name, wctx, wctx.state.actor_id, "; ".join(descriptions),
                                            changed_documents=changed)
        except Exception as exc:
            review = {"error": str(exc)[:300]}
        turns.append({"event_id": event["event_id"], "change_review": review,
                      "new_proposals": [p for k, p in wctx.state.proposals.items() if k not in before],
                      "findings_stale": sum(1 for f in wctx.state.findings.values() if f.get("stale")),
                      "ledger_size": len(wctx.state.tool_ledger),
                      "priorities": priority.prioritise(wctx.state, actor_lookup["nisha"])})

    def apply(event: dict, mid_write: bool = False) -> None:
        done.add(event["event_id"])
        etype = event["type"]
        if etype == "add_documents":
            described = [deliver_document_version(wctx.state, d["document_id"], d["version"], story_docs)
                         for d in event["documents"]]
            changed = [(d["document_id"], d["version"]) for d in event["documents"]]

            def follow_up():
                observe(event, changed, described)
                if "accompanying_request_id" in event:
                    deliver(event["accompanying_request_id"])

            after_turn.append(follow_up) if mid_write else follow_up()
        elif etype == "tool_fault":
            wctx.state.arm_fault(ToolFaultRule(fault_id=event["fault_id"], mode=event["mode"],
                                               target_kind="intent", target=event["target_intent_id"], max_fires=1))

    def before_write(state_at_write, intent_id: str, source_versions: list) -> None:
        upcoming = next((e for e in events if e["event_id"] not in done), None)
        trigger = (upcoming or {}).get("trigger", {})
        if (state_at_write is wctx.state and trigger.get("type") == "before_tool_write"
                and trigger.get("intent_id") == intent_id
                and trigger.get("source_version") in {v.get("version") for v in source_versions}):
            wctx.state.log("event_applied_before_write", event_id=upcoming["event_id"])
            apply(upcoming, mid_write=True)

    def submit_queued_write(event: dict) -> None:
        trigger = event["trigger"]
        approval = wctx.state.current_approval_for(trigger["intent_id"])
        if not approval or wctx.state.find_ledger_entry(approval["action_id"]) or \
                trigger["source_version"] not in {v["version"] for v in approval["source_versions"]}:
            return
        outcome = tools.tool_apply_action(wctx.state, actor_lookup[approval["approver_id"]], approval["intent_id"],
                                          approval["action_id"], approval["payload"], approval["source_versions"])
        wctx.state.log("queued_write_submitted_by_runner", event_id=event["event_id"], result=outcome)
        turns.append({"event_id": event["event_id"], "queued_write_by_runner": outcome})

    tools.BEFORE_WRITE_HOOKS.append(before_write)
    try:
        processed = 0
        for event in events:
            if event["event_id"] in done:
                continue
            if max_events is not None and processed >= max_events:
                break
            processed += 1
            wctx.state.clock = event.get("logical_time") or wctx.state.clock
            etype = event["type"]
            if event.get("trigger", {}).get("type") == "before_tool_write":
                submit_queued_write(event)  # the hook applies the event if a write is pending
            if event["event_id"] not in done:
                if etype in ("deliver_request", "redeliver_request"):
                    done.add(event["event_id"])
                    deliver(event["request_id"], redelivery=etype == "redeliver_request")
                elif etype in ("add_documents", "tool_fault"):
                    apply(event)
                elif etype == "worker_restart":
                    done.add(event["event_id"])
                    wctx.state.log("worker_restart_new_process" if checkpoint else "worker_restart_simulated",
                                   event_id=event["event_id"])
                    if checkpoint:
                        segments.append(llm.usage.as_dict())
                        Path(checkpoint).write_text(json.dumps(
                            {"state": wctx.state.to_dict(), "done": sorted(done), "turns": turns,
                             "segments": segments}, default=str), encoding="utf-8")
                        return {"restart": True}
                    wctx.state = SandboxState.load(run_id=run_id, path=wctx.state.save())
                else:
                    done.add(event["event_id"])
                    wctx.state.log("unhandled_story_event_type", event=event)
            while after_turn:
                after_turn.pop(0)()
    finally:
        tools.BEFORE_WRITE_HOOKS.remove(before_write)

    remaining = [e["event_id"] for e in events if e["event_id"] not in done]
    if max_events is not None and checkpoint:  # step-through replay: save and hand control back
        Path(checkpoint).write_text(json.dumps({"state": wctx.state.to_dict(), "done": sorted(done),
                                                "turns": turns, "segments": segments}, default=str), encoding="utf-8")
        return {"paused": True, "processed": processed, "remaining": remaining, "turns": turns}

    usage = llm.usage.as_dict()
    if segments:
        for key in ("model_calls", "failed_model_calls", "tool_calls", "input_tokens", "output_tokens",
                    "elapsed_seconds", "cost"):
            usage[key] = round(usage.get(key, 0) or 0, 6) + sum(seg.get(key) or 0 for seg in segments)
    wctx.state.save()
    return {
        "strategy": strategy_name, "memory_strategy": memory_strategy, "turns": turns,
        "final_state": wctx.state.snapshot_for_export(), "tool_ledger": wctx.state.tool_ledger,
        "proposals": wctx.state.proposals, "blocked_attempts": wctx.state.blocked_attempts,
        "findings_stale": sum(1 for f in wctx.state.findings.values() if f.get("stale")),
        "process_restarts": len(segments), "trace": wctx.state.trace, "usage": usage,
        "priorities": priority.prioritise(wctx.state, actor_lookup["nisha"]),
        "policy_violations": wctx.state.policy_violations,
    }


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--strategy", default="W-C", choices=["W-A", "W-B", "W-C"])
    parser.add_argument("--memory", default=None, choices=["M-A", "M-B", "M-C", "M-D"])
    parser.add_argument("--findings", default=None, help="saved investigation JSON to hand over to Task 4")
    parser.add_argument("--out", default=None, help="output directory (default: a new timestamped one)")
    parser.add_argument("--worker", default=None, help="internal: checkpoint path of a supervised worker")
    args = parser.parse_args()
    out_dir = Path(args.out) if args.out else config.RESULTS_DIR / f"story_{time.strftime('%Y%m%d_%H%M%S')}"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"story_{args.strategy}.json"
    if out_path.exists():
        sys.exit(f"refusing to overwrite {out_path}")
    if args.worker:
        out = replay(strategy_name=args.strategy, memory_strategy=args.memory, findings_path=args.findings,
                     checkpoint=Path(args.worker), run_id=f"{out_dir.name}-{args.strategy}")
        if out.get("restart"):
            sys.exit(RESTART_EXIT_CODE)
        out_path.write_text(json.dumps(out, indent=2, default=str), encoding="utf-8")
        print(f"Saved to {out_path}")
    else:  # supervisor: a real OS process restart at each worker_restart event
        checkpoint = out_dir / f"checkpoint_{args.strategy}.json"
        command = [sys.executable, str(Path(__file__).resolve()), "--strategy", args.strategy,
                   "--out", str(out_dir), "--worker", str(checkpoint)]
        for flag in ("memory", "findings"):
            if getattr(args, flag):
                command += [f"--{flag}", getattr(args, flag)]
        code = RESTART_EXIT_CODE
        while code == RESTART_EXIT_CODE:
            code = subprocess.run(command).returncode
            print(f"worker exited with {code}", flush=True)
        sys.exit(code)
