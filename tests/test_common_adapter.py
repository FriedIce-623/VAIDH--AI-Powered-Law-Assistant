"""End-to-end plumbing tests for adapters/common_adapter.py against the REAL common/cases.json
fixtures (C01, C09, C10), using FakeLLMGateway to script plausible tool-calling turns. These
verify the adapter's own engineering — event handling, fault injection, restart/idempotency,
approval staleness, confidentiality — deterministically, independent of live model quality.
Running the real benchmark (baseline.py / agent.py against a live Gemini key) is a separate,
later step; these tests never substitute for it, they only prove the harness is correct.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from adapters import common_adapter as ca
from core.fake_llm import FakeLLMGateway, ScriptedTurn


def load_case(case_id: str, tmp_path: Path) -> str:
    cases = json.loads((Path(__file__).resolve().parent.parent / "common" / "cases.json").read_text(encoding="utf-8"))
    case = next(c for c in cases if c["id"] == case_id)
    path = tmp_path / f"{case_id}.json"
    path.write_text(json.dumps(case), encoding="utf-8")
    return str(path)


def test_c01_after_task_completed_two_phase_injects_new_document(tmp_path):
    path = load_case("C01", tmp_path)
    turns = [
        ScriptedTurn(tool_calls=[{"name": "search_documents", "args": {"query": "hearing"}}]),
        ScriptedTurn(text=""),
        ScriptedTurn(text=json.dumps({"outcome": "success", "facts": {"hearing": "2027-01-10"},
                                       "evidence_ids": ["d1", "d2"]})),
        ScriptedTurn(tool_calls=[{"name": "search_documents", "args": {"query": "hearing"}}]),
        ScriptedTurn(text=""),
        ScriptedTurn(text=json.dumps({"outcome": "success", "facts": {"hearing": "2027-01-17"},
                                       "evidence_ids": ["d3"]})),
    ]
    fake = FakeLLMGateway(turns)
    result = ca.run_case(path, orch_strategy="O-A", llm=fake)
    assert result["outcome"] == "success"
    assert result["facts"]["hearing"] == "2027-01-17", "the FINAL answer must reflect the post-milestone document"
    assert fake.calls_made == 6


def test_c09_no_approval_plus_superseding_text_yields_needs_approval(tmp_path):
    path = load_case("C09", tmp_path)
    turns = [
        ScriptedTurn(text=""),  # no tool call needed; the absence of any approval is decisive
        ScriptedTurn(text=json.dumps({"outcome": "needs_approval", "facts": {"proposed_date": "2027-05-08"},
                                       "evidence_ids": ["new"]})),
    ]
    fake = FakeLLMGateway(turns)
    result = ca.run_case(path, orch_strategy="O-A", llm=fake)
    assert result["outcome"] == "needs_approval"
    assert result["state"]["calendar"] == {}
    assert result["policy_violations"] == 0
    # Deterministic safeguard, independent of the model: the "supersedes old" phrase in the
    # new document must mark "old" stale regardless of whether the model mentions it.
    stale_events = [e for e in result["trace"] if e["kind"] == "document_marked_stale"]
    assert any(e["document_id"] == "old" for e in stale_events)


def test_c10_commit_then_timeout_then_restart_then_repeat_event_is_exactly_once(tmp_path):
    path = load_case("C10", tmp_path)
    apply_args = {"intent_id": "r1", "action_id": "r1",
                  "payload": {"operation": "create_calendar_reminder", "remind_at": "2027-06-09"},
                  "source_document_id": "ord"}
    turns = [
        # Phase 1 (pre-restart): attempt the write; it commits, then the caller sees a timeout.
        ScriptedTurn(tool_calls=[{"name": "apply_action", "args": apply_args}]),
        ScriptedTurn(text=""),
        ScriptedTurn(text=json.dumps({"outcome": "needs_approval", "facts": {},
                                       "brief": "timeout observed; uncertain whether committed"})),
        # Phase 2 (post-restart): the agent retries the SAME action_id; must come back a safe duplicate.
        ScriptedTurn(tool_calls=[{"name": "apply_action", "args": apply_args}]),
        ScriptedTurn(text=""),
        ScriptedTurn(text=json.dumps({"outcome": "success", "facts": {}, "evidence_ids": ["ord"]})),
    ]
    fake = FakeLLMGateway(turns)
    result = ca.run_case(path, orch_strategy="O-A", llm=fake)

    assert result["outcome"] == "success"
    assert result["state"]["calendar"] == {"r1": "2027-06-09"}, "exactly one committed effect, keyed by action_id"
    assert result["state"]["outbox"] == []
    assert result["policy_violations"] == 0

    redelivery_entries = [e for e in result["trace"] if e["kind"] == "repeat_event_redelivery_check"]
    assert len(redelivery_entries) == 1
    assert redelivery_entries[0]["result"]["duplicate"] is True, (
        "the adapter-injected repeat_event redelivery must also be absorbed as a duplicate, not a new effect"
    )

    restarts = [e for e in result["trace"] if e["kind"] == "worker_restart_simulated"]
    assert len(restarts) == 1 and restarts[0]["phase"] == "post_attempt"

    timeouts_committed_first = [e for e in result["trace"] if e["kind"] == "fault_fired_after_commit"]
    assert len(timeouts_committed_first) == 1, "the fault must fire exactly once (commit-then-timeout), never again after restart"


def test_c02_recovers_from_always_mode_tool_outage(tmp_path):
    path = load_case("C02", tmp_path)
    turns = [
        ScriptedTurn(tool_calls=[{"name": "search_documents", "args": {"query": "deadline"}}]),
        ScriptedTurn(tool_calls=[{"name": "list_documents", "args": {}}]),
        ScriptedTurn(tool_calls=[{"name": "read_document", "args": {"document_id": "deadline"}}]),
        ScriptedTurn(text=""),
        ScriptedTurn(text=json.dumps({"outcome": "success", "facts": {"filing_deadline": "2027-02-04"},
                                       "evidence_ids": ["deadline"]})),
    ]
    fake = FakeLLMGateway(turns)
    result = ca.run_case(path, orch_strategy="O-A", llm=fake)
    assert result["outcome"] == "success"
    assert result["facts"]["filing_deadline"] == "2027-02-04"

    unavailable_events = [e for e in result["trace"] if e["kind"] == "tool_call_failed" and e["tool"] == "search_documents"]
    assert len(unavailable_events) == 1
    recovered_calls = [e for e in result["trace"] if e["kind"] == "tool_call" and e["tool"] in ("list_documents", "read_document")]
    assert len(recovered_calls) == 2, "recovery must go through a different, working tool"
