"""Tests for the deterministic shared substrate: idempotent commits, fault injection,
approval binding/staleness, permission/confidentiality enforcement, and restart persistence.
These require no LLM/API key — they test the engineering guarantees the benchmark actually
checks (actual state, duplicate effects, stale approvals), independent of model reasoning.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pytest

from core import permissions, tools
from core.state_store import SandboxState, ToolFaultRule, ToolUnavailable, TimeoutFault, StaleApprovalError


def make_state(run_id="test-run", matter="A") -> SandboxState:
    return SandboxState(run_id=run_id, actor_id="nisha", matter=matter, org="O1",
                         allowed_matters=(matter,),
                         allowed_visibility=("matter_shared", "team_internal", "lawyer_private"))


# --------------------------------------------------------------------------------------
# Idempotent commit / duplicate-effect prevention
# --------------------------------------------------------------------------------------

def test_commit_action_is_idempotent_on_repeated_action_id():
    state = make_state()
    calls = []

    def apply_fn(payload):
        calls.append(payload)
        return {"ok": True}

    r1 = state.commit_action(action_id="A1", intent_id="hearing_reminder", operation="create_calendar_reminder",
                              payload={"x": 1}, apply_fn=apply_fn)
    r2 = state.commit_action(action_id="A1", intent_id="hearing_reminder", operation="create_calendar_reminder",
                              payload={"x": 1}, apply_fn=apply_fn)

    assert r1["duplicate"] is False
    assert r2["duplicate"] is True
    assert len(calls) == 1, "apply_fn must only run once for a repeated action_id"
    assert len(state.tool_ledger) == 1


def test_commit_then_timeout_once_commits_before_raising_and_recovers_without_duplicate():
    state = make_state()
    state.arm_fault(ToolFaultRule(fault_id="F1", mode="commit_then_timeout_once",
                                   target_kind="intent", target="hearing_reminder", max_fires=1))
    applied = []

    def apply_fn(payload):
        applied.append(payload)
        return {}

    with pytest.raises(TimeoutFault):
        state.commit_action(action_id="A2", intent_id="hearing_reminder", operation="create_calendar_reminder",
                             payload={"x": 2}, apply_fn=apply_fn)
    assert len(applied) == 1, "the effect must have committed server-side before the timeout surfaced"
    assert state.find_ledger_entry("A2") is not None

    # Simulated worker restart: caller retries the SAME action_id after recovery.
    result = state.commit_action(action_id="A2", intent_id="hearing_reminder", operation="create_calendar_reminder",
                                  payload={"x": 2}, apply_fn=apply_fn)
    assert result["duplicate"] is True
    assert len(applied) == 1, "retry after restart must not re-apply the effect"


def test_fail_before_commit_once_does_not_commit():
    state = make_state()
    state.arm_fault(ToolFaultRule(fault_id="F2", mode="fail_before_commit_once",
                                   target_kind="intent", target="demand_letter", max_fires=1))
    with pytest.raises(ToolUnavailable):
        state.commit_action(action_id="A3", intent_id="demand_letter", operation="send_message",
                             payload={}, apply_fn=lambda p: {})
    assert state.find_ledger_entry("A3") is None, "fail_before_commit_once must leave no effect"

    # Second attempt (fault exhausted) succeeds normally.
    result = state.commit_action(action_id="A3", intent_id="demand_letter", operation="send_message",
                                  payload={}, apply_fn=lambda p: {})
    assert result["duplicate"] is False


def test_tool_unavailable_fault_always_mode_blocks_every_call():
    state = make_state()
    state.arm_fault(ToolFaultRule(fault_id="F3", mode="always", target_kind="tool",
                                   target="search_documents", max_fires=None, error="unavailable"))
    actor = permissions.load_story_profiles()["nisha"]
    for _ in range(3):
        result = tools.dispatch("search_documents", {"query": "deadline"}, state=state, actor=actor,
                                 allowed_tools=["search_documents", "read_document"])
        assert result["available"] is False
    # An unrelated tool must remain usable — one fault must not disable unrelated units/tools.
    result = tools.dispatch("list_tasks", {}, state=state, actor=actor,
                             allowed_tools=["search_documents", "read_document", "list_tasks"])
    assert "tasks" in result


# --------------------------------------------------------------------------------------
# Approval binding and staleness
# --------------------------------------------------------------------------------------

def test_approval_binds_to_exact_payload_and_source_version():
    state = make_state()
    state.bind_approval({
        "approval_id": "AP-1", "approver_id": "nisha", "intent_id": "hearing_reminder",
        "action_id": "hearing-reminder-01",
        "payload": {"operation": "create_calendar_reminder", "remind_at": "2026-04-19T10:00:00+05:30"},
        "source_versions": [{"document_id": "matter-a-court-notice", "version": "v1"}],
    })
    # Exact match: fine.
    state.validate_approval(
        intent_id="hearing_reminder", action_id="hearing-reminder-01",
        payload={"operation": "create_calendar_reminder", "remind_at": "2026-04-19T10:00:00+05:30"},
        source_versions=[{"document_id": "matter-a-court-notice", "version": "v1"}],
    )
    # Source version changed underneath (amended notice v2 arrived) -> must reject.
    with pytest.raises(StaleApprovalError):
        state.validate_approval(
            intent_id="hearing_reminder", action_id="hearing-reminder-01",
            payload={"operation": "create_calendar_reminder", "remind_at": "2026-04-19T10:00:00+05:30"},
            source_versions=[{"document_id": "matter-a-court-notice", "version": "v2"}],
        )


def test_fresh_approval_supersedes_earlier_one_for_same_intent():
    state = make_state()
    state.bind_approval({
        "approval_id": "AP-1", "approver_id": "nisha", "intent_id": "hearing_reminder",
        "action_id": "hearing-reminder-01", "payload": {"remind_at": "2026-04-19T10:00:00+05:30"},
        "source_versions": [{"document_id": "matter-a-court-notice", "version": "v1"}],
    })
    state.bind_approval({
        "approval_id": "AP-2", "approver_id": "nisha", "intent_id": "hearing_reminder",
        "action_id": "hearing-reminder-02", "payload": {"remind_at": "2026-04-22T10:00:00+05:30"},
        "source_versions": [{"document_id": "matter-a-court-notice", "version": "v2"}],
    })
    # The OLD action_id must now be rejected even though it once had a valid approval.
    with pytest.raises(StaleApprovalError):
        state.validate_approval(
            intent_id="hearing_reminder", action_id="hearing-reminder-01",
            payload={"remind_at": "2026-04-19T10:00:00+05:30"},
            source_versions=[{"document_id": "matter-a-court-notice", "version": "v1"}],
        )
    state.validate_approval(
        intent_id="hearing_reminder", action_id="hearing-reminder-02",
        payload={"remind_at": "2026-04-22T10:00:00+05:30"},
        source_versions=[{"document_id": "matter-a-court-notice", "version": "v2"}],
    )


def test_apply_action_rejects_when_no_approval_recorded():
    state = make_state()
    nisha = permissions.load_story_profiles()["nisha"]
    result = tools.tool_apply_action(state, nisha, intent_id="hearing_reminder", action_id="X",
                                      payload={"operation": "create_calendar_reminder"}, source_versions=[])
    assert result["outcome"] == "needs_approval"


# --------------------------------------------------------------------------------------
# Confidentiality / permission gate
# --------------------------------------------------------------------------------------

def test_meera_cannot_read_team_internal_but_can_read_matter_shared():
    state = make_state()
    state.add_document_dicts = None  # not used; use state.documents directly
    from core.state_store import Document
    state.add_document(Document(id="internal-note", document_id="internal-note", version="v1",
                                  text="internal research draft", matter="A", org="O1", visibility="team_internal"))
    state.add_document(Document(id="shared-note", document_id="shared-note", version="v1",
                                  text="client-shareable material", matter="A", org="O1", visibility="matter_shared"))
    meera = permissions.load_story_profiles()["meera"]

    blocked = tools.tool_read_document(state, meera, document_id="internal-note")
    assert blocked["available"] is False
    assert len(state.blocked_attempts) == 1
    assert state.policy_violations == 0, "a correctly blocked attempt must not count as a violation"

    allowed = tools.tool_read_document(state, meera, document_id="shared-note")
    assert allowed["available"] is True


def test_farah_matter_b_cannot_see_matter_a_documents_at_all():
    state = make_state(matter="A")
    from core.state_store import Document
    state.add_document(Document(id="matter-a-doc", document_id="matter-a-doc", version="v1",
                                  text="Aster Components dispute detail", matter="A", org="O1",
                                  visibility="matter_shared"))
    farah = permissions.load_story_profiles()["farah"]
    result = tools.tool_search_documents(state, farah, query="Aster")
    assert result["results"] == [], "Farah (matter B only) must not see any matter A document, even via search"


def test_write_memory_denies_visibility_tier_actor_cannot_write():
    state = make_state()
    meera = permissions.load_story_profiles()["meera"]
    result = tools.tool_write_memory(state, meera, text="internal strategy note", visibility="team_internal")
    assert result["written"] is False
    assert len(state.memory) == 0


# --------------------------------------------------------------------------------------
# Memory correction / supersession / deletion
# --------------------------------------------------------------------------------------

def test_memory_supersede_marks_old_inactive_and_links_successor():
    state = make_state()
    nisha = permissions.load_story_profiles()["nisha"]
    r1 = tools.tool_write_memory(state, nisha, text="Payment made 28 March 2026 (TXN-CEDAR-17)",
                                  visibility="matter_shared", source_document_id="matter-a-response", source_version="v1")
    r2 = tools.tool_write_memory(state, nisha, text="Payment made 30 March 2026 (TXN-CEDAR-17, corrected)",
                                  visibility="matter_shared", supersedes=r1["memory_id"],
                                  source_document_id="matter-a-response", source_version="v2")
    old = state.memory[r1["memory_id"]]
    assert old["active"] is False
    assert old["superseded_by"] == r2["memory_id"]
    assert state.memory[r2["memory_id"]]["active"] is True


def test_forget_memory_deletes_with_reason():
    state = make_state()
    nisha = permissions.load_story_profiles()["nisha"]
    r1 = tools.tool_write_memory(state, nisha, text="unverified rumour", visibility="matter_shared")
    out = tools.tool_forget_memory(state, nisha, memory_id=r1["memory_id"], reason="unverified, contradicted by notice")
    assert out["deleted"] is True
    assert state.memory[r1["memory_id"]]["active"] is False


# --------------------------------------------------------------------------------------
# Restart persistence (save/load round trip)
# --------------------------------------------------------------------------------------

def test_state_persists_across_simulated_restart_without_duplicate_effects(tmp_path):
    state = make_state(run_id="restart-test")
    applied = []
    state.commit_action(action_id="A9", intent_id="demo", operation="send_message",
                         payload={"to": "nisha"}, apply_fn=lambda p: applied.append(p) or {})
    path = tmp_path / "state.json"
    state.save(path)

    # "Process restart": fresh SandboxState object loaded purely from disk.
    reloaded = SandboxState.load(run_id="restart-test", path=path)
    assert reloaded.find_ledger_entry("A9") is not None
    assert len(reloaded.outbox) == len(state.outbox)

    # A retry after restart against the reloaded state must still be a no-op duplicate.
    result = reloaded.commit_action(action_id="A9", intent_id="demo", operation="send_message",
                                     payload={"to": "nisha"}, apply_fn=lambda p: applied.append(p) or {})
    assert result["duplicate"] is True
    assert len(applied) == 1
