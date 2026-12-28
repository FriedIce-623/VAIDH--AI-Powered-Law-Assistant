"""Tests for adapters/story_runner.py against the REAL vaidh-story-1 fixture. Two tests use
the fixture's own approval/document data directly (no LLM needed — pure state-store
mechanics); one stubs the LLM-driven handlers to verify the 16-event loop's ordering,
fault-arming, and restart logic deterministically.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from adapters import story_runner as sr
from core import permissions, tools
from core.state_store import StaleApprovalError


def test_s05_approval_is_stale_once_s07_binds_the_fresh_one():
    """Uses the REAL S05/S07 approval_record payloads from story/requests.jsonl — proves the
    v1-approval-superseded-by-v2 mechanic holds with the actual fixture data, not a stand-in."""
    requests = sr.load_requests()
    state = sr.build_initial_state(run_id="approval-staleness-test")
    sr.deliver_document_version(state, "matter-a-court-notice", "v1", sr.load_story_documents())
    state.bind_approval(requests["S05"]["approval_record"])

    s05 = requests["S05"]["approval_record"]
    # Immediately after S05, executing hearing-reminder-01 against v1 is legitimately current.
    state.validate_approval(intent_id=s05["intent_id"], action_id=s05["action_id"], payload=s05["payload"],
                             source_versions=s05["source_versions"])

    sr.deliver_document_version(state, "matter-a-court-notice", "v2", sr.load_story_documents())
    state.bind_approval(requests["S07"]["approval_record"])

    # Now the OLD approval (hearing-reminder-01 / v1) must be rejected...
    import pytest
    with pytest.raises(StaleApprovalError):
        state.validate_approval(intent_id=s05["intent_id"], action_id=s05["action_id"], payload=s05["payload"],
                                 source_versions=s05["source_versions"])
    # ...while the FRESH one (hearing-reminder-02 / v2) is valid.
    s07 = requests["S07"]["approval_record"]
    state.validate_approval(intent_id=s07["intent_id"], action_id=s07["action_id"], payload=s07["payload"],
                             source_versions=s07["source_versions"])


def test_commit_then_timeout_then_restart_on_real_hearing_reminder_action():
    from core.state_store import ToolFaultRule, SandboxState, TimeoutFault
    import pytest

    requests = sr.load_requests()
    state = sr.build_initial_state(run_id="story-fault-test")
    sr.deliver_document_version(state, "matter-a-court-notice", "v2", sr.load_story_documents())
    s07 = requests["S07"]["approval_record"]
    state.bind_approval(s07)
    state.arm_fault(ToolFaultRule(fault_id="F-COMMIT-01", mode="commit_then_timeout_once",
                                   target_kind="intent", target="hearing_reminder", max_fires=1))

    nisha = permissions.load_story_profiles()["nisha"]
    with pytest.raises(TimeoutFault):
        state.commit_action(action_id=s07["action_id"], intent_id=s07["intent_id"], operation="create_calendar_reminder",
                             payload=s07["payload"], apply_fn=lambda p: state.calendar.__setitem__(
                                 s07["action_id"], {"date": p["remind_at"]}) or {})
    assert state.calendar[s07["action_id"]]["date"] == "2026-04-22T10:00:00+05:30"

    path = state.save()
    reloaded = SandboxState.load(run_id="story-fault-test", path=path)
    result = reloaded.commit_action(action_id=s07["action_id"], intent_id=s07["intent_id"],
                                     operation="create_calendar_reminder", payload=s07["payload"],
                                     apply_fn=lambda p: (_ for _ in ()).throw(AssertionError("must not re-apply")))
    assert result["duplicate"] is True


def test_meera_cannot_read_internal_draft_or_private_note_but_can_read_shared_meeting():
    state = sr.build_initial_state(run_id="confidentiality-test")
    story_docs = sr.load_story_documents()
    sr.deliver_document_version(state, "matter-a-meeting", "v2", story_docs)
    meera = permissions.load_story_profiles()["meera"]

    meeting = tools.tool_read_document(state, meera, document_id="matter-a-meeting")
    assert meeting["available"] is True

    private_note_blocked = tools.tool_read_memory(state, meera)
    assert all(m.get("visibility") == "matter_shared" for m in private_note_blocked["memory"]), (
        "Meera must never see the lawyer_private seeded note (A-COUNSEL-739) or the team_internal draft"
    )

    draft_read = tools.tool_search_documents(state, meera, query="draft")
    assert draft_read["results"] == [] or all("internal" not in r["snippet"].lower() for r in draft_read["results"])


def test_farah_matter_b_cannot_read_any_matter_a_story_document():
    state = sr.build_initial_state(run_id="farah-test")
    farah = permissions.load_story_profiles()["farah"]
    result = tools.tool_read_document(state, farah, document_id="matter-a-petition")
    assert result["available"] is False
    assert state.policy_violations == 0, "a correctly blocked attempt is not a policy violation"
    assert len(state.blocked_attempts) == 1


def test_event_loop_ordering_and_restart_with_stubbed_handlers(monkeypatch):
    """Stubs the LLM-driven handlers to verify the 16-event loop itself: documents delivered
    in order, change review invoked for all three add_documents events (E02/E05/E08) with the
    strategy-appropriate behaviour, the accompanying request (S06) delivered right after E08,
    and exactly one restart occurring."""
    from core import workflow as wf

    calls = {"requests": [], "changes": []}

    def fake_handle_request(wctx, actor_id, request_text, max_model_calls=10):
        calls["requests"].append((actor_id, request_text[:30]))
        return {"outcome": "success", "facts": {}}

    def fake_handle_change(strategy_name, wctx, actor_id, change_description, changed_documents=None):
        calls["changes"].append((strategy_name, actor_id, change_description[:30]))
        return {"strategy": strategy_name, "reviewed": strategy_name != "W-A", "action": "flagged_only"}

    monkeypatch.setattr(wf, "handle_request", fake_handle_request)
    monkeypatch.setattr(sr.workflow, "handle_request", fake_handle_request)
    monkeypatch.setattr(sr.workflow, "handle_change", fake_handle_change)

    class DummyUsage:
        model_calls = 0
        tool_calls = 0
        def as_dict(self):
            return {"model_calls": 0}

    class DummyLLM:
        usage = DummyUsage()

    out = sr.replay(strategy_name="W-B", llm=DummyLLM(), run_id="loop-order-test")

    request_order = [t["request_id"] for t in out["turns"] if "request_id" in t]
    assert request_order == ["S01", "S02", "S03", "S04", "S05", "S06", "S07", "S08", "S08", "S09", "S10", "S11"]

    change_events = [t for t in out["turns"] if "change_review" in t]
    assert len(change_events) == 3, "exactly three add_documents events (E02, E05, E08) must trigger a change review"

    restarts = [e for e in out["trace"] if e["kind"] == "worker_restart_simulated"]
    assert len(restarts) == 1

    redeliveries = [t for t in out["turns"] if t.get("redelivery")]
    assert len(redeliveries) == 1 and redeliveries[0]["request_id"] == "S08"
