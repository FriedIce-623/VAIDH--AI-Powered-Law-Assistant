"""Tests for the three Task 4 workflow strategies' on-change handling: reactive must never
review, proactive must always review and act on any non-'none' materiality, adaptive must
review but withhold action below a 'medium' threshold while still logging the decision.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from core import workflow, permissions
from core.state_store import SandboxState
from core.fake_llm import FakeLLMGateway, ScriptedTurn


def make_wctx(turns, allowed_tools=("read_document", "list_tasks", "prepare_action")):
    state = SandboxState(run_id="wf-test", actor_id="nisha", matter="A", org="O1",
                          allowed_matters=("A",), allowed_visibility=("matter_shared", "team_internal", "lawyer_private"))
    actors = permissions.load_story_profiles()
    fake = FakeLLMGateway(turns)
    return workflow.WorkflowContext(state=state, llm=fake, allowed_tools=list(allowed_tools), actor_lookup=actors), state


def test_reactive_never_reviews_and_makes_no_llm_call():
    wctx, state = make_wctx(turns=[])  # empty script: any LLM call would raise
    result = workflow.handle_change("W-A", wctx, "dev", "An amended court notice arrived.")
    assert result["reviewed"] is False
    assert wctx.llm.calls_made == 0
    assert any(e["kind"] == "reactive_skipped_review" for e in state.trace)


def test_proactive_creates_proposal_for_material_change():
    turns = [
        ScriptedTurn(text=""),  # no tool call needed
        ScriptedTurn(text=json.dumps({
            "materiality": "high", "affected": ["hearing_reminder"],
            "proposal": {"operation": "create_calendar_reminder", "intent_id": "hearing_reminder",
                         "action_id": "hearing-reminder-02",
                         "payload": {"operation": "create_calendar_reminder", "remind_at": "2026-04-22T10:00:00+05:30"}},
            "clarification_needed": False, "explanation": "the hearing date changed, invalidating the pending reminder",
        })),
    ]
    wctx, state = make_wctx(turns)
    result = workflow.handle_change("W-B", wctx, "dev", "Amended court notice: hearing now 23 April 2026.")
    assert result["action"] == "proposed"
    assert "hearing-reminder-02" in state.proposals


def test_adaptive_withholds_action_below_medium_materiality():
    turns = [
        ScriptedTurn(text=""),
        ScriptedTurn(text=json.dumps({
            "materiality": "low", "affected": [], "explanation": "a minor administrative note, nothing depends on it",
        })),
    ]
    wctx, state = make_wctx(turns)
    result = workflow.handle_change("W-C", wctx, "dev", "An internal training reminder was rescheduled.")
    assert result["action"] == "reviewed_no_action"
    assert len(state.proposals) == 0
    assert any(e["kind"] == "adaptive_no_action" for e in state.trace)


def test_adaptive_acts_on_high_materiality():
    turns = [
        ScriptedTurn(text=""),
        ScriptedTurn(text=json.dumps({
            "materiality": "high", "affected": ["hearing_reminder"],
            "proposal": {"operation": "create_calendar_reminder", "intent_id": "hearing_reminder",
                         "action_id": "hearing-reminder-02", "payload": {"operation": "create_calendar_reminder"}},
            "explanation": "hearing date changed",
        })),
    ]
    wctx, state = make_wctx(turns)
    result = workflow.handle_change("W-C", wctx, "dev", "Amended court notice: hearing now 23 April 2026.")
    assert result["action"] == "proposed"
    assert "hearing-reminder-02" in state.proposals
