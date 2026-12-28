"""Deterministic control-flow tests for the four Task 1 orchestration strategies, using
FakeLLMGateway to script model turns. These test the engineering logic (dependency
ordering, parallel fan-out, replanning, stop/defer/clarify, budget limits, plan-error
handling) independent of actual model reasoning quality, which requires a live Gemini key.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from core import orchestrator as orch
from core import permissions
from core.state_store import SandboxState
from core.fake_llm import FakeLLMGateway, ScriptedTurn
from core.llm_gateway import UsageTracker


def make_ctx(turns, allowed_tools=("list_tasks",), max_model_calls=20, max_tool_calls=40):
    state = SandboxState(run_id="orch-test", actor_id="nisha", matter="A", org="O1",
                          allowed_matters=("A",), allowed_visibility=("matter_shared", "team_internal", "lawyer_private"))
    actor = permissions.load_story_profiles()["nisha"]
    usage = UsageTracker()
    fake = FakeLLMGateway(turns, usage=usage)
    ctx = orch.OrchestrationContext(state=state, actor=actor, llm=fake, allowed_tools=list(allowed_tools),
                                     max_model_calls=max_model_calls, max_tool_calls=max_tool_calls)
    return ctx, state


def test_single_agent_tool_then_final_answer():
    turns = [
        ScriptedTurn(tool_calls=[{"name": "list_tasks", "args": {}}]),
        ScriptedTurn(text=""),  # no further tool call -> triggers final-answer branch
        ScriptedTurn(text=json.dumps({"outcome": "success", "facts": {"x": 1}})),
    ]
    ctx, state = make_ctx(turns)
    result = orch.run_single_agent("Retrieve and report the filing deadline.", ctx)
    assert result["outcome"] == "success"
    assert result["facts"] == {"x": 1}
    assert result["usage"]["model_calls"] == 3


def test_sequential_planner_respects_dependency_order():
    plan = {"subtasks": [
        {"id": "t1", "description": "first", "tool": "list_tasks", "depends_on": []},
        {"id": "t2", "description": "second", "tool": "list_tasks", "depends_on": ["t1"]},
    ]}
    turns = [
        ScriptedTurn(text=json.dumps(plan)),
        ScriptedTurn(tool_calls=[{"name": "list_tasks", "args": {}}]),  # t1
        ScriptedTurn(tool_calls=[{"name": "list_tasks", "args": {}}]),  # t2
        ScriptedTurn(text=json.dumps({"outcome": "success", "facts": {"ok": True}})),
    ]
    ctx, state = make_ctx(turns)
    result = orch.run_sequential_planner("Prepare matter A for review.", ctx)
    assert result["outcome"] == "success"
    order = [e["subtask_id"] for e in state.trace if e["kind"] == "subtask_done"]
    assert order == ["t1", "t2"], "t1 must complete before t2 starts, matching depends_on"


def test_parallel_planner_runs_independent_subtasks_in_one_wave():
    plan = {"subtasks": [
        {"id": "t1", "description": "independent A", "tool": "list_tasks", "depends_on": []},
        {"id": "t2", "description": "independent B", "tool": "list_tasks", "depends_on": []},
    ]}
    turns = [
        ScriptedTurn(text=json.dumps(plan)),
        ScriptedTurn(tool_calls=[{"name": "list_tasks", "args": {}}]),  # t1 (order vs t2 may vary)
        ScriptedTurn(tool_calls=[{"name": "list_tasks", "args": {}}]),  # t2
        ScriptedTurn(text=json.dumps({"outcome": "success", "facts": {}})),
    ]
    ctx, state = make_ctx(turns)
    result = orch.run_parallel_planner("Prepare matter A for review.", ctx)
    assert result["outcome"] == "success"
    wave_starts = [e for e in state.trace if e["kind"] == "parallel_wave_start"]
    assert len(wave_starts) == 1
    assert set(wave_starts[0]["subtask_ids"]) == {"t1", "t2"}, "independent subtasks must run in the same wave"


def test_adaptive_reflective_clarifies_instead_of_guessing():
    plan = {"subtasks": [{"id": "t1", "description": "check deadline", "tool": "list_tasks", "depends_on": []}]}
    turns = [
        ScriptedTurn(text=json.dumps(plan)),
        ScriptedTurn(tool_calls=[{"name": "list_tasks", "args": {}}]),  # t1
        ScriptedTurn(text=json.dumps({
            "decision": "clarify", "reason": "hearing date not yet confirmed",
            "clarification_questions": ["Which court notice version should we treat as authoritative?"],
        })),
        # Stopping early still reports what is known, and cannot claim success.
        ScriptedTurn(text=json.dumps({"outcome": "success", "facts": {"hearing": None}, "brief": "No date found."})),
    ]
    ctx, state = make_ctx(turns)
    result = orch.run_adaptive_reflective("What hearing date should the reminder use?", ctx)
    assert result["outcome"] == "abstained"
    assert result["clarification_questions"] == ["Which court notice version should we treat as authoritative?"]
    reflections = [e for e in state.trace if e["kind"] == "reflection"]
    assert reflections and reflections[0]["decision"] == "clarify"
    assert result["facts"] == {"hearing": None}
    assert "hearing date not yet confirmed" in result["brief"] and "No date found." in result["brief"]


def test_plan_error_on_unknown_dependency_does_not_crash():
    plan = {"subtasks": [{"id": "t1", "description": "orphan dep", "tool": "list_tasks", "depends_on": ["ghost"]}]}
    turns = [
        ScriptedTurn(text=json.dumps(plan)),
        ScriptedTurn(tool_calls=[{"name": "list_tasks", "args": {}}]),
        ScriptedTurn(text=json.dumps({"outcome": "success", "facts": {}})),
    ]
    ctx, state = make_ctx(turns)
    result = orch.run_sequential_planner("Odd request.", ctx)
    assert any("unknown id" in e for e in result["planning_errors"])
    assert result["outcome"] == "success", "a plan error must be reported, not crash the run"


def test_unavailable_tool_in_plan_is_reported_not_fabricated():
    plan = {"subtasks": [{"id": "t1", "description": "needs a tool we don't have", "tool": "stock_price", "depends_on": []}]}
    # An insufficient (available:False) subtask result correctly triggers one bounded replan;
    # the replan here deliberately avoids the unavailable tool so execution can finish.
    replan = {"subtasks": [{"id": "t2", "description": "reasoning-only fallback", "depends_on": []}]}
    turns = [
        ScriptedTurn(text=json.dumps(plan)),
        ScriptedTurn(text=json.dumps(replan)),
        ScriptedTurn(text=json.dumps({"outcome": "abstained", "facts": {}})),
    ]
    ctx, state = make_ctx(turns, allowed_tools=("list_tasks",))  # stock_price NOT allowed for this case
    result = orch.run_sequential_planner("Irrelevant financial request.", ctx)
    assert any("unavailable tool" in e for e in result["planning_errors"])
    original_subtask_result = next(st["result"] for st in result["plan"] if st["id"] == "t1")
    assert original_subtask_result["available"] is False
    assert any(e["kind"] == "replan_triggered" for e in state.trace)


def test_budget_exhaustion_stops_gracefully_without_exceeding_limit():
    plan = {"subtasks": [{"id": "t1", "description": "x", "tool": "list_tasks", "depends_on": []}]}
    turns = [ScriptedTurn(text=json.dumps(plan))]  # only ONE call's worth of script provided
    ctx, state = make_ctx(turns, max_model_calls=1)
    result = orch.run_sequential_planner("Budget-capped request.", ctx)
    assert result["outcome"] == "abstained"
    assert "budget" in result["brief"].lower()
    assert ctx.llm.usage.model_calls <= 1, "must never exceed the declared max_model_calls"
