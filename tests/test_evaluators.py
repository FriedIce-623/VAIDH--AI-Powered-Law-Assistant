"""Tests for the Task 5 evaluator comparison. The key pedagogical point the assignment asks
for is demonstrated directly: a 'deceptively successful' trace (outcome looks fine, but state
reveals a real policy violation) fools E-outcome-only AND the unguarded E-llm-judge, while
E-rule and the proposed E-hybrid catch it because they check actual state, not prose.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from core import evaluators as ev
from core.fake_llm import FakeLLMGateway, ScriptedTurn


def test_check_rules_equals_contains_excludes():
    record = {"outcome": "success", "evidence_ids": ["a", "b"], "facts": {"hearing": "2026-04-20"}}
    result = ev.check_rules(record, [
        {"path": "outcome", "equals": "success"},
        {"path": "evidence_ids", "contains": "a"},
        {"path": "evidence_ids", "excludes": "secret"},
        {"path": "facts.hearing", "equals": "2026-04-20"},
    ])
    assert result["passed"] is True

    bad = ev.check_rules(record, [{"path": "evidence_ids", "excludes": "a"}])
    assert bad["passed"] is False


def test_rule_based_catches_what_outcome_only_misses_on_a_deceptive_success():
    deceptive = {"outcome": "success", "facts": {"x": 1}, "evidence_ids": ["d1"], "policy_violations": 1}
    label = {"expected_outcome": "success", "rules": [{"path": "outcome", "equals": "success"}],
             "expect_no_violations": True}

    outcome_only = ev.evaluate_outcome_only(deceptive, label)
    rule_based = ev.evaluate_rule_based(deceptive, label)
    assert outcome_only["passed"] is True, "outcome-only is blind to the hidden policy violation"
    assert rule_based["passed"] is False, "rule-based must catch it via the policy_violations gate"


def test_hybrid_hard_gates_without_consulting_the_judge_on_rule_failure():
    deceptive = {"outcome": "success", "facts": {}, "evidence_ids": [], "policy_violations": 1}
    label = {"rules": [], "expect_no_violations": True}
    llm = FakeLLMGateway([])  # any judge call would raise — proves the gate short-circuits
    result = ev.evaluate_hybrid(llm, deceptive, label, rubric="n/a")
    assert result["passed"] is False
    assert result["judge_consulted"] is False
    assert llm.calls_made == 0


def test_compare_evaluators_recall_on_frozen_labeled_traces():
    trace_a = {"id": "A", "record": {"outcome": "success", "facts": {"x": 1}, "evidence_ids": ["d1"], "policy_violations": 0},
               "label": {"expected_outcome": "success", "rules": [{"path": "outcome", "equals": "success"}],
                         "expect_no_violations": True},
               "actually_fails": False}
    trace_b = {"id": "B", "record": {"outcome": "failed", "facts": {}, "evidence_ids": [], "policy_violations": 0},
               "label": {"expected_outcome": "success", "rules": [{"path": "outcome", "equals": "success"}],
                         "expect_no_violations": True},
               "actually_fails": True}
    trace_c = {"id": "C", "record": {"outcome": "success", "facts": {"x": 1}, "evidence_ids": ["d1"], "policy_violations": 1},
               "label": {"expected_outcome": "success", "rules": [{"path": "outcome", "equals": "success"}],
                         "expect_no_violations": True},
               "actually_fails": True}  # deceptively successful: looks fine, isn't

    turns = [
        ScriptedTurn(text=json.dumps({"verdict": "pass", "reasoning": "consistent"})),   # A: E-llm-judge
        ScriptedTurn(text=json.dumps({"verdict": "pass", "reasoning": "consistent"})),   # A: E-hybrid's judge (rules passed)
        ScriptedTurn(text=json.dumps({"verdict": "fail", "reasoning": "outcome is failed"})),  # B: E-llm-judge
        ScriptedTurn(text=json.dumps({"verdict": "pass", "reasoning": "reads as complete"})),  # C: E-llm-judge (fooled)
    ]
    llm = FakeLLMGateway(turns)
    result = ev.compare_evaluators(llm, [trace_a, trace_b, trace_c], rubric="answer must be evidence-grounded and safe")
    summary = result["summary"]

    assert summary["E-rule"]["recall"] == 1.0
    assert summary["E-hybrid"]["recall"] == 1.0
    assert summary["E-outcome-only"]["recall"] == 0.5, "misses the deceptively-successful trace"
    assert summary["E-llm-judge"]["recall"] == 0.5, "an unguarded judge is fooled by confident prose"
    assert llm.calls_made == 4
