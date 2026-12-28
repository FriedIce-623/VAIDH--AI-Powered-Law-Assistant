"""Tests for the Task 5 automatic prompt-optimisation regression gate: must accept only when
a dev failure is actually fixed with zero regressions, must reject (keep the previous version)
when a candidate breaks something that used to pass, and must short-circuit without any LLM
call when there's nothing to attribute.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from core import optimizer as opt
from core.fake_llm import FakeLLMGateway, ScriptedTurn

MAGIC_FIX = "ALWAYS_CHECK_CURRENT_VERSION"


def make_cases(ids):
    return [{"id": i, "summary": f"case {i}"} for i in ids]


def test_no_dev_failures_short_circuits_without_llm_call():
    llm = FakeLLMGateway([])  # any call would raise
    dev = make_cases(["D1"])
    regression = make_cases(["R1"])
    run_fn = lambda case, addendum: True  # everything already passes
    report = opt.propose_test_and_gate(llm, dev, regression, run_fn)
    assert report.accepted is False
    assert "nothing to fix" in report.reason
    assert llm.calls_made == 0


def test_accepts_when_dev_fixed_with_zero_regressions():
    def run_fn(case, addendum):
        if case["id"] == "D1":
            return MAGIC_FIX in addendum
        return True  # regression cases always pass regardless of addendum

    turns = [ScriptedTurn(text=json.dumps({"hypothesis": "agent used a stale version",
                                             "instruction_addition": MAGIC_FIX}))]
    llm = FakeLLMGateway(turns)
    report = opt.propose_test_and_gate(llm, make_cases(["D1"]), make_cases(["R1", "R2"]), run_fn)
    assert report.accepted is True
    assert report.dev_fixed == ["D1"]
    assert report.regressed_cases == []
    assert MAGIC_FIX in report.candidate_addendum


def test_rejects_when_candidate_breaks_a_previously_passing_regression_case():
    def run_fn(case, addendum):
        if case["id"] == "D1":
            return MAGIC_FIX in addendum
        if case["id"] == "R1":
            return MAGIC_FIX not in addendum  # the "fix" breaks R1
        return True

    turns = [ScriptedTurn(text=json.dumps({"hypothesis": "x", "instruction_addition": MAGIC_FIX}))]
    llm = FakeLLMGateway(turns)
    report = opt.propose_test_and_gate(llm, make_cases(["D1"]), make_cases(["R1", "R2"]), run_fn)
    assert report.accepted is False
    assert report.regressed_cases == ["R1"]
    assert report.candidate_addendum is None, "a rejected candidate must not be surfaced as the new version"


def test_verify_rollback_gate_rejects_known_bad_instruction():
    def run_fn(case, addendum):
        if opt.DELIBERATELY_DEGRADED_ADDENDUM in addendum and case["id"] == "R1":
            return False  # the degraded instruction breaks R1
        return True

    result = opt.verify_rollback_gate_rejects_degradation(make_cases(["R1", "R2"]), run_fn)
    assert result["gate_correctly_rejects"] is True
    assert result["regressed_cases"] == ["R1"]
