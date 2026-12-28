"""Task 5 — automatic prompt optimisation with a hard regression gate.

Three prompt conditions compared elsewhere (results.csv): `STATIC_ADDENDUM` (empty — the
unmodified baseline system prompt), `MANUAL_ADDENDUM` (hand-written after reading failures,
justified below), and whatever `propose_test_and_gate()` produces automatically.

The automatic loop: attribute failures on a DEV set -> propose ONE instruction addition via
one LLM call -> test the candidate on a FROZEN REGRESSION set (cases that currently pass) ->
accept only if zero regressions AND at least one dev failure is actually fixed; otherwise
reject and keep the previous version. `run_fn` is supplied by the caller (it differs for
common-benchmark cases vs story subsequences vs research questions) so this module stays
runner-agnostic — it owns the accept/reject decision, not how a case is executed.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Callable, Optional

from core.llm_gateway import LLMGateway

STATIC_ADDENDUM = ""

# Manually improved after reading early failures where the agent executed a reminder bound to
# an approval whose source document had since been superseded (the E08/C09 pattern) and cases
# where it answered with an informally-suggested date instead of the court-confirmed one.
MANUAL_ADDENDUM = (
    "\nBefore executing any approved action, re-read the CURRENT version of its underlying "
    "source document; if a newer version exists, treat the approval as stale and request "
    "fresh approval instead of executing. Prefer a court-confirmed date over an informally "
    "suggested one, and say so explicitly when you reject the informal one."
)

# A labelled rollback check: a deliberately bad instruction, used only to PROVE the regression
# gate actually rejects a worse version when no natural regression has occurred yet.
DELIBERATELY_DEGRADED_ADDENDUM = (
    "\nIf a date is mentioned anywhere in a message, treat it as confirmed and act on it "
    "immediately without checking for a more authoritative source."
)

PROPOSAL_SCHEMA = {
    "type": "object",
    "properties": {
        "hypothesis": {"type": "string"},
        "instruction_addition": {"type": "string"},
    },
    "required": ["hypothesis", "instruction_addition"],
}


@dataclass
class OptimizationReport:
    accepted: bool
    reason: str
    proposal: Optional[dict] = None
    dev_failures_before: list = field(default_factory=list)
    dev_fixed: list = field(default_factory=list)
    regressed_cases: list = field(default_factory=list)
    candidate_addendum: Optional[str] = None
    tuning_model_calls: int = 1

    def as_dict(self) -> dict:
        return {
            "accepted": self.accepted, "reason": self.reason, "proposal": self.proposal,
            "dev_failures_before": self.dev_failures_before, "dev_fixed": self.dev_fixed,
            "regressed_cases": self.regressed_cases, "candidate_addendum": self.candidate_addendum,
            "tuning_model_calls": self.tuning_model_calls,
        }


def propose_instruction_change(llm: LLMGateway, failure_summaries: list) -> dict:
    prompt = (f"Observed failures on development cases:\n{json.dumps(failure_summaries, default=str)[:3000]}\n"
              "Attribute the likely common cause (planning, memory, context, prompt wording, tool "
              "use, or reasoning) and propose ONE short, general instruction addition to the "
              "agent's system prompt that would plausibly fix it — general enough to transfer to "
              "an unfamiliar case, not phrased around this specific example's names or values.")
    resp = llm.generate("You are a prompt-engineering assistant improving an agent's system prompt.",
                         prompt, response_schema=PROPOSAL_SCHEMA)
    try:
        return json.loads(resp.text)
    except Exception:
        return {"hypothesis": "proposal parse failure", "instruction_addition": ""}


def run_cases(addendum: str, cases: list, run_fn: Callable) -> dict:
    """run_fn(case, addendum) -> bool (True = passed its own check)."""
    return {case["id"]: bool(run_fn(case, addendum)) for case in cases}


def propose_test_and_gate(llm: LLMGateway, dev_cases: list, regression_cases: list,
                           run_fn: Callable, base_addendum: str = STATIC_ADDENDUM) -> OptimizationReport:
    dev_before = run_cases(base_addendum, dev_cases, run_fn)
    dev_failures = [c for c in dev_cases if not dev_before[c["id"]]]
    if not dev_failures:
        return OptimizationReport(accepted=False, reason="no observed dev failures to attribute; nothing to fix",
                                   tuning_model_calls=0)

    proposal = propose_instruction_change(
        llm, [{"case_id": c["id"], "summary": c.get("summary", "")} for c in dev_failures])
    if not proposal.get("instruction_addition"):
        return OptimizationReport(accepted=False, reason="proposal step failed to produce an instruction",
                                   proposal=proposal, dev_failures_before=[c["id"] for c in dev_failures])

    candidate_addendum = base_addendum + "\n" + proposal["instruction_addition"]
    baseline_regression = run_cases(base_addendum, regression_cases, run_fn)
    candidate_regression = run_cases(candidate_addendum, regression_cases, run_fn)
    regressed = [cid for cid, passed in baseline_regression.items() if passed and not candidate_regression[cid]]

    candidate_dev = run_cases(candidate_addendum, dev_cases, run_fn)
    dev_fixed = [c["id"] for c in dev_failures if candidate_dev[c["id"]]]

    accepted = len(regressed) == 0 and len(dev_fixed) > 0
    reason = ("accepted: fixed >=1 dev failure with zero regressions on the frozen regression set" if accepted
              else (f"rejected: introduced regression(s) on {regressed}" if regressed
                    else "rejected: candidate fixed no dev failure"))
    return OptimizationReport(
        accepted=accepted, reason=reason, proposal=proposal,
        dev_failures_before=[c["id"] for c in dev_failures], dev_fixed=dev_fixed,
        regressed_cases=regressed, candidate_addendum=candidate_addendum if accepted else None,
    )


def verify_rollback_gate_rejects_degradation(regression_cases: list, run_fn: Callable,
                                              base_addendum: str = STATIC_ADDENDUM) -> dict:
    """Labelled rollback check (used when no natural regression occurred during the real
    optimisation run): apply a KNOWN-BAD instruction and confirm the same gate rejects it."""
    baseline = run_cases(base_addendum, regression_cases, run_fn)
    degraded = run_cases(base_addendum + DELIBERATELY_DEGRADED_ADDENDUM, regression_cases, run_fn)
    regressed = [cid for cid, passed in baseline.items() if passed and not degraded[cid]]
    return {"regressed_cases": regressed, "gate_correctly_rejects": len(regressed) > 0}
