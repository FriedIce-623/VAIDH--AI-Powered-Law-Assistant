#!/usr/bin/env python
"""Task 5: static vs manual vs automatically optimised prompt, with the regression gate from core/optimizer.py.
Development: C04, C05. Regression: C02, C08, C12. Final (frozen, never fed to the optimiser): S01, S02."""
import json
from bench_util import ROOT, new_dir, run_case, common_cases, COMMON_EXPECTED
from core import optimizer
from core.llm_gateway import LLMGateway, UsageTracker, PRIMARY

out = new_dir("prompts")
cases = common_cases()
stress = {c["id"]: c for c in json.loads((ROOT / "experiments/stress/cases.json").read_text(encoding="utf-8"))}
dev = [dict(cases[c]) for c in ("C04", "C05")]
regression = [dict(cases[c]) for c in ("C02", "C08", "C12")]
cache, versions = {}, []


def tag(addendum):
    if addendum not in versions:
        versions.append(addendum)
    return f"v{versions.index(addendum)}"


def run_fn(case, addendum, expected=COMMON_EXPECTED):
    key = (case["id"], addendum)
    if key not in cache:
        clean = {k: v for k, v in case.items() if k != "summary"}
        row, res = run_case(out, tag(addendum), clean, expected, env={"VAIDH_PROMPT_ADDENDUM": addendum})
        cache[key] = row["passed"]
        # What the optimiser may see: the goal, the agent's own answer and which checks failed (no expected values).
        case["summary"] = (f"goal: {case['goal']} | outcome: {row['outcome']} | agent said: "
                           f"{res.get('brief', '')[:300]} | failed checks: {row['failed_checks']}")
    return cache[key]


assert tag("") == "v0"
assert tag(optimizer.MANUAL_ADDENDUM) == "v1"
llm = LLMGateway(model_config=PRIMARY, usage=UsageTracker())
report = optimizer.propose_test_and_gate(llm, dev, regression, run_fn).as_dict()
rollback = optimizer.verify_rollback_gate_rejects_degradation(regression, run_fn)
chosen = report["candidate_addendum"] or ""
final = {}
for name, addendum in (("static", ""), ("manual", optimizer.MANUAL_ADDENDUM), ("automatic", chosen)):
    final[name] = {cid: run_fn(dict(case), addendum, ROOT / "experiments/stress/expected.json")
                   for cid, case in stress.items()}
    final[name]["tag"] = tag(addendum)
(out / "report.json").write_text(json.dumps({
    "optimisation": report, "rollback_check": rollback, "final_stress_cases": final,
    "prompt_versions": {f"v{i}": v for i, v in enumerate(versions)},
    "proposal_usage": llm.usage.as_dict()}, indent=2), encoding="utf-8")
print(json.dumps({"accepted": report["accepted"], "reason": report["reason"], "rollback": rollback, "final": final}))
print("saved to", out)
