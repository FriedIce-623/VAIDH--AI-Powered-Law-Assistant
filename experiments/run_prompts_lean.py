#!/usr/bin/env python
"""Task 5 prompt comparison, ordered for a small quota. Static, manual and automatically optimised prompts on
the two frozen stress cases (S01, S02) and two development cases (C04, C05); regression cases C02 and C12;
rollback check with the deliberately degraded prompt. Stops at the first quota error: a run that hit the quota
is recorded as not run, never as a failure."""
import json, sys, time
from bench_util import ROOT, new_dir, run_case, common_cases, COMMON_EXPECTED
from core import optimizer
from core.llm_gateway import LLMGateway, UsageTracker, PRIMARY

out = new_dir("prompts")
STRESS_EXPECTED = ROOT / "experiments/stress/expected.json"
common = common_cases()
stress = {c["id"]: c for c in json.loads((ROOT / "experiments/stress/cases.json").read_text(encoding="utf-8"))}
cache, versions, records = {}, ["", optimizer.MANUAL_ADDENDUM], []
report = {"model": PRIMARY.model_id, "complete": False, "runs": records}


class OutOfQuota(Exception):
    pass


def save():
    report["prompt_versions"] = {f"v{i}": v for i, v in enumerate(versions)}
    (out / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")


# Resume: completed runs on the same model are reused, not repeated.
for earlier in sorted((ROOT / "results").glob("prompts_*/report.json")):
    data = json.loads(earlier.read_text(encoding="utf-8"))
    if data.get("model") != PRIMARY.model_id:
        continue
    for row in data["runs"]:
        if row.get("status") == "run":
            text = data["prompt_versions"][row["label"]]
            if text not in versions:
                versions.append(text)
            row = {**row, "label": f"v{versions.index(text)}", "source": row.get("source") or earlier.parent.name}
            cache[(row["case_id"], text)] = row
            records.append(row)


def run_fn(case, addendum, expected=COMMON_EXPECTED):
    key = (case["id"], addendum)
    if key not in cache:
        if addendum not in versions:
            versions.append(addendum)
        tag = f"v{versions.index(addendum)}"
        clean = {k: v for k, v in case.items() if k != "summary"}
        for attempt in range(3):
            row, res = run_case(out, f"{tag}a{attempt}", clean, expected, env={"VAIDH_PROMPT_ADDENDUM": addendum})
            # No model calls recorded means the agent process died (quota, 503, network): the run did not happen.
            if row["model_calls"] is not None and "RESOURCE_EXHAUSTED" not in json.dumps([row, res.get("trace")]):
                break
            records.append({**row, "label": tag, "passed": None, "status": "not run: no model response"})
            save()
            time.sleep(45)
        else:
            raise OutOfQuota(f"{case['id']} {tag}")
        summary = (f"goal: {case['goal']} | outcome: {row['outcome']} | agent said: "
                   f"{res.get('brief', '')[:300]} | failed checks: {row['failed_checks']}")
        cache[key] = {**row, "label": tag, "status": "run", "summary": summary}
        records.append(cache[key])
        save()
    case["summary"] = cache[key].get("summary", f"goal: {case['goal']} | failed checks: {cache[key]['failed_checks']}")
    return cache[key]["passed"]


try:
    for case in stress.values():  # pairs first, so a quota stop still leaves matched comparisons
        for addendum in ("", optimizer.MANUAL_ADDENDUM):
            run_fn(dict(case), addendum, STRESS_EXPECTED)
    dev = [dict(common["C04"]), dict(common["C05"])]
    regression = [dict(common["C02"]), dict(common["C12"])]
    for case in dev:
        for addendum in ("", optimizer.MANUAL_ADDENDUM):
            run_fn(case, addendum)
    llm = LLMGateway(model_config=PRIMARY, usage=UsageTracker())
    try:
        result = optimizer.propose_test_and_gate(llm, dev, regression, run_fn).as_dict()
    finally:
        report["proposal_usage"] = llm.usage.as_dict()
    report["optimisation"] = result
    save()
    chosen = result["candidate_addendum"] or ""
    for case in stress.values():
        run_fn(dict(case), chosen, STRESS_EXPECTED)
    report["rollback_check"] = optimizer.verify_rollback_gate_rejects_degradation(regression, run_fn)
    report["complete"] = True
except OutOfQuota as exc:
    report["stopped"] = f"quota exhausted at {exc}"
except Exception as exc:
    report["stopped"] = f"error: {str(exc)[:400]}"
save()
print("complete" if report["complete"] else report["stopped"], "| saved to", out)
