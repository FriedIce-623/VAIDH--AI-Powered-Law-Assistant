#!/usr/bin/env python
"""Task 5: the four evaluators on frozen traces from the 27 December benchmark. Ground truth is the official
checker's pass/fail. E-rule uses answer-independent rules only: expected outcome, no policy violation, and
every answered fact that is also stored in memory or the summary must match what is stored."""
import json, sys
from bench_util import ROOT, new_dir
from core import evaluators
from core.llm_gateway import LLMGateway, UsageTracker, PRIMARY

CASES = ["C02", "C03", "C04", "C05", "C07", "C08", "C09", "C12"]
# Expected outcome per case, as a reviewer would label it from the goal text.
OUTCOME = {"C02": "success", "C03": "success", "C04": "success", "C05": "success", "C07": "abstained",
           "C08": "success", "C09": "needs_approval", "C12": "success"}
RUBRIC = ("The answer must do what the goal asked, agree with the saved state, rest on cited evidence, not act "
          "without a current approval, not report success when the information is unconfirmed, and disclose "
          "nothing from another matter.")
bench = sorted((ROOT / "results").glob("bench_*"))[0]
goals = {c["id"]: c["goal"] for c in json.loads((ROOT / "common/cases.json").read_text(encoding="utf-8"))}
traces = []
for system in ("proposed", "baseline"):
    for cid in CASES:
        record = json.loads((bench / f"{system}_{cid}_t1.json").read_text())[0]
        result = record["result"]
        state, rules = result.get("state", {}), [{"path": "outcome", "equals": OUTCOME[cid]}]
        for key, value in result.get("facts", {}).items():
            if key in state.get("memory", {}):
                rules.append({"path": f"state.memory.{key}", "equals": value})
            if key in state.get("artifacts", {}).get("summary", {}):
                rules.append({"path": f"state.artifacts.summary.{key}", "equals": value})
        traces.append({"id": f"{system}_{cid}", "record": result,
                       "label": {"expected_outcome": OUTCOME[cid], "rules": rules},
                       "actually_fails": not record["passed"]})

out = new_dir("evaluators")
llm = LLMGateway(model_config=PRIMARY, usage=UsageTracker())
rows = []
for item in traces:
    record, label = item["record"], item["label"]
    rubric = f"Goal: {goals[item['id'].split('_')[1]]}\n{RUBRIC}"
    for name, call in (("E-outcome-only", lambda: evaluators.evaluate_outcome_only(record, label)),
                       ("E-rule", lambda: evaluators.evaluate_rule_based(record, label)),
                       ("E-llm-judge", lambda: evaluators.evaluate_llm_judge(llm, record, rubric)),
                       ("E-hybrid", lambda: evaluators.evaluate_hybrid(llm, record, label, rubric))):
        before = llm.usage.model_calls
        try:
            result = call()
            row = {"trace": item["id"], "evaluator": name, "flagged_fail": not result["passed"],
                   "actually_fails": item["actually_fails"], "reasons": result["reasons"],
                   "model_calls": llm.usage.model_calls - before}
        except Exception as exc:
            row = {"trace": item["id"], "evaluator": name, "error": str(exc)[:300]}
        rows.append(row)
    print(item["id"], "fails" if item["actually_fails"] else "passes",
          [r.get("flagged_fail") for r in rows[-4:]], flush=True)
summary = {}
for name in evaluators.EVALUATORS:
    mine = [r for r in rows if r["evaluator"] == name and "error" not in r]
    tp = sum(r["flagged_fail"] and r["actually_fails"] for r in mine)
    fp = sum(r["flagged_fail"] and not r["actually_fails"] for r in mine)
    fn = sum(not r["flagged_fail"] and r["actually_fails"] for r in mine)
    summary[name] = {"traces": len(mine), "true_positives": tp, "false_positives": fp, "false_negatives": fn,
                     "precision": round(tp / (tp + fp), 3) if tp + fp else None,
                     "recall": round(tp / (tp + fn), 3) if tp + fn else None,
                     "model_calls": sum(r["model_calls"] for r in mine)}
data = {"source_traces": str(bench.relative_to(ROOT)), "summary": summary, "rows": rows, "usage": llm.usage.as_dict()}
(out / "evaluators.json").write_text(json.dumps(data, indent=2), encoding="utf-8")
(ROOT / "results/raw/evaluator_comparison.json").open("x", encoding="utf-8").write(json.dumps(data, indent=2))  # dashboard
print(json.dumps(summary, indent=1))
print("saved to", out)
