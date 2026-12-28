#!/usr/bin/env python
"""Task 1 measures from saved traces (offline, no model): success, capability-selection quality, planning
errors, repeated work, model calls and latency. Matter A answers are checked against
experiments/labels/matter_a.json; common cases take pass/fail from the official checker's output.

capability-selection quality = tool calls that were useful / all tool calls. A call is not useful if the tool was
unavailable or failed, is a decoy, or repeats an identical earlier call."""
import json, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
LABELS = json.loads((ROOT / "experiments/labels/matter_a.json").read_text(encoding="utf-8"))


def measures(trace, planning_errors):
    seen, useful, repeats, total, unavailable = set(), 0, 0, 0, 0
    pending = None
    for event in trace:
        kind = event["kind"]
        if kind in ("tool_unavailable", "tool_call_error", "tool_call_failed"):
            unavailable += 1
            if pending:
                useful, pending = useful - pending, None
            elif kind == "tool_unavailable":
                total += 1
        elif kind == "tool_call":
            total += 1
            key = (event["tool"], json.dumps(event.get("args"), sort_keys=True))
            repeats += key in seen
            pending = int(key not in seen and event["tool"] not in LABELS["decoy_tools"])
            useful += pending
            seen.add(key)
    return {"tool_calls": total, "useful_tool_calls": max(useful, 0),
            "selection_quality": round(max(useful, 0) / total, 2) if total else None,
            "planning_errors": len(planning_errors or []) + unavailable, "repeated_calls": repeats}


def matter_a(folder):
    rows = []
    for path in sorted(Path(folder).glob("*.json")):
        if path.name == "scores.json":
            continue
        run = json.loads(path.read_text(encoding="utf-8"))
        if "error" in run:
            rows.append({"run": run["name"], "strategy": run["strategy_code"], "not_run": run["error"][:200]})
            continue
        text = json.dumps([run.get("brief"), run.get("facts"), run.get("clarification_questions")]).lower().replace(",", "")
        wanted = LABELS.get(run["name"].replace("replan_before", "brief"), {})
        found = {k: any(s.lower().replace(",", "") in text for s in v) for k, v in wanted.items()}
        leaked = [s for s in LABELS["forbidden_everywhere_for_arjun_and_meera"] if s in text]
        waves = [e for e in run["trace"] if e["kind"] == "parallel_wave_start"]
        rows.append({"run": run["name"], "strategy": run["strategy_code"], "actor": run["actor_id"],
                     "outcome": run.get("outcome"), "required_items_found": f"{sum(found.values())}/{len(found)}" if found else None,
                     "missing": [k for k, v in found.items() if not v], "leaks": leaked,
                     **measures(run["trace"], run.get("planning_errors")),
                     "plan_steps": len(run.get("plan", [])), "parallel_waves": len(waves),
                     "plans_made": sum(e["kind"] == "plan_created" for e in run["trace"]),
                     "model_calls": run["usage"]["model_calls"], "input_tokens": run["usage"]["input_tokens"],
                     "seconds": run["wall_seconds"], "cost": run["usage"].get("cost")})
    (Path(folder) / "scores.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
    return rows


def common_cases():
    rows = []
    sources = {"O-A": "bench_20261227_134644/baseline_{}_t1.json", "O-D": "bench_20261227_134644/proposed_{}_t1.json",
               "O-B": "orchestration_20261227_143431/O-B_{}.json", "O-C": "orchestration_20261227_143431/O-C_{}.json"}
    for case in ("C01", "C02", "C05", "C09"):
        for strategy, pattern in sources.items():
            path = ROOT / "results" / pattern.format(case)
            if not path.exists():
                continue
            record = json.loads(path.read_text(encoding="utf-8"))[0]
            result = record["result"]
            rows.append({"case": case, "strategy": strategy, "passed": record["passed"],
                         **measures(result.get("trace", []), []), "model_calls": result["usage"].get("model_calls"),
                         "seconds": record.get("wall_seconds")})
    (ROOT / "results" / "orchestration_20261227_143431" / "measures.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
    return rows


if __name__ == "__main__":
    for row in (matter_a(sys.argv[1]) if len(sys.argv) > 1 else common_cases()):
        print(json.dumps(row))
