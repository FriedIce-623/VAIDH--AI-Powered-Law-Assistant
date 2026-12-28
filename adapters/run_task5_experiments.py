"""Task 5's experiment runner: the full 36 common-case runs, the orchestration-strategy
ablation, and the reduced-budget comparison — all logged to results/results.csv via the one
shared writer (core/results_logging.py). This is READY TO RUN but requires GEMINI_API_KEY;
it performs genuine model calls and must not be treated as having produced results until
actually executed (see README.md's status section for what has and hasn't been run).

Usage:
    python adapters/run_task5_experiments.py --full36       # 12 baseline + 12 proposed + 6 repeats x2
    python adapters/run_task5_experiments.py --ablation     # O-D vs O-C on 2 matched cases
    python adapters/run_task5_experiments.py --reduced-budget
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Optional

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from core import config, results_logging as rl
from core.llm_gateway import PRIMARY
from adapters.common_adapter import run_case

ALL_CASE_IDS = [f"C{i:02d}" for i in range(1, 13)]
REPEAT_CASE_IDS = ["C10", "C12"]


def _case_path(case_id: str) -> Path:
    path = config.ROOT / "common" / "cases.json"
    cases = json.loads(path.read_text(encoding="utf-8"))
    case = next(c for c in cases if c["id"] == case_id)
    tmp = config.RUNS_DIR / f"_case_{case_id}.json"
    tmp.write_text(json.dumps(case), encoding="utf-8")
    return tmp


def _run_and_log(case_id: str, strategy: str, approach_label: str, trial: int,
                  experiment_id: str, changed_component: str = "", budget=None) -> Optional[dict]:
    """A single case's failure (quota, transient network, genuine bug) must not abort the rest
    of the batch — it's logged as an explicit error row (never silently dropped) and the run
    continues, matching 'report incomplete implementations and unsuccessful experiments
    honestly' rather than letting one bad call erase 30+ other real results."""
    path = _case_path(case_id)
    # Must include approach_label: baseline and proposed share (experiment_id, case_id, trial),
    # so without it their trace files collide on the same path and the second write silently
    # overwrites the first (found live during the first full-36 run — results.csv metrics were
    # unaffected since they're logged before the overwrite, but the baseline's raw trace for
    # several main-sweep cases was lost; this fix prevents it for every run from here on).
    run_id = f"{experiment_id}-{case_id}-{approach_label}-{trial}-{time.time_ns()}"  # never overwrite a trace
    try:
        result = run_case(str(path), orch_strategy=strategy, model_config=PRIMARY, run_id=run_id)
    except Exception as exc:
        print(f"  [FAILED] {case_id} {approach_label} trial={trial}: {exc}", file=sys.stderr)
        rl.append_row({
            "experiment_id": experiment_id, "task": "task5_common_benchmark", "approach": approach_label,
            "case_id": case_id, "trial": trial, "metric_name": "run_error", "metric_value": str(exc)[:300],
            "changed_component": changed_component, "budget": budget,
        })
        return None
    trace_path = config.RUNS_DIR / f"{run_id}.json"
    trace_path.write_text(json.dumps(result, indent=2, default=str), encoding="utf-8")
    rows = rl.rows_from_adapter_result(experiment_id=experiment_id, task="task5_common_benchmark",
                                        approach=approach_label, case_id=case_id, trial=trial, result=result,
                                        raw_trace_path=str(trace_path), changed_component=changed_component,
                                        budget=budget)
    rl.append_rows(rows)
    print(f"  [OK] {case_id} {approach_label} trial={trial}: outcome={result.get('outcome')} "
          f"calls={result.get('usage', {}).get('model_calls')}")
    return result


def run_full_36() -> None:
    """12 baseline + 12 proposed + 3x C10 + 3x C12 for each system = 36 runs."""
    for case_id in ALL_CASE_IDS:
        _run_and_log(case_id, "O-A", "baseline_single_agent", trial=1, experiment_id="common_main")
        _run_and_log(case_id, "O-D", "proposed_adaptive_reflective", trial=1, experiment_id="common_main")
    for case_id in REPEAT_CASE_IDS:
        for trial in range(1, 4):
            _run_and_log(case_id, "O-A", "baseline_single_agent", trial=trial, experiment_id="common_repeat")
            _run_and_log(case_id, "O-D", "proposed_adaptive_reflective", trial=trial, experiment_id="common_repeat")
    print(f"Logged full 36-run matrix to {rl.RESULTS_CSV_PATH}")


def run_ablation(matched_cases=("C09", "C05")) -> None:
    """Component ablation: O-D's reflective/replanning layer removed (-> O-C) on matched cases."""
    for case_id in matched_cases:
        _run_and_log(case_id, "O-D", "proposed_full", trial=1, experiment_id="ablation_reflective",
                      changed_component="none (full proposed system)")
        _run_and_log(case_id, "O-C", "proposed_minus_reflective", trial=1, experiment_id="ablation_reflective",
                      changed_component="reflective/replanning layer removed")
    print(f"Logged ablation comparison to {rl.RESULTS_CSV_PATH}")


def run_reduced_budget(matched_cases=("C09", "C05"), reduced_max_model_calls=5) -> None:
    for case_id in matched_cases:
        _run_and_log(case_id, "O-D", "proposed_full_budget", trial=1, experiment_id="reduced_budget",
                      budget="max_model_calls=20 (declared case limit)")
        path = _case_path(case_id)
        case = json.loads(path.read_text(encoding="utf-8"))
        case["limits"]["max_model_calls"] = reduced_max_model_calls
        path.write_text(json.dumps(case), encoding="utf-8")
        try:
            result = run_case(str(path), orch_strategy="O-D", model_config=PRIMARY,
                               run_id=f"reduced_budget-{case_id}-{time.time_ns()}")
        except Exception as exc:
            print(f"  [FAILED] {case_id} reduced-budget: {exc}", file=sys.stderr)
            rl.append_row({"experiment_id": "reduced_budget", "task": "task5_common_benchmark",
                            "approach": "proposed_reduced_budget", "case_id": case_id, "trial": 1,
                            "metric_name": "run_error", "metric_value": str(exc)[:300],
                            "budget": f"max_model_calls={reduced_max_model_calls}"})
            continue
        rows = rl.rows_from_adapter_result(experiment_id="reduced_budget", task="task5_common_benchmark",
                                            approach="proposed_reduced_budget", case_id=case_id, trial=1,
                                            result=result, budget=f"max_model_calls={reduced_max_model_calls}")
        rl.append_rows(rows)
    print(f"Logged reduced-budget comparison to {rl.RESULTS_CSV_PATH}")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--full36", action="store_true")
    parser.add_argument("--ablation", action="store_true")
    parser.add_argument("--reduced-budget", action="store_true")
    args = parser.parse_args()
    if args.full36:
        run_full_36()
    if args.ablation:
        run_ablation()
    if args.reduced_budget:
        run_reduced_budget()
    if not (args.full36 or args.ablation or args.reduced_budget):
        parser.print_help()
