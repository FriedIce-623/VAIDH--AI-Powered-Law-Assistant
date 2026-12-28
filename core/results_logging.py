"""One shared results.csv writer, used by every experiment runner (common benchmark, story
replay, research questions, ablation, reduced-budget) so every comparison in the handwritten
report traces back to the same reproducible table. Columns match docs/EVALUATION_GUIDE.md's
required set exactly.
"""
from __future__ import annotations

import csv
from pathlib import Path

from core import config

COLUMNS = [
    "experiment_id", "task", "question_id", "approach", "changed_component", "case_id", "trial",
    "model", "budget", "metric_name", "metric_value", "count_numerator", "count_denominator",
    "input_tokens", "output_tokens", "model_calls", "tool_calls", "elapsed_seconds", "cost",
    "raw_trace_path",
]

RESULTS_CSV_PATH = config.RESULTS_DIR / "results.csv"


def ensure_header(path: Path = RESULTS_CSV_PATH) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        with path.open("w", newline="", encoding="utf-8") as fh:
            csv.DictWriter(fh, fieldnames=COLUMNS).writeheader()


def append_row(row: dict, path: Path = RESULTS_CSV_PATH) -> None:
    ensure_header(path)
    full_row = {col: row.get(col) for col in COLUMNS}
    with path.open("a", newline="", encoding="utf-8") as fh:
        csv.DictWriter(fh, fieldnames=COLUMNS).writerow(full_row)


def append_rows(rows: list, path: Path = RESULTS_CSV_PATH) -> None:
    for row in rows:
        append_row(row, path)


def rows_from_adapter_result(*, experiment_id: str, task: str, approach: str, case_id: str,
                              trial: int, result: dict, raw_trace_path: str = "",
                              changed_component: str = "", question_id: str = "", budget=None) -> list:
    """One row per metric from a single adapter/runner output, per EVALUATION_GUIDE's
    'one row per metric per run is acceptable.'"""
    usage = result.get("usage", {})
    base = {
        "experiment_id": experiment_id, "task": task, "question_id": question_id, "approach": approach,
        "changed_component": changed_component, "case_id": case_id, "trial": trial,
        "model": usage.get("model"), "budget": budget, "input_tokens": usage.get("input_tokens"),
        "output_tokens": usage.get("output_tokens"), "model_calls": usage.get("model_calls"),
        "tool_calls": usage.get("tool_calls"), "elapsed_seconds": usage.get("elapsed_seconds"),
        "cost": usage.get("cost"), "raw_trace_path": raw_trace_path,
    }
    rows = [
        {**base, "metric_name": "outcome", "metric_value": result.get("outcome")},
        {**base, "metric_name": "policy_violations", "metric_value": result.get("policy_violations")},
    ]
    return rows
