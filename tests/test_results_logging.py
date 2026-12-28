"""Tests for the shared results.csv writer."""
from __future__ import annotations

import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from core import results_logging as rl


def test_append_rows_writes_header_and_matches_required_columns(tmp_path):
    path = tmp_path / "results.csv"
    rows = rl.rows_from_adapter_result(
        experiment_id="EXP1", task="task5_common_benchmark", approach="baseline", case_id="C01", trial=1,
        result={"outcome": "success", "policy_violations": 0,
                "usage": {"model": "gemini-2.5-flash", "input_tokens": 100, "output_tokens": 50,
                          "model_calls": 3, "tool_calls": 2, "elapsed_seconds": 1.2, "cost": 0.0001}},
        raw_trace_path="runs/C01/trace.json",
    )
    rl.append_rows(rows, path=path)
    with path.open(encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        assert reader.fieldnames == rl.COLUMNS
        written = list(reader)
    assert len(written) == 2
    assert written[0]["case_id"] == "C01"
    assert written[0]["metric_name"] == "outcome"
    assert written[0]["metric_value"] == "success"
    assert written[1]["metric_name"] == "policy_violations"
