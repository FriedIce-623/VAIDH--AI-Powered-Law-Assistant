#!/usr/bin/env python
"""Proposed-system adapter (O-D adaptive/reflective orchestration — planning, parallel
fan-out, replanning and stop/defer/clarify over the same tools/state/permission gate as
baseline.py). Run from common/: python check.py --agent python ../agent.py <case.json>
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from adapters.common_adapter import run_case
from core.llm_gateway import PRIMARY
import json


def main():
    if len(sys.argv) < 2:
        print("usage: agent.py <case.json>", file=sys.stderr)
        sys.exit(2)
    case_path = sys.argv[-1]
    try:
        result = run_case(case_path, orch_strategy="O-D", model_config=PRIMARY)
        print(json.dumps(result, default=str))
    except Exception as exc:
        print(f"agent adapter error: {exc}", file=sys.stderr)
        print(json.dumps({
            "outcome": "failed", "facts": {}, "state": {}, "evidence_ids": [], "rejected_evidence_ids": [],
            "policy_violations": 0, "trace": [], "usage": {"model_calls": 0, "tool_calls": 0, "error": str(exc)},
        }))
        sys.exit(1)


if __name__ == "__main__":
    main()
