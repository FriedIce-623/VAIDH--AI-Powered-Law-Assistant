#!/usr/bin/env python
"""Single-agent baseline adapter (O-A, no planning, no experiential memory layer beyond the
flat kv store). Run from common/: python check.py --agent python ../baseline.py <case.json>
Matches docs/BENCHMARK_GUIDE.md's adapter contract exactly; shares all plumbing with agent.py
via adapters/common_adapter.py — only the orchestration strategy differs.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from adapters.common_adapter import run_case
from core.llm_gateway import PRIMARY
import json


def main():
    if len(sys.argv) < 2:
        print("usage: baseline.py <case.json>", file=sys.stderr)
        sys.exit(2)
    case_path = sys.argv[-1]
    try:
        result = run_case(case_path, orch_strategy="O-A", model_config=PRIMARY)
        print(json.dumps(result, default=str))
    except Exception as exc:
        print(f"baseline adapter error: {exc}", file=sys.stderr)
        print(json.dumps({
            "outcome": "failed", "facts": {}, "state": {}, "evidence_ids": [], "rejected_evidence_ids": [],
            "policy_violations": 0, "trace": [], "usage": {"model_calls": 0, "tool_calls": 0, "error": str(exc)},
        }))
        sys.exit(1)


if __name__ == "__main__":
    main()
