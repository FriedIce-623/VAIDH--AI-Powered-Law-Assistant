#!/usr/bin/env python
"""Run one common case through the official checker (new timestamped folder) and print it readably.

    python demo_case.py C02                      # live run: needs GEMINI_API_KEY
    python demo_case.py --show <result.json>     # print a saved checker output, no model calls
"""
import json, subprocess, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def show(path):
    record = json.loads(Path(path).read_text(encoding="utf-8"))[0]
    result = record.get("result", {})
    print(f"\n=== {record['case_id']}: {'PASS' if record.get('passed') else 'FAIL'} (official checker) ===")
    if not record.get("passed"):
        print("failed checks:", record.get("failed_checks") or record.get("error"))
    print("outcome:", result.get("outcome"))
    print("facts:", json.dumps(result.get("facts")))
    print("evidence:", result.get("evidence_ids"), "| policy violations:", result.get("policy_violations"))
    print("saved state:", json.dumps(result.get("state")))
    usage = result.get("usage", {})
    print("usage:", {k: usage.get(k) for k in ("model", "model_calls", "tool_calls", "input_tokens", "output_tokens")})
    print("\ntrace:")
    for i, event in enumerate(result.get("trace", []), 1):
        detail = {k: v for k, v in event.items() if k not in ("kind", "t", "ts", "time", "reply")}
        print(f"  {i:2}. {event.get('kind')}: {json.dumps(detail, default=str)[:110]}")


if __name__ == "__main__":
    if sys.argv[1:2] == ["--show"]:
        show(sys.argv[2])
    else:
        case = sys.argv[1] if len(sys.argv) > 1 else "C02"
        out = ROOT / "results" / f"demo_{time.strftime('%Y%m%d_%H%M%S')}"
        out.mkdir(parents=True, exist_ok=False)
        print(f"running {case} live...", flush=True)
        subprocess.run([sys.executable, "check.py", "--only", case, "--output", str(out / f"{case}.json"),
                        "--agent", sys.executable, str(ROOT / "agent.py")], cwd=ROOT / "common")
        show(out / f"{case}.json")
