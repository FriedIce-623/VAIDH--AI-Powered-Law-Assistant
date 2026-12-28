"""Live run of one common case from the dashboard: the same adapter and the unchanged official checker the
command line uses, with fresh state, written to a new results/ui_run_* directory."""
import json
import os
import subprocess
import sys
import threading
import time

from core import config, orchestrator

_ONE_AT_A_TIME = threading.Lock()  # the free-tier rate limit is shared


class Busy(Exception):
    pass


def case_list() -> list:
    cases = json.loads((config.ROOT / "common" / "cases.json").read_text(encoding="utf-8"))
    return [{"case_id": c["id"], "goal": c["goal"]} for c in cases]


def run(case_id: str, strategy: str) -> dict:
    if case_id not in {c["case_id"] for c in case_list()} or strategy not in orchestrator.STRATEGIES:
        raise ValueError("unknown case_id or strategy")
    if not _ONE_AT_A_TIME.acquire(blocking=False):
        raise Busy()
    try:
        out = config.RESULTS_DIR / f"ui_run_{time.strftime('%Y%m%d_%H%M%S')}_{case_id}_{strategy}"
        out.mkdir(parents=True, exist_ok=False)
        path = out / "result.json"
        subprocess.run([sys.executable, "check.py", "--only", case_id, "--output", str(path), "--agent",
                        sys.executable, str(config.ROOT / "agent.py")], cwd=config.ROOT / "common",
                       capture_output=True, text=True, timeout=240, env={**os.environ, "VAIDH_ORCH": strategy})
        record = json.loads(path.read_text(encoding="utf-8"))[0]
        result = record.get("result", {})
        usage = result.get("usage", {})
        return {"case_id": case_id, "strategy": strategy, "saved_to": out.name, "passed": record.get("passed"),
                "failed_checks": record.get("failed_checks", []), "error": record.get("error") or usage.get("error"),
                "outcome": result.get("outcome"), "facts": result.get("facts", {}), "brief": result.get("brief", ""),
                "state": result.get("state", {}), "policy_violations": result.get("policy_violations"),
                "usage": {k: usage.get(k) for k in ("model", "model_calls", "tool_calls", "input_tokens", "output_tokens")},
                "trace": [e.get("kind") for e in result.get("trace", [])]}
    finally:
        _ONE_AT_A_TIME.release()
