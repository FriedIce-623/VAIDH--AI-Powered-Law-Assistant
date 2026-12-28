"""Run one case through the unchanged official checker with optional environment switches."""
import csv, json, os, subprocess, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))


def new_dir(name):
    out = ROOT / "results" / f"{name}_{time.strftime('%Y%m%d_%H%M%S')}"
    out.mkdir(parents=True, exist_ok=False)
    return out


def run_case(out, label, case, expected_path, env=None, system="agent.py"):
    cases = out / f"{label}_{case['id']}_case.json"
    cases.write_text(json.dumps([case]), encoding="utf-8")
    result = out / f"{label}_{case['id']}.json"
    subprocess.run([sys.executable, str(ROOT / "common" / "check.py"), "--cases", str(cases), "--expected",
                    str(expected_path), "--output", str(result), "--timeout", "400", "--agent", sys.executable, str(ROOT / system)],
                   cwd=ROOT / "common", capture_output=True, text=True, env={**os.environ, **(env or {})})
    record = json.loads(result.read_text())[0]
    res = record.get("result", {})
    usage = res.get("usage", {})
    row = {"label": label, "case_id": case["id"], "passed": record["passed"], "outcome": res.get("outcome"),
           "failed_checks": ";".join(record.get("failed_checks", [])), "error": record.get("error") or usage.get("error"),
           "policy_violations": res.get("policy_violations"), "model": usage.get("model"),
           "model_calls": usage.get("model_calls"), "tool_calls": usage.get("tool_calls"),
           "input_tokens": usage.get("input_tokens"), "output_tokens": usage.get("output_tokens"),
           "wall_seconds": record.get("wall_seconds"), "cost_estimate_usd": usage.get("cost")}
    summary = out / "summary.csv"
    new = not summary.exists()
    with summary.open("a", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, list(row))
        if new:
            writer.writeheader()
        writer.writerow(row)
    print(label, case["id"], "PASS" if row["passed"] else "FAIL", row["outcome"], row["model_calls"],
          row["failed_checks"] or row["error"] or "", flush=True)
    return row, res


def common_cases():
    return {c["id"]: c for c in json.loads((ROOT / "common" / "cases.json").read_text(encoding="utf-8"))}


COMMON_EXPECTED = ROOT / "common" / "expected.json"
