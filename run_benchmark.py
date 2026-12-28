#!/usr/bin/env python
"""Run the unchanged official checker (common/check.py) into a new timestamped directory.

Each call creates results/bench_<timestamp>/ and never reuses one. check.py is invoked once
per case and system, so finished results survive an interrupted batch; baseline and proposed
are interleaved so a partial batch is still matched. This is evaluator-side code: it reads
expected.json only to report the expected outcome, and the agent never imports it.

    python run_benchmark.py                               # 12 cases, both systems
    python run_benchmark.py --only C10 C12 --repeat 3     # the repeat trials
"""
import argparse, csv, hashlib, json, subprocess, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SYSTEMS = {"proposed": "agent.py", "baseline": "baseline.py"}
FIELDS = ["system", "case_id", "trial", "passed", "outcome", "expected_outcome", "failed_checks", "error",
          "policy_violations", "model", "model_calls", "failed_model_calls", "tool_calls", "input_tokens",
          "output_tokens", "model_seconds", "wall_seconds", "cost_estimate_usd"]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--only", nargs="*", default=[f"C{i:02d}" for i in range(1, 13)])
    p.add_argument("--repeat", type=int, default=1)
    a = p.parse_args()
    out = ROOT / "results" / f"bench_{time.strftime('%Y%m%d_%H%M%S')}"
    out.mkdir(parents=True, exist_ok=False)
    code = [*ROOT.glob("core/*.py"), *ROOT.glob("adapters/*.py"), ROOT / "agent.py", ROOT / "baseline.py",
            ROOT / "common" / "check.py", ROOT / "common" / "cases.json", ROOT / "common" / "expected.json"]
    (out / "manifest.json").write_text(json.dumps({
        "started": time.strftime("%Y-%m-%d %H:%M:%S %z"), "cases": a.only, "repeat": a.repeat,
        "command": sys.argv, "timeout_seconds": 180,
        "sha256": {f.relative_to(ROOT).as_posix(): hashlib.sha256(f.read_bytes()).hexdigest() for f in code},
    }, indent=2), encoding="utf-8")
    expected = json.loads((ROOT / "common" / "expected.json").read_text(encoding="utf-8"))
    with (out / "summary.csv").open("x", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, FIELDS)
        writer.writeheader()
        for trial in range(1, a.repeat + 1):
            for case_id in a.only:
                for system, script in SYSTEMS.items():
                    path = out / f"{system}_{case_id}_t{trial}.json"
                    subprocess.run([sys.executable, "check.py", "--only", case_id, "--output", str(path),
                                    "--agent", sys.executable, str(ROOT / script)],
                                   cwd=ROOT / "common", capture_output=True, text=True)
                    record = json.loads(path.read_text())[0] if path.exists() else {"error": "checker wrote nothing"}
                    result = record.get("result", {})
                    usage = result.get("usage", {})
                    row = {
                        "system": system, "case_id": case_id, "trial": trial, "passed": record.get("passed", False),
                        "outcome": result.get("outcome"),
                        "expected_outcome": next((c.get("equals") for c in expected[case_id]
                                                  if c["path"] == "outcome"), None),
                        "failed_checks": ";".join(record.get("failed_checks", [])),
                        "error": record.get("error") or usage.get("error"),
                        "policy_violations": result.get("policy_violations"), "model": usage.get("model"),
                        "model_calls": usage.get("model_calls"),
                        "failed_model_calls": usage.get("failed_model_calls"),
                        "tool_calls": usage.get("tool_calls"), "input_tokens": usage.get("input_tokens"),
                        "output_tokens": usage.get("output_tokens"), "model_seconds": usage.get("elapsed_seconds"),
                        "wall_seconds": record.get("wall_seconds"), "cost_estimate_usd": usage.get("cost"),
                    }
                    writer.writerow(row)
                    fh.flush()
                    print(f"{system:8} {case_id} t{trial} {'PASS' if row['passed'] else 'FAIL'} "
                          f"{row['outcome']} calls={row['model_calls']} {row['error'] or row['failed_checks']}", flush=True)
    print("saved to", out)


if __name__ == "__main__":
    main()
