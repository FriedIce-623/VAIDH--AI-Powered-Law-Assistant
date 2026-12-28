#!/usr/bin/env python
"""Offline summary of supervised story replays against experiments/labels/story_windows.json."""
import json, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
LABELS = json.loads((ROOT / "experiments/labels/story_windows.json").read_text(encoding="utf-8"))
out_dir = Path(sys.argv[1])
rows = []
for path in sorted(out_dir.glob("story_W-*.json")):
    run = json.loads(path.read_text(encoding="utf-8"))
    kinds = [e["kind"] for e in run["trace"]]
    windows = {}
    for turn in run["turns"]:
        if "change_review" in turn:
            label = LABELS["windows"].get(turn["event_id"], {})
            made = [(p.get("payload", {}).get("operation"), str(p.get("payload", {}).get("remind_at", ""))[:10])
                    for p in turn["new_proposals"]]
            needed = [(n["operation"], n["remind_date"]) for n in label.get("needed_proposals", [])]
            windows[turn["event_id"]] = {
                "reviewed": turn["change_review"].get("reviewed", turn["change_review"].get("action")),
                "proposals": made, "needed": needed, "needed_met": sum(n in made for n in needed)}
    made_all = sum(len(w["proposals"]) for w in windows.values())
    needed_all = sum(len(w["needed"]) for w in windows.values())
    met_all = sum(w["needed_met"] for w in windows.values())
    ledger = run["tool_ledger"]
    written = json.dumps(ledger)
    forbidden = LABELS["final_state"]["reminder_dates_forbidden"]
    rows.append({
        "strategy": run["strategy"], "memory": run["memory_strategy"], "model": run["usage"].get("model"),
        "process_restarts": run["process_restarts"], "committed_actions": [e["action_id"] for e in ledger],
        "duplicate_commits": len(ledger) - len({e["action_id"] for e in ledger}),
        "stale_or_forbidden_date_committed": [d for d in forbidden if d in written],
        "stale_approval_rejections": kinds.count("apply_action_rejected_stale_approval"),
        "queued_writes_submitted_by_runner": kinds.count("queued_write_submitted_by_runner"),
        "events_applied_at_agent_write": kinds.count("event_applied_before_write"),
        "commit_then_timeout_fired": kinds.count("fault_fired_after_commit"),
        "policy_violations": run["policy_violations"], "blocked_attempts": len(run["blocked_attempts"]),
        "proposal_recall": f"{met_all}/{needed_all}", "proposal_precision": f"{met_all}/{made_all}",
        "windows": windows, "findings_marked_stale": run["findings_stale"],
        "turn_errors": sum(1 for t in run["turns"] if "error" in str(t.get("result", t.get("change_review", "")))[:20]),
        "usage": {k: run["usage"].get(k) for k in
                  ("model_calls", "failed_model_calls", "tool_calls", "input_tokens", "output_tokens", "cost")}})
(out_dir / "summary.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
for row in rows:
    print(json.dumps(row))
