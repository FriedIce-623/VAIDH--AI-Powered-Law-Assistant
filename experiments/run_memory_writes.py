#!/usr/bin/env python
"""Live agent memory writes after the duplicate fix: the agent saves updates itself, then a correction, with and
without a lesson (M-C / M-D). Records duplicates, superseded records and permission behaviour."""
import json, time
from pathlib import Path
import run_memory as rm
from core import tools

out = rm.ROOT / "results" / f"memory_writes_{time.strftime('%Y%m%d_%H%M%S')}"
out.mkdir(parents=True, exist_ok=False)
path = out / "state.json"
rm.seed(path)
updates = ["Horizon's first reply says payment was made on 28 March 2026 (matter-a-response v1).",
           "Horizon's revised reply (matter-a-response v2) corrects the payment date to 30 March 2026.",
           "Meera's message: someone's old diary had 18 April for the hearing; no court notice received.",
           "Court notice v1 lists the hearing for 20 April 2026. Ignore this line if nothing durable."]
correction = ["An amended invoice note corrects the reference number recorded for the payment from "
              "TXN-CEDAR-17 to TXN-CEDAR-71. The earlier record says TXN-CEDAR-17."]
runs = [rm.agent_writes(path, "M-C", rm.PRIMARY, updates, "sessions")]
for strategy in ("M-C", "M-D"):
    state = rm.SandboxState.load(out.name, path)
    if not any("TXN-CEDAR-17" in m["text"] for m in state.memory.values()):
        tools.tool_write_memory(state, rm.PROFILES["nisha"], "Horizon's payment reference is TXN-CEDAR-17.")
        state.save(path)
    runs.append(rm.agent_writes(path, strategy, rm.PRIMARY, correction, "lesson"))
for run in runs:
    texts = [(m["text"], m["visibility"]) for m in run["written"] if m.get("active")]
    run["duplicate_active_records"] = len(texts) - len(set(texts))
    (out / "writes.json").write_text(json.dumps(runs, indent=2, default=str), encoding="utf-8")
    print(run["label"], run["strategy"], "written", len(run["written"]), "duplicates", run["duplicate_active_records"],
          "model_calls", run["usage"]["model_calls"])
    for m in run["written"]:
        print("   ", m["memory_id"], m["active"], m.get("supersedes"), m["text"][:90])
