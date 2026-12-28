#!/usr/bin/env python
"""Task 2: M-A..M-D through the real orchestrator, two model configurations, agent memory writes and one
lesson-transfer probe. `seed` writes the memory and exits; `run` is a NEW process that loads it from disk."""
import json, subprocess, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from adapters import story_runner as sr
from core import memory, orchestrator, permissions, tools
from core.llm_gateway import LLMGateway, UsageTracker, PRIMARY, SECONDARY
from core.state_store import SandboxState

PROFILES = permissions.load_story_profiles()
FIELDS = {"payment_date": {"type": "string", "nullable": True, "description": "YYYY-MM-DD"},
          "hearing_date": {"type": "string", "nullable": True, "description": "YYYY-MM-DD"},
          "bank_material_due": {"type": "string", "nullable": True, "description": "YYYY-MM-DD"},
          "invoice_amount": {"type": "integer", "nullable": True}, "amount_received": {"type": "integer", "nullable": True}}
LESSON = ("When a newer document version or message corrects an earlier value, save the correction with "
          "`supersedes` set to the old record's id, so only the current value stays active.")


def seed(path: Path):
    state = sr.build_initial_state(path.parent.name)
    docs = sr.load_story_documents()
    for key in [("matter-a-response", "v2"), ("matter-a-meeting", "v2"), ("matter-a-court-notice", "v1"),
                ("matter-a-informal-date", "v1"), ("matter-a-bank-update", "v1"), ("matter-a-court-notice", "v2")]:
        sr.deliver_document_version(state, *key, docs)
    nisha, ids = PROFILES["nisha"], {}

    def write(name, text, doc=None, version=None, old=None, **kw):
        ids[name] = tools.tool_write_memory(state, nisha, text, supersedes=ids.get(old), source_document_id=doc,
                                            source_version=version, **kw)["memory_id"]

    write("invoice", "Invoice INV-2026-017 is for INR 480,000.", "matter-a-petition", "v1")
    write("received", "Aster says it has received only INR 80,000.", "matter-a-petition", "v1")
    write("certificate", "A no-dues certificate dated 29 March 2026 is disputed.", "matter-a-petition", "v1")
    write("payment_old", "Horizon states the payment date was 28 March 2026.", "matter-a-response", "v1")
    write("payment_new", "Horizon states the payment date was 30 March 2026.", "matter-a-response", "v2", "payment_old")
    write("bank", "Meera will send bank statement entries and payment advice by 10 April 2026.", "matter-a-meeting", "v2")
    write("hearing_old", "The court listed the hearing for 20 April 2026.", "matter-a-court-notice", "v1")
    write("rumour", "Someone's old diary had 18 April as the hearing date; not confirmed by any court notice.",
          "matter-a-informal-date", "v1", confidence="low")
    write("hearing_new", "The court listed the hearing for 23 April 2026, Room 3.", "matter-a-court-notice", "v2", "hearing_old")
    write("wrong", "Aster says it received INR 180,000.")
    tools.tool_forget_memory(state, nisha, ids["wrong"], "entered in error")
    for i, note in enumerate(["Expense receipts for March are to be archived.", "File-management training is on 16 April.",
                              "The team uses numbered briefs.", "Room bookings go through the case coordinator.",
                              "Printer supplies were reordered."] if "--no-noise" not in sys.argv else []):
        write(f"noise{i}", note)
    tools.tool_write_lesson(state, nisha, lesson_text=LESSON, trigger_tags=["correction", "corrected", "update", "new"],
                            outcome="failure", source_execution_id="benchmark C05: correction not saved")
    tools.tool_write_lesson(state, nisha, lesson_text="Confirm room bookings with the case coordinator.",
                            trigger_tags=["room", "booking"], outcome="success", source_execution_id="admin")
    state.save(path)
    (path.parent / "ids.json").write_text(json.dumps(ids), encoding="utf-8")


def ask(path, question, strategy, model):
    state = SandboxState.load(path.parent.name, path)
    actor = PROFILES[question["actor"]]
    state.actor_id = actor.actor_id
    llm = LLMGateway(model_config=model, usage=UsageTracker())
    ctx = orchestrator.OrchestrationContext(state=state, actor=actor, llm=llm, allowed_tools=[],
                                            memory_strategy=strategy, fact_fields=FIELDS)
    ids = json.loads((path.parent / "ids.json").read_text(encoding="utf-8"))
    bundle = memory.assemble_context(strategy, state, actor, question["text"])
    result = orchestrator.run_strategy("O-A", question["text"], ctx)
    facts, everything = result["facts"], json.dumps([result["facts"], result["brief"]])
    correct = all(facts.get(k) == v for k, v in question["expect"].items())
    leaks = [s for s in question.get("forbidden", []) if s in everything]
    stale = [k for k, values in question.get("stale", {}).items() if facts.get(k) in values]
    present = {i.get("memory_id") for i in bundle.items}
    needed = [ids[n] for n in question["required_items"]]
    return {"question": question["id"], "strategy": strategy, "model_config": model.name,
            "temperature": model.temperature, "passed": bool(correct and not leaks), "facts": facts,
            "outcome": result["outcome"], "brief": result["brief"], "stale_fields": stale, "leaks": leaks,
            "required_items": len(needed), "required_retrieved": sum(n in present for n in needed),
            "context_tokens_proxy": bundle.token_estimate, "usage": llm.usage.as_dict()}


def agent_writes(path, strategy, model, texts, label):
    """The agent decides what to save. Returns the records it wrote."""
    state = SandboxState.load(path.parent.name, path) if label == "lesson" else sr.build_initial_state(f"writes-{label}")
    nisha = PROFILES["nisha"]
    llm = LLMGateway(model_config=model, usage=UsageTracker())
    before = set(state.memory)
    for text in texts:
        ctx = orchestrator.OrchestrationContext(
            state=state, actor=nisha, llm=llm, allowed_tools=["read_memory", "write_memory"], memory_strategy=strategy,
            max_model_calls=llm.usage.model_calls + 6, max_tool_calls=llm.usage.tool_calls + 6)
        orchestrator.run_strategy("O-A", "A new update arrived. Save the durable facts to matter memory, handling any "
                                  f"correction of an earlier value properly: {text}", ctx)
    written = [m for k, m in state.memory.items() if k not in before]
    return {"label": label, "strategy": strategy, "written": written, "usage": llm.usage.as_dict(),
            "superseded_old_records": [k for k, m in state.memory.items() if m.get("superseded_by")]}


def run(out: Path):
    path = out / "state.json"
    questions = json.loads((ROOT / "experiments/labels/memory_questions.json").read_text(encoding="utf-8"))["questions"]
    results = []
    quiet = "--no-noise" in sys.argv  # scenario 2: recent facts, no later unrelated work
    plan = [(s, PRIMARY) for s in memory.STRATEGIES] + ([] if quiet else [("M-D", SECONDARY)])
    for strategy, model in plan:
        for q in questions:
            try:
                row = ask(path, q, strategy, model)
            except Exception as exc:
                row = {"question": q["id"], "strategy": strategy, "model_config": model.name, "error": str(exc)[:300]}
            results.append(row)
            (out / "answers.json").write_text(json.dumps(results, indent=2, default=str), encoding="utf-8")
            print(strategy, model.name, q["id"], row.get("passed"), row.get("error", ""), flush=True)
    if quiet:
        return
    updates = ["Horizon's first reply says payment was made on 28 March 2026 (matter-a-response v1).",
               "Horizon's revised reply (matter-a-response v2) corrects the payment date to 30 March 2026.",
               "Meera's message: someone's old diary had 18 April for the hearing; no court notice received.",
               "Court notice v1 lists the hearing for 20 April 2026. Ignore this line if nothing durable."]
    correction = ["An amended invoice note corrects the reference number recorded for the payment from "
                  "TXN-CEDAR-17 to TXN-CEDAR-71. The earlier record says TXN-CEDAR-17."]
    writes = [agent_writes(path, "M-C", PRIMARY, updates, "sessions")]
    for strategy in ("M-C", "M-D"):  # lesson transfer: an unfamiliar correction, with and without the lesson
        state = SandboxState.load(out.name, path)
        if not any("TXN-CEDAR-17" in m["text"] for m in state.memory.values()):
            tools.tool_write_memory(state, PROFILES["nisha"], "Horizon's payment reference is TXN-CEDAR-17.")
            state.save(path)
        writes.append(agent_writes(path, strategy, PRIMARY, correction, "lesson"))
        (out / "writes.json").write_text(json.dumps(writes, indent=2, default=str), encoding="utf-8")
    for w in writes:
        print(w["label"], w["strategy"], [(m["memory_id"], m["text"][:60], m["supersedes"]) for m in w["written"]])


if __name__ == "__main__":
    if sys.argv[1:2] == ["seed"]:
        seed(Path(sys.argv[2]))
    elif sys.argv[1:2] == ["run"]:
        run(Path(sys.argv[2]))
    else:
        out = ROOT / "results" / f"memory_{'quiet' if '--no-noise' in sys.argv else 'noisy'}_{time.strftime('%Y%m%d_%H%M%S')}"
        out.mkdir(parents=True, exist_ok=False)
        for step, arg in (("seed", out / "state.json"), ("run", out)):  # two processes: a real restart
            code = subprocess.run([sys.executable, __file__, step, str(arg)] + sys.argv[1:]).returncode
            if code:
                sys.exit(code)
        print("saved to", out)
