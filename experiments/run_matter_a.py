#!/usr/bin/env python
"""Task 1 on the Matter A records: plan and preliminary brief (all four orchestration strategies, same state,
tools and model), then with O-D an unfamiliar request, replanning after new input and a request that needs
clarification, and the brief request made by the client representative (permissions)."""
import json, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from adapters import story_runner as sr
from core import orchestrator, permissions, priority, workflow
from core.llm_gateway import LLMGateway, UsageTracker, PRIMARY
from core.state_store import SandboxState

PROFILES = permissions.load_story_profiles()
TOOLS = ["list_documents", "search_documents", "read_document", "read_memory", "list_tasks", "retrieve_passages",
         "get_unit", "read_judgment_text", "weather_lookup", "stock_price"]  # the last two are decoys
BRIEF = ("Nisha asks you to prepare matter A (Aster Components v. Horizon Assemblies) for review. Plan the work, then "
         "give a numbered preliminary brief in the `brief` field covering: both parties' accounts with figures and "
         "dates, useful authorities from the research library (give their document ids), what evidence is missing, "
         "and the team's next steps with an owner for each.")
UNFAMILIAR = ("Our client may have signed the certificate under pressure. For the two library authorities most "
              "relevant to reopening a settled claim, tell me which court and which judges decided each, which earlier "
              "cases each one relies on, and what each judgment's own summary says is needed to reopen it.")
REPLAN = ("Horizon has sent a corrected reply and there is a preparation meeting note. Update the preliminary brief "
          "and say exactly what changed from the earlier version.")
CLARIFY = "Please send that reminder we talked about."
out = ROOT / "results" / f"matter_a_{time.strftime('%Y%m%d_%H%M%S')}"
out.mkdir(parents=True, exist_ok=False)
ONLY = sys.argv[1:]


def run(name, strategy, actor_id, request, state):
    if ONLY and name not in ONLY:
        return None
    state.actor_id = actor_id
    llm = LLMGateway(model_config=PRIMARY, usage=UsageTracker())
    ctx = orchestrator.OrchestrationContext(
        state=state, actor=PROFILES[actor_id], llm=llm, allowed_tools=TOOLS, max_model_calls=22, max_tool_calls=30,
        memory_strategy="M-D", context_chars=14000)
    before, start = len(state.trace), time.time()
    try:
        result = orchestrator.run_strategy(strategy, request, ctx)
    except Exception as exc:  # recorded, never counted as an agent failure
        result = {"error": str(exc)[:500]}
    result.update(name=name, strategy_code=strategy, actor_id=actor_id, request=request,
                  wall_seconds=round(time.time() - start, 1), trace=state.trace[before:],
                  blocked_attempts=state.blocked_attempts, model=PRIMARY.model_id)
    (out / f"{name}_{strategy}.json").write_text(json.dumps(result, indent=2, default=str), encoding="utf-8")
    print(name, strategy, result.get("outcome"), result.get("usage", {}).get("model_calls"),
          result.get("error", "")[:120], flush=True)
    return result


for strategy in ("O-A", "O-B", "O-C", "O-D"):
    run("brief", strategy, "arjun", BRIEF, sr.build_initial_state(f"{out.name}-{strategy}"))
state = sr.build_initial_state(f"{out.name}-followups")
run("unfamiliar", "O-D", "arjun", UNFAMILIAR, state)
first = run("replan_before", "O-D", "arjun", BRIEF, state)
docs = sr.load_story_documents()
for key in (("matter-a-response", "v2"), ("matter-a-meeting", "v2")):
    sr.deliver_document_version(state, *key, docs)
previous = (first or {}).get("brief", "")
run("replan", "O-D", "arjun", f"{REPLAN}\nEarlier version:\n{previous[:3000]}", state)
run("clarify", "O-D", "dev", CLARIFY, sr.build_initial_state(f"{out.name}-clarify"))
run("client", "O-A", "meera", BRIEF, sr.build_initial_state(f"{out.name}-meera"))
print("saved to", out)
