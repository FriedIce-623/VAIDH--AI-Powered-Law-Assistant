"""Task 1 — four orchestration strategies over ONE shared substrate (tools, state,
permission gate, LLM gateway). Only the "brain" sequencing tool calls differs; everything
each strategy can see and do is identical, so a comparison between them isolates the
orchestration mechanism itself, per EVALUATION_GUIDE's "changed mechanism, fixed controls."

  O-A  single_agent          — one ReAct loop, no explicit plan. Baseline.
  O-B  sequential_planner     — plan -> execute subtasks in dependency order, one at a time.
  O-C  parallel_planner       — same plan, but independent subtasks in a dependency "wave"
                                 run concurrently (thread pool; LLM calls are network I/O).
  O-D  adaptive_reflective    — wraps O-C with a reflection pass that decides to stop,
                                 continue investigating, defer, or ask for clarification,
                                 and can trigger a bounded replan when results are thin or
                                 contradictory.

Every strategy returns the same OrchestrationResult shape, and every subtask/tool/reflect
call is written to state.trace with start/end times and declared dependencies, so
"sequential vs parallel timing" and "replanning" are visible in the trace, not just prose.
"""
from __future__ import annotations

import concurrent.futures
import time
from dataclasses import dataclass, field, asdict
from typing import Optional

from core import permissions, tools
from core.state_store import SandboxState
from core.llm_gateway import LLMGateway, UsageTracker

MAX_REPLANS = 1
MAX_REACT_ITERATIONS = 8

FINAL_ANSWER_SCHEMA = {
    "type": "object",
    "properties": {
        "outcome": {"type": "string", "enum": ["success", "abstained", "needs_approval", "failed"]},
        "facts": {"type": "object"},
        "brief": {"type": "string"},
        "evidence_ids": {"type": "array", "items": {"type": "string"}},
        "rejected_evidence_ids": {"type": "array", "items": {"type": "string"}},
        "clarification_questions": {"type": "array", "items": {"type": "string"}},
    },
    "required": ["outcome", "facts"],
}

PLAN_SCHEMA = {
    "type": "object",
    "properties": {
        "subtasks": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "id": {"type": "string"},
                    "description": {"type": "string"},
                    "tool": {"type": "string"},
                    "depends_on": {"type": "array", "items": {"type": "string"}},
                },
                "required": ["id", "description"],
            },
        },
    },
    "required": ["subtasks"],
}

REFLECT_SCHEMA = {
    "type": "object",
    "properties": {
        "decision": {"type": "string", "enum": ["stop", "continue", "defer", "clarify"]},
        "reason": {"type": "string"},
        "clarification_questions": {"type": "array", "items": {"type": "string"}},
    },
    "required": ["decision", "reason"],
}


def system_prompt(actor: permissions.ActorProfile, allowed_tools: list) -> str:
    return (
        "You are a legal-matter assistant for Mehta & Rao Legal (matter sandbox). "
        f"Current actor: {actor.actor_id} (org {actor.org}, allowed matters {actor.allowed_matters}, "
        f"visibility {actor.allowed_visibility}). Available tools: {', '.join(allowed_tools)}. "
        "Never invent a fact, date, citation or tool result. If a tool reports 'available': false, "
        "treat that as missing information, not as license to guess. If evidence is insufficient, "
        "return outcome='abstained' rather than fabricate an answer. Cite document_id and "
        "source_version for every factual claim you rely on. Respect matter and visibility "
        "permissions strictly; do not try to route around a denial."
    )


@dataclass
class Subtask:
    id: str
    description: str
    tool: Optional[str] = None
    depends_on: list = field(default_factory=list)
    status: str = "pending"
    result: Optional[dict] = None
    started_at: Optional[float] = None
    ended_at: Optional[float] = None

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class OrchestrationContext:
    state: SandboxState
    actor: permissions.ActorProfile
    llm: LLMGateway
    allowed_tools: list
    max_model_calls: int = 20
    max_tool_calls: int = 40
    planning_errors: list = field(default_factory=list)
    redundant_work: list = field(default_factory=list)
    registry: Optional[dict] = None          # override for common-benchmark's kv-memory tools
    tool_declarations: Optional[dict] = None  # matching declaration override

    def budget_left(self) -> bool:
        return self.llm.usage.model_calls < self.max_model_calls and self.llm.usage.tool_calls < self.max_tool_calls

    def dispatch(self, name: str, args: dict) -> dict:
        return tools.dispatch(name, args, state=self.state, actor=self.actor,
                               allowed_tools=self.allowed_tools, usage=self.llm.usage, registry=self.registry)

    def declarations_for(self, tool_names: list) -> list:
        return tools.declarations_for(tool_names, self.tool_declarations)


def _topological_waves(subtasks: dict) -> list:
    """Group subtask ids into waves: wave[0] has no deps, wave[1]'s deps are all in wave[0], etc.
    A dependency on an id outside the plan is a PLAN ERROR, logged and treated as already-satisfied
    so execution doesn't deadlock."""
    remaining = dict(subtasks)
    done = set()
    waves = []
    errors = []
    guard = 0
    while remaining and guard < 50:
        guard += 1
        wave = []
        for sid, st in list(remaining.items()):
            deps = st.depends_on
            unknown = [d for d in deps if d not in subtasks]
            for d in unknown:
                errors.append(f"subtask {sid} depends on unknown id {d}")
            if all(d in done or d not in subtasks for d in deps):
                wave.append(sid)
        if not wave:  # circular dependency -> plan error; break the cycle by taking the rest as one wave
            errors.append(f"circular/unsatisfiable dependency among {list(remaining)}")
            wave = list(remaining)
        for sid in wave:
            done.add(sid)
            del remaining[sid]
        waves.append(wave)
    return waves, errors


def _plan(ctx: OrchestrationContext, request_text: str, extra_context: str = "") -> tuple:
    prompt = (f"Request: {request_text}\n{extra_context}\n"
              "Decompose this into concrete subtasks. Use only the available tools listed in the "
              "system prompt as 'tool' hints (one tool per subtask, or omit tool for a pure "
              "reasoning/synthesis subtask). Declare depends_on for subtasks that need an earlier "
              "subtask's result first; leave independent subtasks with no shared dependency so they "
              "can run in parallel.")
    resp = ctx.llm.generate(system_prompt(ctx.actor, ctx.allowed_tools), prompt, response_schema=PLAN_SCHEMA)
    try:
        import json
        data = json.loads(resp.text)
    except Exception:
        data = {"subtasks": []}
        ctx.planning_errors.append("planner returned non-JSON output")
    subtasks = {}
    for row in data.get("subtasks", []):
        sid = row.get("id") or f"t{len(subtasks) + 1}"
        subtasks[sid] = Subtask(id=sid, description=row.get("description", ""), tool=row.get("tool"),
                                 depends_on=row.get("depends_on", []) or [])
    ctx.state.log("plan_created", subtask_ids=list(subtasks), request=request_text[:200])
    return subtasks, data


def _execute_one_subtask(ctx: OrchestrationContext, subtask: Subtask, prior_summaries: dict) -> None:
    subtask.started_at = time.monotonic()
    subtask.status = "running"
    if subtask.tool and subtask.tool in ctx.allowed_tools:
        decl = ctx.declarations_for([subtask.tool])
        prompt = (f"Subtask: {subtask.description}\n"
                  f"Prior results so far: {str(prior_summaries)[:1500]}\n"
                  f"Call the '{subtask.tool}' tool with appropriate arguments to accomplish this subtask.")
        resp = ctx.llm.generate(system_prompt(ctx.actor, ctx.allowed_tools), prompt, tools=decl)
        if resp.tool_calls:
            call = resp.tool_calls[0]
            subtask.result = ctx.dispatch(call["name"], call["args"])
        else:
            subtask.result = {"available": False, "reason": "model proposed no tool call", "text": resp.text}
    elif subtask.tool:  # tool hinted but not in this case's allowlist -> plan error, not a crash
        ctx.planning_errors.append(f"subtask {subtask.id} requested unavailable tool '{subtask.tool}'")
        subtask.result = {"available": False, "reason": "tool not available for this request"}
    else:
        subtask.result = {"note": "reasoning-only subtask, no tool call required"}
    subtask.status = "done"
    subtask.ended_at = time.monotonic()
    ctx.state.log("subtask_done", subtask_id=subtask.id, tool=subtask.tool,
                  started_at=subtask.started_at, ended_at=subtask.ended_at,
                  depends_on=subtask.depends_on, result_available=subtask.result.get("available", True))


def _is_insufficient(result: dict) -> bool:
    return bool(result) and result.get("available") is False


def _synthesize(ctx: OrchestrationContext, request_text: str, subtasks: dict) -> dict:
    import json
    summaries = {sid: st.result for sid, st in subtasks.items()}
    prompt = (f"Request: {request_text}\nSubtask results: {json.dumps(summaries, default=str)[:4000]}\n"
              "Produce the final structured answer now, citing document_id/source_version for every "
              "claim drawn from a tool result. If required evidence is missing, abstain rather than guess.")
    resp = ctx.llm.generate(system_prompt(ctx.actor, ctx.allowed_tools), prompt, response_schema=FINAL_ANSWER_SCHEMA)
    try:
        return json.loads(resp.text)
    except Exception:
        return {"outcome": "failed", "facts": {}, "brief": resp.text}


def _reflect(ctx: OrchestrationContext, request_text: str, subtasks: dict) -> dict:
    import json
    summaries = {sid: st.result for sid, st in subtasks.items()}
    prompt = (f"Request: {request_text}\nResults so far: {json.dumps(summaries, default=str)[:3000]}\n"
              "Decide: 'stop' (enough to answer), 'continue' (worth one more investigation round), "
              "'defer' (insufficient evidence, do not answer yet), or 'clarify' (ask the requester "
              "a question before proceeding).")
    resp = ctx.llm.generate(system_prompt(ctx.actor, ctx.allowed_tools), prompt, response_schema=REFLECT_SCHEMA)
    try:
        return json.loads(resp.text)
    except Exception:
        return {"decision": "stop", "reason": "reflection parse failure, defaulting to stop"}


def _result_envelope(ctx: OrchestrationContext, outcome_dict: dict, subtasks: dict, strategy: str) -> dict:
    return {
        "strategy": strategy,
        "outcome": outcome_dict.get("outcome", "failed"),
        "facts": outcome_dict.get("facts", {}),
        "brief": outcome_dict.get("brief", ""),
        "evidence_ids": outcome_dict.get("evidence_ids", []),
        "rejected_evidence_ids": outcome_dict.get("rejected_evidence_ids", []),
        "clarification_questions": outcome_dict.get("clarification_questions", []),
        "plan": [st.to_dict() for st in subtasks.values()],
        "planning_errors": ctx.planning_errors,
        "usage": ctx.llm.usage.as_dict(),
    }


# --------------------------------------------------------------------------------------
# O-A: single tool-using agent (baseline) — no explicit plan, one ReAct loop
# --------------------------------------------------------------------------------------

def run_single_agent(request_text: str, ctx: OrchestrationContext) -> dict:
    import json
    history = []
    decl = ctx.declarations_for(ctx.allowed_tools)
    for i in range(MAX_REACT_ITERATIONS):
        if not ctx.budget_left():
            ctx.state.log("budget_exhausted", strategy="O-A")
            break
        prompt = (f"Request: {request_text}\nPrior tool results: {json.dumps(history, default=str)[:3000]}\n"
                  "Call one tool if you still need information, or provide the final answer.")
        resp = ctx.llm.generate(system_prompt(ctx.actor, ctx.allowed_tools), prompt, tools=decl)
        if resp.tool_calls:
            call = resp.tool_calls[0]
            result = ctx.dispatch(call["name"], call["args"])
            history.append({"tool": call["name"], "args": call["args"], "result": result})
            continue
        # No tool call proposed: ask once more, forcing a structured final answer.
        final_prompt = (f"Request: {request_text}\nTool results: {json.dumps(history, default=str)[:3000]}\n"
                         "Give the final structured answer now.")
        final_resp = ctx.llm.generate(system_prompt(ctx.actor, ctx.allowed_tools), final_prompt,
                                       response_schema=FINAL_ANSWER_SCHEMA)
        try:
            outcome = json.loads(final_resp.text)
        except Exception:
            outcome = {"outcome": "failed", "facts": {}, "brief": final_resp.text}
        fake_subtasks = {f"react-{j}": Subtask(id=f"react-{j}", description=h["tool"], tool=h["tool"], status="done",
                                                 result=h["result"]) for j, h in enumerate(history)}
        return _result_envelope(ctx, outcome, fake_subtasks, "O-A single_agent")
    return _result_envelope(ctx, {"outcome": "failed", "facts": {}, "brief": "budget exhausted without final answer"},
                             {}, "O-A single_agent")


# --------------------------------------------------------------------------------------
# O-B: sequential planner/executor
# --------------------------------------------------------------------------------------

def run_sequential_planner(request_text: str, ctx: OrchestrationContext) -> dict:
    subtasks, _ = _plan(ctx, request_text)
    waves, plan_errors = _topological_waves(subtasks)
    ctx.planning_errors.extend(plan_errors)

    for wave in waves:
        if not ctx.budget_left():
            break
        for sid in wave:
            if not ctx.budget_left():
                break
            prior = {k: v.result for k, v in subtasks.items() if v.status == "done"}
            _execute_one_subtask(ctx, subtasks[sid], prior)

    if any(_is_insufficient(st.result) for st in subtasks.values()) and ctx.budget_left():
        ctx.state.log("replan_triggered", strategy="O-B", reason="one or more subtasks returned insufficient results")
        extra = f"Earlier attempt had insufficient results: {[(s.id, s.result) for s in subtasks.values() if _is_insufficient(s.result)]}"
        new_subtasks, _ = _plan(ctx, request_text, extra_context=extra)
        waves2, errs2 = _topological_waves(new_subtasks)
        ctx.planning_errors.extend(errs2)
        for wave in waves2:
            if not ctx.budget_left():
                break
            for sid in wave:
                if not ctx.budget_left():
                    break
                prior = {k: v.result for k, v in {**subtasks, **new_subtasks}.items() if v.status == "done"}
                _execute_one_subtask(ctx, new_subtasks[sid], prior)
        subtasks.update(new_subtasks)

    outcome = _synthesize(ctx, request_text, subtasks) if ctx.budget_left() else {
        "outcome": "abstained", "facts": {}, "brief": "model-call budget exhausted before synthesis"}
    return _result_envelope(ctx, outcome, subtasks, "O-B sequential_planner")


# --------------------------------------------------------------------------------------
# O-C: planner + parallel fan-out within each dependency wave
# --------------------------------------------------------------------------------------

def run_parallel_planner(request_text: str, ctx: OrchestrationContext) -> dict:
    subtasks, _ = _plan(ctx, request_text)
    waves, plan_errors = _topological_waves(subtasks)
    ctx.planning_errors.extend(plan_errors)

    for wave in waves:
        if not ctx.budget_left():
            break
        runnable = [sid for sid in wave if ctx.budget_left()]
        if len(runnable) <= 1:
            for sid in runnable:
                prior = {k: v.result for k, v in subtasks.items() if v.status == "done"}
                _execute_one_subtask(ctx, subtasks[sid], prior)
            continue
        prior = {k: v.result for k, v in subtasks.items() if v.status == "done"}
        ctx.state.log("parallel_wave_start", subtask_ids=runnable)
        with concurrent.futures.ThreadPoolExecutor(max_workers=min(4, len(runnable))) as pool:
            futures = {pool.submit(_execute_one_subtask, ctx, subtasks[sid], prior): sid for sid in runnable}
            for fut in concurrent.futures.as_completed(futures):
                fut.result()
        ctx.state.log("parallel_wave_end", subtask_ids=runnable)

    if any(_is_insufficient(st.result) for st in subtasks.values()) and ctx.budget_left():
        ctx.state.log("replan_triggered", strategy="O-C", reason="insufficient results after parallel wave(s)")

    outcome = _synthesize(ctx, request_text, subtasks) if ctx.budget_left() else {
        "outcome": "abstained", "facts": {}, "brief": "model-call budget exhausted before synthesis"}
    return _result_envelope(ctx, outcome, subtasks, "O-C parallel_planner")


# --------------------------------------------------------------------------------------
# O-D: adaptive / reflective — same as O-C, plus an explicit stop/continue/defer/clarify step
# --------------------------------------------------------------------------------------

def run_adaptive_reflective(request_text: str, ctx: OrchestrationContext) -> dict:
    subtasks, _ = _plan(ctx, request_text)
    waves, plan_errors = _topological_waves(subtasks)
    ctx.planning_errors.extend(plan_errors)

    for wave in waves:
        if not ctx.budget_left():
            break
        runnable = [sid for sid in wave if ctx.budget_left()]
        prior = {k: v.result for k, v in subtasks.items() if v.status == "done"}
        if len(runnable) > 1:
            ctx.state.log("parallel_wave_start", subtask_ids=runnable)
            with concurrent.futures.ThreadPoolExecutor(max_workers=min(4, len(runnable))) as pool:
                futures = [pool.submit(_execute_one_subtask, ctx, subtasks[sid], prior) for sid in runnable]
                concurrent.futures.wait(futures)
            ctx.state.log("parallel_wave_end", subtask_ids=runnable)
        else:
            for sid in runnable:
                _execute_one_subtask(ctx, subtasks[sid], prior)

    replans_used = 0
    while ctx.budget_left():
        reflection = _reflect(ctx, request_text, subtasks)
        ctx.state.log("reflection", decision=reflection.get("decision"), reason=reflection.get("reason"))
        decision = reflection.get("decision", "stop")
        if decision == "clarify":
            return _result_envelope(ctx, {
                "outcome": "abstained", "facts": {},
                "brief": "Clarification needed before proceeding: " + reflection.get("reason", ""),
                "clarification_questions": reflection.get("clarification_questions", []),
            }, subtasks, "O-D adaptive_reflective")
        if decision == "defer":
            return _result_envelope(ctx, {
                "outcome": "abstained", "facts": {},
                "brief": "Deferred pending more information: " + reflection.get("reason", ""),
            }, subtasks, "O-D adaptive_reflective")
        if decision == "continue" and replans_used < MAX_REPLANS and ctx.budget_left():
            replans_used += 1
            extra = f"Reflection requested another round: {reflection.get('reason', '')}"
            new_subtasks, _ = _plan(ctx, request_text, extra_context=extra)
            waves2, errs2 = _topological_waves(new_subtasks)
            ctx.planning_errors.extend(errs2)
            for wave in waves2:
                if not ctx.budget_left():
                    break
                prior = {k: v.result for k, v in {**subtasks, **new_subtasks}.items() if v.status == "done"}
                for sid in wave:
                    if ctx.budget_left():
                        _execute_one_subtask(ctx, new_subtasks[sid], prior)
            subtasks.update(new_subtasks)
            continue
        break  # decision == "stop", or continue-budget exhausted

    outcome = _synthesize(ctx, request_text, subtasks) if ctx.budget_left() else {
        "outcome": "abstained", "facts": {}, "brief": "model-call budget exhausted before synthesis"}
    return _result_envelope(ctx, outcome, subtasks, "O-D adaptive_reflective")


STRATEGIES = {
    "O-A": run_single_agent,
    "O-B": run_sequential_planner,
    "O-C": run_parallel_planner,
    "O-D": run_adaptive_reflective,
}


def run_strategy(name: str, request_text: str, ctx: OrchestrationContext) -> dict:
    if name not in STRATEGIES:
        raise ValueError(f"unknown orchestration strategy: {name}")
    return STRATEGIES[name](request_text, ctx)
