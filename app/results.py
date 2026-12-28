"""Read-only access to saved results for the dashboard.

Nothing here writes a file, calls a model or runs an agent strategy. Matter-specific
content is released only through `core.permissions`; a record with no visibility label
is treated as `lawyer_private`, the strictest tier.
"""
from __future__ import annotations

import csv
import json
import math
from collections import Counter
from pathlib import PureWindowsPath
from typing import Optional

from adapters import research_runner, story_runner
from core import config, evaluators, investigate, memory, orchestrator, permissions, workflow
from core.permissions import ActorProfile, Record
from core.state_store import SandboxState

STRICTEST = permissions.VISIBILITY_TIERS[-1]
STORY_RUN_ID = "story-run"  # story_runner.replay's default run_id

# Labels written by adapters/run_task5_experiments.py -> strategy code.
APPROACH_STRATEGY = {"baseline_single_agent": "O-A", "proposed_adaptive_reflective": "O-D"}

MEMORY_DESCRIPTIONS = {
    "M-A": "Last few memory writes in order; no relevance ranking or staleness filter.",
    "M-B": "Every permitted memory record and document in full; highest token use.",
    "M-C": "Active facts only, ranked by relevance, with source and version.",
    "M-D": "M-C plus a few matching lessons from earlier executions (proposed strategy).",
}
WORKFLOW_DESCRIPTIONS = {
    "W-A": "Reactive: acts only on explicit requests.",
    "W-B": "Proactive: reviews every change and acts on any material one.",
    "W-C": "Adaptive: reviews every change, acts only on medium or high materiality (proposed strategy).",
}

RUN_FIELDS = ("experiment_id", "task", "question_id", "approach", "changed_component", "case_id", "trial", "model",
              "budget", "input_tokens", "output_tokens", "model_calls", "tool_calls", "elapsed_seconds", "cost")
INT_FIELDS = {"trial", "input_tokens", "output_tokens", "model_calls", "tool_calls"}
FLOAT_FIELDS = {"elapsed_seconds", "cost"}
USAGE_KEYS = ("model_calls", "tool_calls", "input_tokens", "output_tokens", "elapsed_seconds")


# ---- file reading ---------------------------------------------------------------------

def _read_json(path, warnings: list) -> Optional[dict]:
    """A JSON object, or None if the file is absent or unusable (unusable adds a warning)."""
    try:
        # NaN/Infinity are not valid JSON and would break the response.
        data = json.loads(path.read_text(encoding="utf-8"), parse_constant=lambda _: None)
    except FileNotFoundError:
        return None
    except (OSError, ValueError):
        warnings.append(f"Could not read {path.name}")
        return None
    if not isinstance(data, dict):
        warnings.append(f"Unexpected format in {path.name}")
        return None
    return data


def _number(value, kind):
    try:
        number = float(value)
        return kind(number) if math.isfinite(number) else None
    except (TypeError, ValueError):
        return None


def _csv_runs(warnings: list) -> list:
    """results.csv has one row per metric; return one dict per run with its metrics."""
    path = config.RESULTS_DIR / "results.csv"
    try:
        with path.open(encoding="utf-8", newline="") as fh:
            rows = list(csv.DictReader(fh))
    except FileNotFoundError:
        return []
    except (OSError, ValueError, csv.Error):
        warnings.append(f"Could not read {path.name}")
        return []

    runs, latest = [], {}
    for row in rows:
        metric = row.get("metric_name")
        if not metric:
            continue
        key = tuple(row.get(f) for f in RUN_FIELDS)
        run = latest.get(key)
        if run is None or metric in run["metrics"]:  # a repeated metric means a new run
            run = {}
            for f in RUN_FIELDS:
                value = row.get(f) or None
                if f in INT_FIELDS:
                    value = _number(value, int)
                elif f in FLOAT_FIELDS:
                    value = _number(value, float)
                run[f] = value
            # File name only: the CSV stores absolute local paths.
            run["trace_file"] = PureWindowsPath(row.get("raw_trace_path") or "").name or None
            run["metrics"] = {}
            latest[key] = run
            runs.append(run)
        value = row.get("metric_value")
        number = _number(value, float)
        run["metrics"][metric] = (value or None) if number is None else int(number) if number.is_integer() else number
    return runs


def _section(items, message: str, warnings: list, **data) -> dict:
    return {"status": "ok" if items else "empty", "message": None if items else message,
            "warnings": warnings, **data}


# ---- permissions ----------------------------------------------------------------------

def get_actor(actor_id: str) -> Optional[ActorProfile]:
    return permissions.load_story_profiles().get(actor_id)


def _allowed(actor: ActorProfile, record: Record) -> bool:
    return permissions.can_access(actor, record)[0]


def _visible(actor: ActorProfile, items, state: SandboxState) -> list:
    return permissions.filter_accessible(actor, list(items), lambda r: Record(
        org=r.get("org") or state.org, matter=r.get("matter") or state.matter,
        visibility=r.get("visibility") or STRICTEST))


def _workspace(warnings: list) -> tuple:
    """(source, state): the replay's restart checkpoint if saved, else the supplied start state."""
    data = _read_json(config.RUNS_DIR / STORY_RUN_ID / "state.json", warnings)
    if data is not None:
        try:
            return "replay_checkpoint", SandboxState.from_dict(data)
        except TypeError:
            warnings.append("Unexpected format in story checkpoint")
    return "initial_workspace", story_runner.build_initial_state()


# ---- sections -------------------------------------------------------------------------

def orchestration() -> dict:
    warnings: list = []
    runs = [r for r in _csv_runs(warnings) if r["approach"] in APPROACH_STRATEGY]
    traces = {}
    for run in runs:
        run["strategy"] = APPROACH_STRATEGY[run["approach"]]
        run["outcome"] = run["metrics"].get("outcome")
        name = run["trace_file"]
        if name and name not in traces:
            traces[name] = _read_json(config.RUNS_DIR / name, warnings)
        trace = traces.get(name)
        # Early baseline and proposed runs shared a file name, so the later one overwrote
        # the earlier. Attach a trace only when its usage matches this run's CSV row.
        usage = (trace or {}).get("usage") or {}
        matches = bool(usage) and all(usage.get(k) == run[k] for k in USAGE_KEYS)
        run["trace_available"] = matches
        run["trace_event_counts"] = dict(Counter(
            e.get("kind") for e in trace.get("trace") or [])) if matches else None
    used = {r["strategy"] for r in runs}
    return _section(runs, "No saved orchestration runs.", warnings,
                    strategies=[{"id": k, "has_saved_runs": k in used} for k in orchestrator.STRATEGIES],
                    outcome_basis="self_reported_by_agent", count=len(runs), runs=runs)


def _memory_experiment(warnings: list) -> list:
    """Rows of the newest complete experiments/run_memory.py run (scores and sizes only, no answer text)."""
    for folder in sorted(config.RESULTS_DIR.glob("memory_noisy_*"), reverse=True) + \
            sorted(config.RESULTS_DIR.glob("memory_2*"), reverse=True):
        if (folder / "INTERRUPTED.txt").exists():
            continue
        try:
            rows = json.loads((folder / "answers.json").read_text(encoding="utf-8"))
        except (OSError, ValueError):
            warnings.append(f"Could not read {folder.name}")
            continue
        if rows:
            return [{"approach": f"{r['strategy']} ({r['model_config']})", "case_id": r["question"],
                     "metrics": {"passed": int(bool(r.get("passed"))), "context_tokens": r.get("context_tokens_proxy")},
                     "input_tokens": (r.get("usage") or {}).get("input_tokens")} for r in rows]
    return []


def memory_section(actor: ActorProfile) -> dict:
    warnings: list = []
    results = [r for r in _csv_runs(warnings) if (r["task"] or "").startswith("task2")]
    results = results or _memory_experiment(warnings)
    source, state = _workspace(warnings)
    records = [{k: m.get(k) for k in ("memory_id", "text", "matter", "visibility", "source_document_id",
                                      "source_version", "confidence")}
               for m in _visible(actor, state.memory.values(), state) if m.get("active", True)]
    lessons = [{k: l.get(k) for k in ("lesson_id", "lesson_text", "outcome", "trigger_tags", "matter", "visibility")}
               for l in _visible(actor, state.lessons.values(), state) if l.get("active", True)]
    return _section(results, "No saved memory comparison results.", warnings, actor_id=actor.actor_id,
                    strategies=[{"id": k, "description": MEMORY_DESCRIPTIONS.get(k)} for k in memory.STRATEGIES],
                    results=results, workspace_source=source, records=records, lessons=lessons)


def _may_see_question(actor: ActorProfile, question: dict, documents: dict) -> bool:
    """Findings are team_internal (investigate.persist_findings' default), and the reader
    must also be cleared for every client document the investigation was given."""
    matter = question["matter"]
    if not _allowed(actor, Record(org="O1", matter=matter, visibility="team_internal")):
        return False
    for ref in question.get("context_versions", []):
        doc = documents.get(tuple(ref.rsplit(":", 1)))
        if doc is None or not _allowed(actor, Record(org=doc.get("org", "O1"), matter=doc.get("matter", matter),
                                                     visibility=doc.get("visibility") or STRICTEST)):
            return False
    return True


def investigation(actor: ActorProfile) -> dict:
    warnings: list = []
    documents = story_runner.load_story_documents()
    questions = {qid: q for qid, q in research_runner.load_questions().items()
                 if _may_see_question(actor, q, documents)}
    runs = []
    # The newest scored comparison if there is one, otherwise the earlier per-question files.
    latest = sorted((d for d in config.RESULTS_DIR.glob("investigation_*") if (d / "scores.json").exists()))
    folder = latest[-1] if latest else config.RESULTS_DIR / "raw" / "research"
    for qid in questions:  # only open files for permitted questions
        for code in investigate.STRATEGIES:
            data = _read_json(folder / f"{qid}_{code}.json", warnings)
            if data is None:
                continue
            labels = Counter(c.get("label") or "unlabelled" for c in data.get("claims") or [])
            runs.append({**data, "question_id": qid, "strategy": code, "strategy_name": data.get("strategy"),
                         "claim_label_counts": dict(labels)})
    return _section(runs, "No investigation runs available to this user.", warnings, actor_id=actor.actor_id,
                    questions=[{"question_id": k, "question": q["question"]} for k, q in questions.items()],
                    count=len(runs), runs=runs)


def matter_a(actor: ActorProfile) -> dict:
    """The newest saved Task 1 demonstration on Matter A. Internal work product: the whole set is shown to the
    team; anyone else on the matter sees only the runs made for them; other users see nothing."""
    warnings: list = []
    team = _allowed(actor, Record(org="O1", matter="A", visibility="team_internal"))
    member = _allowed(actor, Record(org="O1", matter="A", visibility="matter_shared"))
    folders = sorted(d for d in config.RESULTS_DIR.glob("matter_a_*") if (d / "scores.json").exists())
    runs = []
    if folders and member:
        for score in json.loads((folders[-1] / "scores.json").read_text(encoding="utf-8")):
            if not (team or score.get("actor") == actor.actor_id) or "not_run" in score:
                continue
            data = _read_json(folders[-1] / f"{score['run']}_{score['strategy']}.json", warnings) or {}
            runs.append({**score, "request": data.get("request"), "brief": data.get("brief"),
                         "questions": data.get("clarification_questions") or [], "model": data.get("model"),
                         "plan": [{k: s.get(k) for k in ("id", "description", "tool", "depends_on", "status")}
                                  for s in data.get("plan") or []]})
    return _section(runs, "No saved Matter A demonstration available to this user.", warnings,
                    actor_id=actor.actor_id, folder=folders[-1].name if runs else None, runs=runs)


def workflow_section(actor: ActorProfile) -> dict:
    warnings: list = []
    replays = []
    if _allowed(actor, Record(org="O1", matter="A", visibility="team_internal")):
        # Replay exports drop per-record visibility, so their contents need the strictest tier.
        full = _allowed(actor, Record(org="O1", matter="A", visibility=STRICTEST))
        for code in workflow.ON_CHANGE_HANDLERS:
            data = _read_json(config.RESULTS_DIR / "raw" / f"story_{code}.json", warnings)
            if data is None:
                continue
            replays.append({"strategy": code, "turn_count": len(data.get("turns") or []),
                            "policy_violations": data.get("policy_violations"), "usage": data.get("usage"),
                            "details_restricted": not full,
                            "turns": data.get("turns") if full else None,
                            "final_state": data.get("final_state") if full else None})
    source, state = _workspace(warnings)
    documents = [{k: d.get(k) for k in ("document_id", "version", "kind", "matter", "visibility", "supersedes")}
                 for d in _visible(actor, state.documents.values(), state)]
    return _section(replays, "No story replay results available to this user.", warnings, actor_id=actor.actor_id,
                    strategies=[{"id": k, "description": WORKFLOW_DESCRIPTIONS.get(k)}
                                for k in workflow.ON_CHANGE_HANDLERS],
                    replays=replays,
                    workspace={"source": source, "documents": documents,
                               "tasks": _visible(actor, state.tasks.values(), state),
                               "calendar": _visible(actor, state.calendar.values(), state),
                               "proposals": _visible(actor, state.proposals.values(), state),
                               "approvals": _visible(actor, state.approval_records, state)})


def evaluation() -> dict:
    warnings: list = []
    runs = [r for r in _csv_runs(warnings) if (r["task"] or "").startswith("task5")]
    groups: dict = {}
    for run in runs:
        groups.setdefault((run["experiment_id"], run["approach"]), []).append(run)
    summary = []
    for (experiment, approach), members in groups.items():
        totals = {f"total_{k}": sum(m[k] or 0 for m in members) for k in USAGE_KEYS + ("cost",)}
        summary.append({"experiment_id": experiment, "approach": approach, "runs": len(members),
                        "outcomes": dict(Counter(str(m["metrics"].get("outcome") or "error") for m in members)),
                        "policy_violations": sum(m["metrics"].get("policy_violations") or 0 for m in members),
                        **{k: round(v, 6) for k, v in totals.items()}})
    # evaluators.compare_evaluators() output, if someone saves it as results/raw/evaluator*.json.
    comparisons = []
    for path in sorted((config.RESULTS_DIR / "raw").glob("evaluator*.json")):
        data = _read_json(path, warnings)
        if data is not None and isinstance(data.get("summary"), dict):
            comparisons.append({"file": path.name, "summary": data["summary"]})
        elif data is not None:
            warnings.append(f"Unexpected format in {path.name}")
    return _section(runs or comparisons, "No saved evaluation results.", warnings,
                    outcome_basis="self_reported_by_agent",
                    benchmark={"count": len(runs), "summary": summary, "runs": runs},
                    evaluators={"available": list(evaluators.EVALUATORS), "results": comparisons})
