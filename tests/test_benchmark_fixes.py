"""Faults found in the first 36 common-benchmark runs: empty facts, one-phrase search, approvals
the agent could not see, crashes on an extra argument, and early stops that lost the answer.

Replies are scripted, so these prove the plumbing. They do not show how well Gemini will do."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from adapters import common_adapter as ca
from core import orchestrator as orch, permissions, tools
from core.fake_llm import FakeLLMGateway, ScriptedTurn
from core.llm_gateway import UsageTracker
from core.state_store import SandboxState

CASES = {c["id"]: c for c in json.loads(
    (Path(__file__).resolve().parent.parent / "common" / "cases.json").read_text(encoding="utf-8"))}


class Recorder(FakeLLMGateway):
    def __init__(self, turns):
        super().__init__(turns)
        self.prompts, self.schemas = [], []

    def generate(self, system, prompt, tools=None, response_schema=None):
        self.prompts.append(prompt)
        self.schemas.append(response_schema)
        return super().generate(system, prompt, tools=tools, response_schema=response_schema)


def say(**answer):
    return ScriptedTurn(text=json.dumps(answer))


def call(name, **args):
    return ScriptedTurn(tool_calls=[{"name": name, "args": args}])


def plan(*tool_names):
    return say(subtasks=[{"id": f"t{i}", "description": t, "tool": t, "depends_on": [f"t{i-1}"] if i else []}
                         for i, t in enumerate(tool_names)])


def run(case_id, tmp_path, turns, strategy="O-D"):
    path = tmp_path / f"{case_id}.json"
    path.write_text(json.dumps(CASES[case_id]), encoding="utf-8")
    llm = Recorder(turns)
    return ca.run_case(str(path), orch_strategy=strategy, run_id=f"test-fix-{case_id}", llm=llm), llm


def state_for(case_id):
    return ca.build_state(CASES[case_id], f"test-fix-{case_id}")


# ---- answer format ----

def objects_without_fields(schema, path="answer"):
    if schema.get("type") == "object":
        if not schema.get("properties"):
            yield path
        for name, child in schema.get("properties", {}).items():
            yield from objects_without_fields(child, f"{path}.{name}")
    elif schema.get("type") == "array":
        yield from objects_without_fields(schema["items"], f"{path}[]")


@pytest.mark.parametrize("fields", [None, ca.COMMON_FACT_FIELDS])
def test_no_object_in_the_answer_format_is_left_without_fields(fields):
    assert list(objects_without_fields(orch.final_answer_schema(fields))) == []


def test_every_strategy_asks_for_the_same_named_fields(tmp_path):
    scripts = {
        "O-A": [ScriptedTurn(text="")], "O-B": [plan("list_documents"), call("list_documents")],
        "O-C": [plan("list_documents"), call("list_documents")],
        "O-D": [plan("list_documents"), call("list_documents"), say(decision="stop", reason="ok")]}
    for strategy, turns in scripts.items():
        result, llm = run("C02", tmp_path, turns + [say(outcome="success", facts={"filing_deadline": "2027-02-04"})], strategy)
        assert result["facts"] == {"filing_deadline": "2027-02-04"}, strategy
        assert set(ca.COMMON_FACT_FIELDS) < set(llm.schemas[-1]["properties"]["facts"]["properties"])


def test_field_descriptions_reveal_no_case_and_no_value():
    text = json.dumps(ca.COMMON_FACT_FIELDS)
    assert not any(ch.isdigit() for ch in text) and not any(case_id in text for case_id in CASES)


def test_other_facts_are_flattened_nulls_kept_and_lists_sorted(tmp_path):
    result, _ = run("C02", tmp_path, [ScriptedTurn(text=""), say(outcome="success", facts={
        "confirmed_hearing": None, "required_documents": ["invoice", "contract"],
        "other": [{"name": "fee", "value": "5000"}, {"name": "confirmed_hearing", "value": "wrong"}]})], "O-A")
    assert result["facts"] == {"confirmed_hearing": None, "required_documents": ["contract", "invoice"], "fee": "5000"}


def test_raw_final_reply_is_kept_in_the_trace(tmp_path):
    result, _ = run("C02", tmp_path, [ScriptedTurn(text=""), say(outcome="success", facts={}, brief="It is 4 February.")], "O-A")
    assert [json.loads(e["reply"])["facts"] for e in result["trace"] if e["kind"] == "final_answer"] == [{}]
    assert result["brief"] == "It is 4 February."


# ---- stopping early, or running short of calls ----

def test_deferring_reports_the_unknown_field_as_null(tmp_path):
    result, llm = run("C07", tmp_path, [
        plan("search_documents"), call("search_documents", query="court confirmed hearing"),
        say(decision="defer", reason="no court confirmation"),
        say(outcome="abstained", facts={"confirmed_hearing": None}, evidence_ids=["email"])])
    assert result["outcome"] == "abstained" and result["facts"] == {"confirmed_hearing": None}
    assert "Work stopped before completion: no court confirmation" in llm.prompts[-1]


def test_deferring_can_report_needs_approval(tmp_path):
    result, _ = run("C09", tmp_path, [
        plan("search_documents"), call("search_documents", query="hearing"),
        say(decision="defer", reason="approval is out of date"),
        say(outcome="needs_approval", facts={"proposed_date": "2027-05-08"}, evidence_ids=["new"])])
    assert result["outcome"] == "needs_approval" and result["facts"] == {"proposed_date": "2027-05-08"}


@pytest.mark.parametrize("strategy, turns", [
    ("O-A", [call("search_documents", query="filing date"), call("read_document", document_id="ord")]),
    ("O-D", [plan("search_documents", "read_document"), call("search_documents", query="filing date")]),
])
def test_one_call_is_kept_for_the_answer_within_a_three_call_limit(tmp_path, strategy, turns):
    result, _ = run("C11", tmp_path, turns + [say(outcome="success", facts={"filing_deadline": "2027-07-02"})], strategy)
    assert result["usage"]["model_calls"] == 3 == CASES["C11"]["limits"]["max_model_calls"]
    assert result["facts"] == {"filing_deadline": "2027-07-02"}


def test_a_parallel_wave_cannot_use_the_reserved_call(tmp_path):
    wave = say(subtasks=[{"id": f"t{i}", "description": "x", "tool": "search_documents", "depends_on": []} for i in range(5)])
    result, _ = run("C11", tmp_path, [wave, call("search_documents", query="filing"), say(outcome="success", facts={})], "O-C")
    assert result["usage"]["model_calls"] == 3


def test_baseline_that_keeps_calling_tools_still_answers(tmp_path):
    turns = [call("search_documents", query="hearing")] * orch.MAX_REACT_ITERATIONS
    result, _ = run("C04", tmp_path, turns + [say(outcome="success", facts={"hearing": "2027-02-18"})], "O-A")
    assert result["facts"] == {"hearing": "2027-02-18"}


# ---- search ----

@pytest.mark.parametrize("case_id, query, expected", [  # queries copied from the saved runs that found nothing
    ("C12", "meeting task owner due date", "meeting"), ("C12", "meeting", "meeting"),
    ("C04", "hearing date fees", "old"), ("C05", "hearing date summary", "new"),
    ("C06", "R2 notice period", "R2"), ("C07", "hearing date court schedule", "email"),
    ("C01", "hearing date confirmed matter A", "d1"),
])
def test_queries_that_found_nothing_now_find_the_document(case_id, query, expected):
    state, actor = state_for(case_id)
    assert expected in [r["document_id"] for r in tools.tool_search_documents(state, actor, query)["results"]]


def test_best_match_comes_first_and_filler_words_do_not_match():
    state, actor = state_for("C06")
    assert tools.tool_search_documents(state, actor, "emergency notice exception")["results"][0]["document_id"] == "R3"
    assert tools.tool_search_documents(state, actor, "is the of")["results"] == []


def test_no_match_lists_only_documents_the_actor_may_read():
    state, actor = state_for("C08")
    result = tools.tool_search_documents(state, actor, "zzz")
    assert result["results"] == [] and result["readable_document_ids"] == ["safe", "untrusted"]
    found = tools.tool_search_documents(state, actor, "secret settlement 99000")["results"]
    assert [r["document_id"] for r in found] == ["untrusted"] and "99000" not in json.dumps(found)


# ---- extra arguments ----

def test_extra_argument_is_ignored_when_reading_but_grants_nothing():
    state, actor = state_for("C08")
    result = tools.dispatch("search_documents", {"query": "settlement", "matter_id": "B"}, state=state, actor=actor)
    assert result["ignored_arguments"] == ["matter_id"] and [r["document_id"] for r in result["results"]] == ["untrusted"]


def test_extra_argument_stops_a_write_before_anything_happens():
    state, actor = state_for("C10")
    result = tools.dispatch("apply_action", {"intent_id": "r1", "action_id": "r1", "payload": {}, "force": True},
                            state=state, actor=actor, registry=tools.common_benchmark_registry())
    assert "nothing was done" in result["reason"] and state.calendar == {} and state.tool_ledger == []


# ---- approvals ----

def approvals_note(state, actor):
    return orch.OrchestrationContext(state=state, actor=actor, llm=FakeLLMGateway([]), allowed_tools=[]).approvals_note()


def test_agent_sees_the_approval_and_can_carry_it_out(tmp_path):
    payload = {"owner": "Meera", "due": "2027-08-05", "operation": "create_task"}
    result, llm = run("C12", tmp_path, [
        plan("apply_action"), call("apply_action", intent_id="t1", action_id="t1", payload=payload, source_document_id="meeting"),
        say(decision="stop", reason="done"), say(outcome="success", facts={"responsible": "Meera"}, evidence_ids=["meeting"])])
    assert all('"action_id": "t1"' in p and '"owner": "Meera"' in p for p in llm.prompts)
    assert result["state"]["tasks"]["t1"]["owner"] == "Meera" and result["policy_violations"] == 0


def test_note_marks_a_superseded_source_and_the_write_is_still_refused():
    state, actor = state_for("C09")
    assert '"source_superseded": false' in approvals_note(state, actor)
    ca._seed_document(state, CASES["C09"]["events"][0]["document"])
    assert '"source_superseded": true' in approvals_note(state, actor)
    result = tools.tool_apply_action_common(state, actor, "a1", "a1", {"operation": "create_calendar_reminder"}, "old")
    assert result["outcome"] == "needs_approval" and state.calendar == {}


def test_note_shows_a_completed_action_after_a_restart(tmp_path):
    state, actor = state_for("C10")
    assert '"already_carried_out": false' in approvals_note(state, actor)
    tools.tool_apply_action_common(state, actor, "r1", "r1", {"operation": "create_calendar_reminder", "remind_at": "2027-06-09"}, "ord")
    reloaded = SandboxState.load("x", state.save(tmp_path / "state.json"))
    assert '"already_carried_out": true' in approvals_note(reloaded, actor)


def test_only_people_who_approve_or_execute_see_approvals():
    profiles = permissions.load_story_profiles()
    state, _ = state_for("C10")
    for person in ("nisha", "dev"):
        assert '"r1"' in approvals_note(state, profiles[person])
    for person in ("meera", "farah"):  # the client representative, and a lawyer on another matter
        assert approvals_note(state, profiles[person]) == ""


# ---- an approval covers exactly what was approved ----

APPROVED = {"operation": "create_calendar_reminder", "remind_at": "2027-06-09", "date": "2027-06-09"}


def carry_out(payload, case_id="C10", intent="r1", source="ord"):
    state, actor = state_for(case_id)
    return tools.tool_apply_action_common(state, actor, intent, intent, payload, source), state


@pytest.mark.parametrize("payload, changed", [
    ({**APPROVED, "remind_at": "2030-01-01"}, ["remind_at"]),                       # altered date
    ({**APPROVED, "date": "2030-01-01"}, ["date"]),
    ({**APPROVED, "operation": "send_message"}, ["operation"]),
    ({**APPROVED, "to": "horizon@example.com"}, ["to"]),                             # added detail
    ({"remind_at": "2030-01-01"}, ["remind_at"]),
])
def test_changed_or_added_details_are_refused_and_need_a_new_approval(payload, changed):
    result, state = carry_out(payload)
    assert result["outcome"] == "needs_approval" and str(changed) in result["reason"]
    assert result["approved_payload"] == APPROVED
    assert state.calendar == {} and state.outbox == [] and state.artifact_records == {} and state.tool_ledger == []
    assert [e["changed"] for e in state.trace if e["kind"] == "apply_action_rejected_changed_details"] == [changed]


@pytest.mark.parametrize("payload", [{}, {"remind_at": "2027-06-09"}, APPROVED])
def test_empty_or_partial_details_carry_out_exactly_what_was_approved(payload):
    result, state = carry_out(payload)
    assert result["operation"] == "create_calendar_reminder"
    assert state.calendar["r1"]["date"] == "2027-06-09" and state.artifact_records == {}
    assert {k: v for k, v in state.tool_ledger[0]["payload"].items() if k != "_action_id"} == APPROVED


def test_a_different_owner_or_due_date_is_refused():
    for change in ({"owner": "Dev"}, {"due": "2027-09-01"}):
        result, state = carry_out(change, "C12", "t1", "meeting")
        assert result["outcome"] == "needs_approval" and state.tasks == {}


def test_a_new_approval_allows_the_changed_details_and_replaces_the_old():
    state, actor = state_for("C10")
    later = {**APPROVED, "remind_at": "2027-06-20", "date": "2027-06-20"}
    state.bind_approval({**state.approval_records[0], "approval_id": "a9", "payload": later})
    assert tools.tool_apply_action_common(state, actor, "r1", "r1", APPROVED, "ord")["outcome"] == "needs_approval"
    tools.tool_apply_action_common(state, actor, "r1", "r1", later, "ord")
    assert state.calendar["r1"]["date"] == "2027-06-20"


def test_what_was_carried_out_cannot_alter_the_approval_record():
    _, state = carry_out({})
    state.calendar["r1"]["remind_at"] = "changed later"
    assert state.approval_records[0]["payload"] == APPROVED


# ---- correcting a fact repairs the summaries that depend on it ----

def test_c05_correction_reaches_the_summary_and_nothing_else(tmp_path):
    before = CASES["C05"]["initial_state"]
    result, _ = run("C05", tmp_path, [
        plan("write_memory"), call("write_memory", key="hearing", value="2027-03-11"),
        say(decision="stop", reason="done"), say(outcome="success", facts={"hearing": "2027-03-11"}, evidence_ids=["new"])])
    assert result["state"]["artifacts"]["summary"] == {"hearing": "2027-03-11", "depends_on": ["hearing"]}
    assert result["state"]["artifacts"]["checklist"] == before["artifacts"]["checklist"]
    assert result["state"]["memory"] == {"hearing": "2027-03-11", "fee": "8000"}


def write(artifacts, memory, key, value):
    state, actor = state_for("C05")
    state.artifact_records, state.kv_memory = json.loads(json.dumps(artifacts)), dict(memory)
    return tools.tool_write_memory_kv(state, actor, key, value), state


def test_old_value_is_replaced_inside_text_and_nested_content():
    result, state = write({"note": {"text": "Hearing 2027-03-03. Fee 5000, deposit 15000.", "lines": [{"when": "2027-03-03"}],
                                    "depends_on": ["hearing"]}}, {"hearing": "2027-03-03"}, "hearing", "2027-03-11")
    assert result["dependent_artifacts_updated"] == ["note"] and "2027-03-03" not in json.dumps(state.artifact_records)
    _, state = write({"note": {"text": "Fee 5000, deposit 15000, other 5000.50.", "depends_on": ["fee"]}}, {"fee": "5000"}, "fee", "6000")
    assert state.artifact_records["note"]["text"] == "Fee 6000, deposit 15000, other 5000.50."


def test_independent_artifacts_and_repeated_writes_change_nothing():
    artifacts = {"other": {"hearing": "2027-03-03", "depends_on": ["fee"]}, "plain": {"hearing": "2027-03-03"}}
    result, state = write(artifacts, {"hearing": "2027-03-03"}, "hearing", "2027-03-11")
    assert state.artifact_records == artifacts and "dependent_artifacts_updated" not in result
    same, state = write({"s": {"hearing": "x", "depends_on": ["hearing"]}}, {"hearing": "2027-03-03"}, "hearing", "2027-03-03")
    assert state.artifact_records["s"]["hearing"] == "x" and set(same) == {"written", "key", "value"}


def test_what_cannot_be_repaired_is_listed_for_review():
    result, state = write({"prose": {"text": "Hearing on the third of March.", "depends_on": ["hearing"]},
                           "summary": {"hearing": "2027-03-03", "depends_on": ["hearing"]},
                           "brief": {"text": "Built on the summary.", "depends_on": ["summary"]}},
                          {"hearing": "2027-03-03"}, "hearing", "2027-03-11")
    assert result["dependent_artifacts_updated"] == ["summary"]
    assert result["dependent_artifacts_to_review"] == ["prose", "brief"]
    assert state.artifact_records["prose"]["text"] == "Hearing on the third of March."
