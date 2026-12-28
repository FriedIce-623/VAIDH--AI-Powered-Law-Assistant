"""Priority ordering, proposal retirement and step-through replay."""
from adapters import story_runner as sr
from core import permissions, priority, workflow

PROFILES = permissions.load_story_profiles()
DOCS = sr.load_story_documents()
NOW = "2026-04-10T09:00:00+05:30"


def item(i, due=None, kind="task", depends_on=(), superseded=()):
    return {"id": i, "kind": kind, "title": i, "owner": "dev", "due": due, "depends_on": list(depends_on),
            "superseded": list(superseded), "next_step": "x", "matter": "A", "visibility": "team_internal"}


def ids(items):
    return [i["id"] for i in priority.order(items, NOW)]


def test_tiers_order_invalid_overdue_near_later_undated():
    items = [item("undated"), item("later", "2026-06-01"), item("soon", "2026-04-12T10:00:00+05:30"),
             item("overdue", "2026-04-01"), item("fortnight", "2026-04-20"),
             item("invalid", "2026-06-01", "approved_action", superseded=["d:v1"])]
    assert ids(items) == ["invalid", "overdue", "soon", "fortnight", "later", "undated"]


def test_same_time_prefers_ready_action_then_proposal_then_task_then_id():
    due = "2026-04-12T10:00:00+05:30"
    items = [item("b-task", due), item("a-task", due), item("p", due, "proposal"), item("a", due, "approved_action")]
    assert ids(items) == ["a", "p", "a-task", "b-task"]


def test_prerequisite_comes_first_and_inherits_urgency():
    items = [item("middle", "2026-04-13"), item("urgent", "2026-04-11", depends_on=["prep"]), item("prep")]
    ordered = priority.order(items, NOW)
    assert [i["id"] for i in ordered] == ["prep", "urgent", "middle"]
    assert "more urgent work waits" in ordered[0]["reason"]


def test_edge_cases_empty_cycle_missing_dependency_and_bad_date():
    assert priority.order([], NOW) == []
    assert sorted(ids([item("x", depends_on=["y"]), item("y", depends_on=["x"])])) == ["x", "y"]
    assert ids([item("x", depends_on=["ghost"])]) == ["x"]
    assert ids([item("bad", "next week"), item("ok", "2026-04-11")]) == ["ok", "bad"]
    assert priority.order([item("x", "2026-04-11")], "")[0]["tier"] == 6  # no clock: no urgency claimed


def test_priorities_respect_permissions_and_flag_superseded_approval():
    state = sr.build_initial_state("prio")
    sr.deliver_document_version(state, "matter-a-court-notice", "v1", DOCS)
    state.bind_approval(sr.load_requests()["S05"]["approval_record"])
    state.clock = NOW
    nisha = priority.prioritise(state, PROFILES["nisha"])
    # The admin task is due 15 April, before the 19 April reminder, so it is listed first.
    assert [(i["id"], i["tier"]) for i in nisha] == [("T-ADMIN-01", 4), ("hearing-reminder-01", 4)]
    assert priority.prioritise(state, PROFILES["meera"]) == []
    assert priority.prioritise(state, PROFILES["farah"]) == []
    sr.deliver_document_version(state, "matter-a-court-notice", "v2", DOCS)
    first = priority.prioritise(state, PROFILES["nisha"])[0]
    assert first["tier"] == 1 and "court-notice:v1" in first["reason"]


def test_outdated_proposals_are_cancelled_or_replaced():
    state = sr.build_initial_state("retire")
    sr.deliver_document_version(state, "matter-a-court-notice", "v1", DOCS)
    old = {"action_id": "p1", "intent_id": "h", "payload": {}, "status": "needs_approval",
           "source_versions": [{"document_id": "matter-a-court-notice", "version": "v1"}]}
    state.proposals = {"p0": {**old, "action_id": "p0"}, "p1": old}
    workflow.retire_outdated_proposals(state)
    assert state.proposals["p0"]["status"] == "replaced" and old["status"] == "needs_approval"
    sr.deliver_document_version(state, "matter-a-court-notice", "v2", DOCS)
    workflow.retire_outdated_proposals(state)
    assert old["status"] == "cancelled"


def test_standing_instructions_are_permission_filtered():
    state = sr.build_initial_state("standing")
    workflow.record_request(state, "S04", "dev", "Remind at 10:00 the day before.")
    assert "Remind at 10:00" in workflow.standing_context(state, PROFILES["nisha"])
    assert "Remind at 10:00" not in workflow.standing_context(state, PROFILES["meera"])
    assert workflow.standing_context(state, PROFILES["farah"]) == ""


def test_step_through_replay_applies_one_event_at_a_time_without_a_model(tmp_path):
    class NoModel:
        class usage:
            model_calls = tool_calls = 0

            @staticmethod
            def as_dict():
                return {}

    ck = tmp_path / "s.json"
    first = sr.replay("W-B", llm=NoModel(), run_id="step", checkpoint=ck, max_events=1, model_turns=False)
    assert first["paused"] and first["processed"] == 1
    second = sr.replay("W-B", llm=NoModel(), run_id="step", checkpoint=ck, max_events=1, model_turns=False)
    assert len(second["remaining"]) == len(first["remaining"]) - 1
