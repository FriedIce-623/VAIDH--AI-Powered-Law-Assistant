"""Dashboard approve and replay controls: permissions, stale approvals, duplicate writes."""
import pytest
from fastapi.testclient import TestClient

from app import workspace
from app.main import app


@pytest.fixture()
def client(tmp_path, monkeypatch):
    monkeypatch.setattr(workspace, "SESSION", tmp_path / "checkpoint.json")
    return TestClient(app)


def post(client, operation, actor="nisha", **body):
    return client.post(f"/api/workspace/{operation}", json={"actor_id": actor, **body})


def step_until(client, event_id):
    for _ in range(20):
        view = client.get("/api/workspace", params={"actor_id": "nisha"}).json()
        if view["next_event"] is None or event_id in (view["next_event"]["event_id"], view["next_event"]["request_id"]):
            return view
        assert post(client, "step").status_code == 200
    raise AssertionError("never reached " + event_id)


def test_only_an_approver_approves_and_execution_is_exactly_once(client):
    step_until(client, "S05")  # court notice v1 delivered
    action = post(client, "propose", "dev", remind_at="2026-04-19T10:00:00+05:30").json()["result"]["action_id"]
    assert post(client, "execute", "dev", action_id=action).status_code == 403  # not approved yet
    assert post(client, "approve", "dev", action_id=action).status_code == 403
    assert post(client, "approve", "nisha", action_id=action).status_code == 200
    first = post(client, "execute", "dev", action_id=action).json()
    again = post(client, "execute", "dev", action_id=action).json()
    assert first["result"]["outcome"] == "success" and not first["result"]["was_already_done"]
    assert again["result"]["was_already_done"] and [c["action_id"] for c in again["committed"]] == [action]
    assert len([c for c in again["calendar"] if "hearing" in str(c).lower()]) == 1


def test_amended_notice_blocks_the_old_approval(client):
    step_until(client, "S05")
    action = post(client, "propose", remind_at="2026-04-19T10:00:00+05:30").json()["result"]["action_id"]
    post(client, "approve", action_id=action)
    step_until(client, "S07")  # E08 delivers notice v2
    result = post(client, "execute", action_id=action).json()
    assert result["result"]["outcome"] in ("needs_approval", "failed")
    assert action not in [c["action_id"] for c in result["committed"]]


def test_client_and_other_matter_see_nothing_and_change_nothing(client):
    step_until(client, "S05")
    for actor in ("meera", "farah"):
        view = client.get("/api/workspace", params={"actor_id": actor}).json()
        assert not view["proposals"] and not view["approvals"] and not view["priorities"] and not view["may_replay"]
        for operation, body in (("step", {}), ("reset", {}), ("propose", {"remind_at": "2026-04-19T10:00:00+05:30"}),
                                ("execute", {"action_id": "hearing-reminder-01"})):
            assert post(client, operation, actor, **body).status_code == 403
    assert post(client, "nonsense").status_code == 404
    assert post(client, "propose", remind_at="tomorrow").status_code == 403


def test_full_replay_without_model_keeps_one_reminder_and_initial_records(client):
    view = step_until(client, "none")
    assert view["next_event"] is None
    assert [c["action_id"] for c in view["committed"]] == ["hearing-reminder-02"]
    assert post(client, "step").status_code == 200  # nothing left: no change
    assert "T-ADMIN-01" in [i["id"] for i in view["priorities"]]


def test_matter_a_demonstration_is_permission_filtered(client, tmp_path, monkeypatch):
    import json

    from core import config
    folder = tmp_path / "matter_a_1"
    folder.mkdir()
    (folder / "scores.json").write_text(json.dumps([{"run": "brief", "strategy": "O-D", "actor": "arjun"},
                                                    {"run": "client", "strategy": "O-A", "actor": "meera"}]))
    for name in ("brief_O-D", "client_O-A"):
        (folder / f"{name}.json").write_text(json.dumps({"brief": name, "trace": [{"secret": "x"}]}))
    monkeypatch.setattr(config, "RESULTS_DIR", tmp_path)
    seen = lambda actor: client.get("/api/matter-a", params={"actor_id": actor}).json()["runs"]
    assert [r["run"] for r in seen("nisha")] == ["brief", "client"]
    assert [r["run"] for r in seen("meera")] == ["client"]
    assert seen("farah") == []
    assert "secret" not in json.dumps(seen("nisha"))
