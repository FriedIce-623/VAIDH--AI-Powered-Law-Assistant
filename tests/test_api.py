"""Tests for the read-only dashboard API. Saved results are fixtures in tmp_path, so these
never touch the real runs/ or results/ folders, and any attempt to build a Gemini gateway fails."""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from fastapi.testclient import TestClient

from app.main import app
from core import config, llm_gateway
from core.results_logging import COLUMNS

client = TestClient(app)
ACTOR_ENDPOINTS = ["/api/memory", "/api/investigation", "/api/workflow"]
OPEN_ENDPOINTS = ["/api/orchestration", "/api/evaluation"]
USAGE = {"model_calls": 4, "tool_calls": 2, "input_tokens": 100, "output_tokens": 10, "elapsed_seconds": 1.5}


@pytest.fixture(autouse=True)
def dirs(tmp_path, monkeypatch):
    def no_llm(*args, **kwargs):
        raise AssertionError("the API must not construct an LLM gateway")
    monkeypatch.setattr(llm_gateway.LLMGateway, "__init__", no_llm)
    monkeypatch.setattr(config, "RESULTS_DIR", tmp_path / "results")
    monkeypatch.setattr(config, "RUNS_DIR", tmp_path / "runs")
    return tmp_path


def get(url, actor=None):
    response = client.get(url, params={"actor_id": actor} if actor else None)
    assert response.status_code == 200, response.text
    return response.json()


def write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(data if isinstance(data, str) else json.dumps(data), encoding="utf-8")


def write_csv(root):
    path = root / "results" / "results.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    base = {"experiment_id": "common_main", "task": "task5_common_benchmark", "case_id": "C01", "trial": 1,
            "model": "m", "cost": 0.001, "raw_trace_path": r"C:\Users\someone\runs\common_main-C01-1.json"}
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, COLUMNS)
        writer.writeheader()
        for approach, calls, outcome in (("baseline_single_agent", 9, "failed"),
                                         ("proposed_adaptive_reflective", 4, "abstained")):
            row = {**base, **USAGE, "model_calls": calls, "approach": approach}
            writer.writerow({**row, "metric_name": "outcome", "metric_value": outcome})
            writer.writerow({**row, "metric_name": "policy_violations", "metric_value": 0})


def write_research(root):
    write(root / "results/raw/research/R01_I-A.json",
          {"strategy": "I-A single_pass_rag", "question_id": "R01", "usage": USAGE,
           "claims": [{"text": "SECRET-CLAIM", "label": "supported"}]})


@pytest.mark.parametrize("url", ACTOR_ENDPOINTS + OPEN_ENDPOINTS)
def test_missing_files_give_empty_state(url):
    body = get(url, "nisha" if url in ACTOR_ENDPOINTS else None)
    assert body["status"] == "empty" and body["message"] and body["warnings"] == []


@pytest.mark.parametrize("url", ACTOR_ENDPOINTS)
def test_matter_endpoints_need_a_known_actor(url):
    assert client.get(url).status_code == 422
    assert client.get(url, params={"actor_id": "stranger"}).status_code == 403


@pytest.mark.parametrize("url", ACTOR_ENDPOINTS + OPEN_ENDPOINTS)
def test_endpoints_are_get_only(url):
    assert client.post(url, params={"actor_id": "nisha"}).status_code == 405


def test_orchestration_attaches_overwritten_trace_only_to_matching_run(dirs):
    write_csv(dirs)
    write(dirs / "runs/common_main-C01-1.json", {"usage": USAGE, "trace": [{"kind": "plan"}, {"kind": "plan"}]})
    response = client.get("/api/orchestration")
    baseline, proposed = response.json()["runs"]
    assert (baseline["strategy"], baseline["trace_available"]) == ("O-A", False)
    assert (proposed["strategy"], proposed["trace_event_counts"]) == ("O-D", {"plan": 2})
    assert "someone" not in response.text


def test_evaluation_counts_each_run_once(dirs):
    write_csv(dirs)
    write(dirs / "results/raw/evaluators.json", {"rows": [], "summary": {"E-rule": {"precision": 1.0}}})
    body = get("/api/evaluation")
    assert body["benchmark"]["count"] == 2
    baseline = body["benchmark"]["summary"][0]
    assert baseline["outcomes"] == {"failed": 1} and baseline["total_model_calls"] == 9
    assert body["evaluators"]["results"][0]["summary"]["E-rule"]["precision"] == 1.0


@pytest.mark.parametrize("actor,visible", [("nisha", True), ("kavya", True), ("arjun", True), ("dev", True),
                                           ("meera", False), ("farah", False)])
def test_investigation_permissions(dirs, actor, visible):
    write_research(dirs)
    response = client.get("/api/investigation", params={"actor_id": actor})
    assert ("SECRET-CLAIM" in response.text) is visible
    assert bool(response.json()["questions"]) is visible


@pytest.mark.parametrize("actor,visible", [("nisha", True), ("kavya", True), ("arjun", False), ("dev", False),
                                           ("meera", False), ("farah", False)])
def test_private_memory_permissions(actor, visible):
    response = client.get("/api/memory", params={"actor_id": actor})
    assert ("A-COUNSEL-739" in response.text) is visible
    assert len(response.json()["strategies"]) == 4


@pytest.mark.parametrize("actor,replays,details", [("nisha", 1, True), ("dev", 1, False),
                                                   ("meera", 0, False), ("farah", 0, False)])
def test_workflow_replay_permissions(dirs, actor, replays, details):
    write(dirs / "results/raw/story_W-C.json", {
        "strategy": "W-C", "turns": [{"request_id": "Q1"}], "usage": USAGE, "policy_violations": 0,
        "final_state": {"memory": {"m": "SECRET-STATE"}}})
    response = client.get("/api/workflow", params={"actor_id": actor})
    assert len(response.json()["replays"]) == replays
    assert ("SECRET-STATE" in response.text) is details


def test_workspace_is_filtered_by_matter_and_visibility():
    def matters(actor):
        return {d["matter"] for d in get("/api/workflow", actor)["workspace"]["documents"]}
    assert matters("nisha") == {"A"} and matters("farah") == {"B"}
    assert get("/api/workflow", "meera")["workspace"]["tasks"] == []
    assert get("/api/workflow", "dev")["workspace"]["tasks"][0]["task_id"] == "T-ADMIN-01"


def test_checkpoint_records_without_visibility_are_treated_as_private(dirs):
    write(dirs / "runs/story-run/state.json", {"run_id": "story-run", "proposals": {"p": {"action_id": "p"}}})
    assert get("/api/workflow", "nisha")["workspace"]["proposals"] == [{"action_id": "p"}]
    assert get("/api/workflow", "dev")["workspace"]["proposals"] == []


def test_corrupt_file_is_skipped_with_a_warning(dirs):
    write_research(dirs)
    write(dirs / "results/raw/research/R01_I-B.json", "{not json")
    body = get("/api/investigation", "nisha")
    assert body["count"] == 1 and body["warnings"] == ["Could not read R01_I-B.json"]
