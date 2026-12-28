"""Memory integration, stale approvals, memory permissions and experiment switches."""
from pathlib import Path

from adapters import story_runner as sr
from core import memory, orchestrator, permissions, tools
from core.fake_llm import FakeLLMGateway
from core.llm_gateway import LLMResponse

PROFILES = permissions.load_story_profiles()
DOCS = sr.load_story_documents()


class Recorder(FakeLLMGateway):
    def __init__(self):
        super().__init__([LLMResponse(text='{"outcome":"success","facts":{}}', tool_calls=[], raw_usage={})] * 4)
        self.prompts = []

    def generate(self, system, prompt, tools=None, response_schema=None):
        self.prompts.append(system + "\n" + prompt)
        return super().generate(system, prompt, tools=tools, response_schema=response_schema)


def seeded(run_id):
    state = sr.build_initial_state(run_id)
    nisha = PROFILES["nisha"]
    old = tools.tool_write_memory(state, nisha, "Horizon payment date stated as 28 March.")["memory_id"]
    tools.tool_write_memory(state, nisha, "Horizon payment date stated as 30 March.", supersedes=old)
    gone = tools.tool_write_memory(state, nisha, "Horizon payment reference DELETED-MARKER.")["memory_id"]
    tools.tool_forget_memory(state, nisha, gone, "entered in error")
    return state


def prompts_for(strategy, actor="nisha"):
    llm = Recorder()
    ctx = orchestrator.OrchestrationContext(state=seeded(f"final-{strategy}-{actor}"), actor=PROFILES[actor],
                                            llm=llm, allowed_tools=[], memory_strategy=strategy)
    orchestrator.run_strategy("O-A", "What payment date does Horizon state?", ctx)
    return "\n".join(llm.prompts)


def test_memory_strategy_changes_the_prompt():
    none, recent, structured = prompts_for(None), prompts_for("M-A"), prompts_for("M-C")
    assert "Matter memory available" not in none
    assert "28 March" in recent and "30 March" in recent
    assert "30 March" in structured and "28 March" not in structured


def test_memory_block_respects_visibility_and_deletion():
    for strategy in memory.STRATEGIES:
        assert "DELETED-MARKER" not in prompts_for(strategy)
        for actor in ("meera", "farah", "arjun"):
            assert "A-COUNSEL-739" not in prompts_for(strategy, actor)


def test_memory_run_never_opens_evaluator_files(monkeypatch):
    real = Path.read_text

    def guard(self, *a, **k):
        assert self.name not in ("expected.json", "reference_evidence.json") and "SEALED" not in self.name
        return real(self, *a, **k)

    monkeypatch.setattr(Path, "read_text", guard)
    prompts_for("M-D")


def test_newer_source_version_blocks_approved_write():
    state = sr.build_initial_state("final-stale")
    sr.deliver_document_version(state, "matter-a-court-notice", "v1", DOCS)
    approval = sr.load_requests()["S05"]["approval_record"]
    state.bind_approval(approval)
    sr.deliver_document_version(state, "matter-a-court-notice", "v2", DOCS)
    result = tools.tool_apply_action(state, PROFILES["dev"], approval["intent_id"], approval["action_id"],
                                     approval["payload"], approval["source_versions"])
    assert result["outcome"] == "needs_approval" and not state.tool_ledger


def test_cannot_supersede_a_record_without_access():
    state = sr.build_initial_state("final-supersede")
    result = tools.tool_write_memory(state, PROFILES["arjun"], "x", visibility="team_internal",
                                     supersedes="MEM-PRIVATE-01")
    assert not result["written"] and state.memory["MEM-PRIVATE-01"]["active"]


def test_prompt_addendum_is_off_by_default_and_applied_when_set():
    ctx = orchestrator.OrchestrationContext(state=seeded("final-add"), actor=PROFILES["nisha"], llm=Recorder(),
                                            allowed_tools=[])
    base = ctx.system()
    ctx.prompt_addendum = "ADDENDUM-X"
    assert "ADDENDUM-X" not in base and ctx.system().endswith("ADDENDUM-X")


def test_replay_submits_queued_writes_blocks_stale_one_and_survives_a_new_process(tmp_path):
    """No model judgement: every turn just answers, so the runner's queued writes drive E08 and E10."""
    class Silent(FakeLLMGateway):
        def __init__(self):
            super().__init__([])

        def generate(self, system, prompt, tools=None, response_schema=None):
            self.turns.append(LLMResponse(text='{"outcome":"success","facts":{},"materiality":"none",'
                                               '"explanation":"x"}', tool_calls=[], raw_usage={}))
            return super().generate(system, prompt, tools=tools, response_schema=response_schema)

    checkpoint = tmp_path / "ck.json"
    first = sr.replay("W-A", llm=Silent(), run_id="final-replay", checkpoint=checkpoint)
    assert first == {"restart": True}
    out = sr.replay("W-A", llm=Silent(), run_id="final-replay", checkpoint=checkpoint)
    assert [e["action_id"] for e in out["tool_ledger"]] == ["hearing-reminder-02"]
    assert out["process_restarts"] == 1 and not tools.BEFORE_WRITE_HOOKS
    assert any(e["kind"] == "apply_action_rejected_stale_approval" for e in out["trace"])
    assert any(e["kind"] == "fault_fired_after_commit" for e in out["trace"])


def test_run_endpoint_rejects_unknown_input_without_running(monkeypatch):
    from fastapi.testclient import TestClient
    from app.main import app
    import subprocess

    monkeypatch.setattr(subprocess, "run", lambda *a, **k: (_ for _ in ()).throw(AssertionError("ran")))
    client = TestClient(app)
    assert client.post("/api/run", json={"case_id": "../x"}).status_code == 422
    assert client.post("/api/run", json={"case_id": "C10", "strategy": "O-Z"}).status_code == 422
    assert len(client.get("/api/cases").json()) == 12


def test_repeated_memory_write_is_ignored_and_listed_ids_are_superseded():
    state = sr.build_initial_state("final-dedup")
    nisha = PROFILES["nisha"]
    a = tools.tool_write_memory(state, nisha, "Date is 28 March.")["memory_id"]
    b = tools.tool_write_memory(state, nisha, "Date was 29 March.")["memory_id"]
    new = tools.tool_write_memory(state, nisha, "Date is 30 March.", supersedes=f"{a}, {b}")["memory_id"]
    count = len(state.memory)
    again = tools.tool_write_memory(state, nisha, "Date is 30 March.")
    assert not again["written"] and again["memory_id"] == new and len(state.memory) == count
    assert not state.memory[a]["active"] and not state.memory[b]["active"] and state.memory[new]["active"]
