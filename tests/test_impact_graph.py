"""Tests for the Evidence-to-Action Impact Graph: it must correctly connect documents, Task 2
facts, Task 3 findings and Task 4 proposals/approvals, identify what a new document version
affects, and ACTUALLY flag those items stale in state (not just report them). Also verifies
the end-to-end integration point: workflow.review_change uses the graph's findings to ground
(and correct) the model's own materiality judgement.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from core import impact_graph as ig
from core import permissions, tools, workflow, investigate
from core.state_store import SandboxState, Document
from core.fake_llm import FakeLLMGateway, ScriptedTurn


def seeded_state():
    state = SandboxState(run_id="impact-test", actor_id="nisha", matter="A", org="O1",
                          allowed_matters=("A",), allowed_visibility=("matter_shared", "team_internal", "lawyer_private"))
    state.add_document(Document(id="resp:v1", document_id="resp", version="v1",
                                 text="Payment made 28 March 2026.", matter="A", org="O1", visibility="matter_shared"))
    nisha = permissions.load_story_profiles()["nisha"]
    tools.tool_write_memory(state, nisha, text="Payment made 28 March 2026 per response v1.",
                             visibility="matter_shared", source_document_id="resp", source_version="v1")
    return state, nisha


def test_graph_connects_documents_facts_findings_and_proposals():
    state, nisha = seeded_state()
    fake_result = investigate.InvestigationResult(
        strategy="I-B", question_id="R01", issues=["payment date"], competing_interpretations=[],
        claims=[{"text": "Payment occurred 28 March 2026", "label": "supported", "issue": "payment date",
                 "evidence": [{"document_id": "resp", "source_version": "v1", "start": 0, "end": 10}]}],
        missing_evidence=[], recommended_next_steps=[], evidence_calls=[], usage={},
    )
    finding_ids = investigate.persist_findings(state, fake_result)
    tools.tool_prepare_action(state, nisha, operation="create_task", intent_id="follow_up", action_id="ACT-1",
                               payload={}, source_versions=[{"document_id": "resp", "version": "v1"}])

    graph = ig.build_graph(state)
    assert any(n.kind == "finding" for n in graph.nodes.values())
    assert any(n.kind == "proposal" for n in graph.nodes.values())
    finding_edges = graph.edges_to(ig._doc_node_id("resp", "v1"), relation="derived_from")
    assert finding_ids[0] in {e.source for e in finding_edges}
    proposal_edges = graph.edges_to(ig._doc_node_id("resp", "v1"), relation="depends_on")
    assert "proposal:ACT-1" in {e.source for e in proposal_edges}


def test_impact_of_new_version_flags_fact_finding_and_proposal_stale():
    state, nisha = seeded_state()
    fake_result = investigate.InvestigationResult(
        strategy="I-B", question_id="R01", issues=["payment date"], competing_interpretations=[],
        claims=[{"text": "Payment occurred 28 March 2026", "label": "supported", "issue": "payment date",
                 "evidence": [{"document_id": "resp", "source_version": "v1", "start": 0, "end": 10}]}],
        missing_evidence=[], recommended_next_steps=[], evidence_calls=[], usage={},
    )
    finding_ids = investigate.persist_findings(state, fake_result)
    tools.tool_prepare_action(state, nisha, operation="create_task", intent_id="follow_up", action_id="ACT-1",
                               payload={}, source_versions=[{"document_id": "resp", "version": "v1"}])
    mem_id = next(iter(state.memory))

    state.add_document(Document(id="resp:v2", document_id="resp", version="v2", supersedes="v1",
                                 text="Payment made 30 March 2026 (corrected).", matter="A", org="O1",
                                 visibility="matter_shared"))
    graph = ig.build_graph(state)
    report = ig.impact_of_new_version(graph, "resp", "v2")
    affected_kinds = {item["kind"] for item in report.affected}
    assert affected_kinds == {"fact", "finding", "proposal"}

    flagged = ig.apply_staleness_flags(state, report)
    assert flagged == 3
    assert state.findings[finding_ids[0]]["stale"] is True
    assert state.memory[mem_id]["flagged_for_review"] is True
    assert state.proposals["ACT-1"]["status"] == "needs_review"


def test_review_change_upgrades_materiality_when_graph_finds_a_dependency(monkeypatch):
    state, nisha = seeded_state()
    state.add_document(Document(id="resp:v2", document_id="resp", version="v2", supersedes="v1",
                                 text="Payment made 30 March 2026 (corrected).", matter="A", org="O1",
                                 visibility="matter_shared"))
    actors = permissions.load_story_profiles()
    turns = [
        ScriptedTurn(text=""),  # no tool call
        ScriptedTurn(text=json.dumps({"materiality": "none", "explanation": "looks purely administrative"})),
    ]
    llm = FakeLLMGateway(turns)
    wctx = workflow.WorkflowContext(state=state, llm=llm, allowed_tools=["read_memory"], actor_lookup=actors)

    review = workflow.review_change(wctx, "nisha", "resp v2 arrived", changed_documents=[("resp", "v2")])
    assert review["materiality"] != "none", "the graph found a real dependency; 'none' must be overridden"
    assert "upgraded from 'none'" in review["explanation"]
    assert len(review["impact_graph_affected"]) == 1
    mem_id = next(iter(state.memory))
    assert state.memory[mem_id]["flagged_for_review"] is True
