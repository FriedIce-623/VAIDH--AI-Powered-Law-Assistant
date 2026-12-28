"""Tests for adapters/research_runner.py: permitted-context assembly must match each
question's actor and never leak undelivered or out-of-visibility story documents, and
running a strategy end-to-end must never touch research/reference_evidence.json.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from adapters import research_runner as rr
from core.fake_llm import FakeLLMGateway, ScriptedTurn


def test_load_questions_has_r01_r02_r03():
    questions = rr.load_questions()
    assert set(questions) == {"R01", "R02", "R03"}


def test_r01_context_matches_kavya_permissions_and_excludes_undelivered_notices():
    questions = rr.load_questions()
    r01 = questions["R01"]
    assert r01["actor_id"] == "kavya"
    context = rr.build_permitted_context(r01)
    assert "matter-a-response" in context  # v2 listed and permitted
    assert "court_notice" not in context.lower()  # not in context_versions at all
    assert "petition" in context.lower()


def test_build_question_dict_includes_offered_passage_as_a_challenge_not_an_authority():
    questions = rr.load_questions()
    r01 = questions["R01"]
    q = rr.build_question_dict(r01)
    assert "OFFERED" in q["question"]
    assert "challenge to test" in q["question"]


def test_run_question_never_imports_reference_evidence(monkeypatch):
    from core import investigate as inv

    def fake_gather(question, profile, top_k=6):
        passages = []
        call = inv.EvidenceCall(kind="retrieve", detail={"query": question, "profile": profile, "top_k": top_k, "n_results": 0})
        return passages, call

    monkeypatch.setattr(inv, "_gather_evidence", fake_gather)
    turns = [ScriptedTurn(text=json.dumps({
        "competing_interpretations": [], "claims": [], "missing_evidence": ["no evidence retrieved in this stub run"],
        "recommended_next_steps": [],
    }))]
    llm = FakeLLMGateway(turns)
    # Behavioural guarantee, not a source-text scan: fail loudly if ANY code path during a
    # real run ever reads the evaluator-only reference file.
    from pathlib import Path
    original_read_text = Path.read_text

    def guarded_read_text(self, *args, **kwargs):
        if self.name == "reference_evidence.json":
            raise AssertionError("run_question must never read the evaluator-only reference file")
        return original_read_text(self, *args, **kwargs)

    monkeypatch.setattr(Path, "read_text", guarded_read_text)
    result = rr.run_question("R01", "I-A", llm=llm, save=False)
    assert result["strategy"] == "I-A single_pass_rag"
