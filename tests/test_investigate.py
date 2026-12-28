"""Tests for the four Task 3 investigation strategies. Retrieval is monkeypatched at
`_gather_evidence` (avoids requiring the bge-m3 encoder download in CI/dev), but structural
verification, citation-following and semantic-verify text resolution all run against the
REAL 230-record dataset — only the embedding search step itself is stubbed.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pytest

from core import investigate as inv
from core.fake_llm import FakeLLMGateway, ScriptedTurn

REAL_DOC_NO_CITATIONS = "sc-012e230ed552c956"  # verified empty citations.jsonl entry


CHECK_REPLY = json.dumps({"reason": "scripted", "assertions": [{
    "text": "x", "support": "not_mentioned", "party_allegation": False, "attributed_in_claim": False, "quote": ""}]})


def mock_passage(document_id=REAL_DOC_NO_CITATIONS, start=0, end=10):
    return {"profile": "plain", "chunk_id": "c1", "document_id": document_id,
            "source_version": "clean_v1", "score": 0.9, "text": "ORDER\n\n1. T",
            "source_start": start, "source_end": end, "source_text_sha256": "x", "context_text": None}


def patch_gather_evidence(monkeypatch, passages_by_call=None, default_n=2):
    """Returns at least `default_n` mock passages per call unless a specific call index is
    overridden in passages_by_call (0-indexed)."""
    calls = {"n": 0}

    def fake_gather(question, profile, top_k=6):
        idx = calls["n"]
        calls["n"] += 1
        passages = (passages_by_call or {}).get(idx, [mock_passage()] * default_n)
        call = inv.EvidenceCall(kind="retrieve", detail={"query": question, "profile": profile,
                                                           "top_k": top_k, "n_results": len(passages)})
        return passages, call

    monkeypatch.setattr(inv, "_gather_evidence", fake_gather)
    return calls


def claim(text="Horizon's no-dues certificate does not automatically bar a fresh claim.",
          label="supported", document_id=REAL_DOC_NO_CITATIONS, start=0, end=10, version="clean_v1"):
    return {"text": text, "label": label, "issue": "certificate effect",
            "evidence": [{"document_id": document_id, "source_version": version, "start": start, "end": end}]}


def test_structural_verify_real_offsets():
    good = structural_claim = claim()
    result = inv.structural_verify(good)
    assert result["structurally_valid"] is True

    bad = claim(start=0, end=10_000_000)
    result = inv.structural_verify(bad)
    assert result["structurally_valid"] is False
    assert "offsets out of range" in result["problems"][0]


def test_single_pass_rag_minimal_llm_calls(monkeypatch):
    patch_gather_evidence(monkeypatch)
    turns = [ScriptedTurn(text=json.dumps({
        "competing_interpretations": [{"position": "A certificate can be voluntary or coerced", "evidence_document_ids": []}],
        "claims": [claim()], "missing_evidence": ["bank statement entries"], "recommended_next_steps": ["obtain bank records"],
    }))]
    llm = FakeLLMGateway(turns)
    result = inv.run_single_pass_rag({"question_id": "R01", "question": "Does a no-dues certificate bar further claims?"}, llm)
    assert result.strategy == "I-A single_pass_rag"
    assert llm.calls_made == 1
    assert result.claims[0]["structural_verify"]["structurally_valid"] is True
    assert "semantic_verify" not in result.claims[0], "I-A does not run semantic verification"


def test_iterative_issue_driven_runs_semantic_verification(monkeypatch):
    patch_gather_evidence(monkeypatch)
    turns = [
        ScriptedTurn(text=json.dumps({"issues": ["certificate voluntariness"]})),
        ScriptedTurn(text=json.dumps({
            "competing_interpretations": [{"position": "Certificate was voluntary", "evidence_document_ids": [REAL_DOC_NO_CITATIONS]}],
            "claims": [claim()], "missing_evidence": ["signature verification"], "recommended_next_steps": ["ask Meera"],
        })),
        ScriptedTurn(text=CHECK_REPLY),
    ]
    llm = FakeLLMGateway(turns)
    result = inv.run_iterative_issue_driven(
        {"question_id": "R01", "question": "Does a no-dues certificate bar further claims?"}, llm)
    assert llm.calls_made == 3
    assert result.issues == ["certificate voluntariness"]
    assert result.claims[0]["support_check"] == inv.CHECKED
    assert result.claims[0]["support_verdict"] == "unsupported"
    citation_calls = [c for c in result.evidence_calls if c.kind == "unit"]
    assert len(citation_calls) == 1 and citation_calls[0].detail["unit_id"] == "citations"


def test_iterative_issue_driven_requeries_on_thin_evidence(monkeypatch):
    # Call 0 returns only 1 passage (thin) -> must trigger a broadened re-query (call 1).
    patch_gather_evidence(monkeypatch, passages_by_call={0: [mock_passage()], 1: [mock_passage(), mock_passage()]})
    turns = [
        ScriptedTurn(text=json.dumps({"issues": ["only issue"]})),
        ScriptedTurn(text=json.dumps({"competing_interpretations": [], "claims": [], "missing_evidence": [], "recommended_next_steps": []})),
    ]
    llm = FakeLLMGateway(turns)
    result = inv.run_iterative_issue_driven({"question_id": "R02", "question": "test"}, llm)
    retrieve_calls = [c for c in result.evidence_calls if c.kind == "retrieve"]
    assert len(retrieve_calls) == 2, "thin first-pass evidence must trigger exactly one broadened re-query"


def test_adversarial_challenger_adds_counter_interpretation(monkeypatch):
    patch_gather_evidence(monkeypatch)
    turns = [
        ScriptedTurn(text=json.dumps({"issues": ["certificate voluntariness"]})),
        ScriptedTurn(text=json.dumps({
            "competing_interpretations": [{"position": "Certificate bars the claim", "evidence_document_ids": []}],
            "claims": [], "missing_evidence": [], "recommended_next_steps": [],
        })),
        ScriptedTurn(text=json.dumps({
            "counter_evidence_found": True, "counter_position": "A coerced certificate does not bar the claim",
            "counter_claims": [], "overturns_leading_interpretation": False,
            "assessment": "qualifies rather than overturns the leading interpretation",
        })),
    ]
    llm = FakeLLMGateway(turns)
    result = inv.run_adversarial_challenger({"question_id": "R01", "question": "test"}, llm)
    assert llm.calls_made == 3
    positions = [i["position"] for i in result.competing_interpretations]
    assert "A coerced certificate does not bar the claim" in positions
    assert "overturns_leading_interpretation" not in result.stopped_reason or "False" in result.stopped_reason


def test_dual_profile_ensemble_flags_cross_profile_disagreement(monkeypatch):
    # Two DIFFERENT real documents (both resolvable, so semantic_verify genuinely fires for
    # each and consumes its scripted turn) so the two profiles' claims disagree on source.
    REAL_DOC_WITH_CITATIONS = "sc-efbf193a24e75f12"

    def fake_gather(question, profile, top_k=6):
        passages = [mock_passage(document_id=REAL_DOC_NO_CITATIONS), mock_passage(document_id=REAL_DOC_NO_CITATIONS)]
        call = inv.EvidenceCall(kind="retrieve", detail={"query": question, "profile": profile, "top_k": top_k, "n_results": 2})
        return passages, call

    monkeypatch.setattr(inv, "_gather_evidence", fake_gather)
    turns = []
    for profile_claim_doc in (REAL_DOC_NO_CITATIONS, REAL_DOC_WITH_CITATIONS):
        turns.append(ScriptedTurn(text=json.dumps({"issues": ["issue"]})))
        turns.append(ScriptedTurn(text=json.dumps({
            "competing_interpretations": [], "claims": [claim(document_id=profile_claim_doc, start=0, end=10)],
            "missing_evidence": [], "recommended_next_steps": [],
        })))
        turns.append(ScriptedTurn(text=CHECK_REPLY))
    llm = FakeLLMGateway(turns)
    result = inv.run_dual_profile_ensemble({"question_id": "R01", "question": "test"}, llm)
    assert llm.calls_made == 6, "both profiles' semantic_verify must genuinely fire against real, resolvable documents"
    assert "profile_disagreements=1" in result.stopped_reason
    assert any("plain-only" in m for m in result.missing_evidence)


def test_support_evidence_handles_rag_plain_source_version():
    # Real rag/plain chunk for sc-efbf193a24e75f12, offsets 0:2000 (verified in Day-1 smoke test).
    c = claim(document_id="sc-efbf193a24e75f12", version="rag_plain", start=0, end=50)
    passages, excluded = inv._support_evidence(c)
    assert len(passages) == 1 and excluded == []
    assert "Supreme Court of India" in passages[0]["text"]


def test_semantic_verify_fires_for_rag_sourced_claim(monkeypatch):
    from core.fake_llm import FakeLLMGateway, ScriptedTurn
    c = claim(document_id="sc-efbf193a24e75f12", version="rag_plain", start=0, end=50)
    llm = FakeLLMGateway([ScriptedTurn(text=json.dumps({"reason": "matches the caption", "assertions": [{
        "text": "x", "support": "supported", "party_allegation": False, "attributed_in_claim": False,
        "quote": "Supreme Court of India"}]}))])
    result = inv.semantic_verify(llm, c)
    assert result is not None and result["verdict"] == "supported"
