"""I-D compares which sources its two profiles cited. The same source must count once however its
id was written, and different sources must never be merged."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from adapters import research_runner as rr
from core import investigate as inv
from core.fake_llm import FakeLLMGateway, ScriptedTurn

A, B = "sc-ab2a746e4d3deaf9", "sc-efbf193a24e75f12"


@pytest.fixture
def documents():
    return rr.build_permitted_documents(rr.load_questions()["R03"])


def key(documents, document_id, version):
    return inv._source_key({"document_id": document_id, "source_version": version}, documents)


@pytest.mark.parametrize("version", ["rag_plain", "rag_metadata", "clean_v1"])
@pytest.mark.parametrize("form", ["{0}", "{0}:{1}", "{0} | {1}"])
def test_one_judgment_is_one_source_in_every_form_and_profile(documents, version, form):
    assert key(documents, form.format(A, version), version) == A


@pytest.mark.parametrize("form", ["{0}", "{0}:{1}", "{0} | {1}"])
def test_client_versions_stay_separate(documents, form):
    assert [key(documents, form.format("matter-a-response", v), v) for v in ("v1", "v2")] == \
           ["matter-a-response:v1", "matter-a-response:v2"]


@pytest.mark.parametrize("document_id, version", [
    (f"{A} | rag_metadata", "rag_plain"), (f"{A}:rag_plain", "rag_metadata"), (A, "rag_other"), (A, None),
    ("sc-0000000000000000", "rag_plain"), (f"{A}x", "rag_plain"), (f"{A} | ", "rag_plain"), (None, "rag_plain"),
    ("matter-a-response | v1", "v2"), ("matter-a-petition", "v2"), ("matter-b-response", "v1"),
    ("matter-a-petition", "rag_plain"),
])
def test_mismatched_unknown_and_unpermitted_sources_have_no_key(documents, document_id, version):
    assert key(documents, document_id, version) is None


def run_ensemble(monkeypatch, plain_refs, metadata_refs):
    def gather(question, profile, top_k=6):
        return [], inv.EvidenceCall("retrieve", {"query": question, "profile": profile, "n_results": 0})

    monkeypatch.setattr(inv, "_gather_evidence", gather)
    turns = []
    for refs in (plain_refs, metadata_refs):
        turns.append(ScriptedTurn(text='{"issues": ["x"]}'))
        turns.append(ScriptedTurn(text=json.dumps({"claims": [{"text": "x", "label": "supported", "evidence": [
            {"document_id": d, "source_version": v, "start": 0, "end": 50} for d, v in refs]}]})))
        if any(inv._source_text(d, v, rr.build_permitted_documents(rr.load_questions()["R03"])) for d, v in refs):
            turns.append(ScriptedTurn(text="not json"))
    llm = FakeLLMGateway(turns)
    out = rr.run_question("R03", "I-D", llm=llm, save=False)
    assert llm.turns == []
    return out


def test_same_sources_written_differently_are_not_a_disagreement(monkeypatch):
    out = run_ensemble(monkeypatch,
                       [(f"{A} | rag_plain", "rag_plain"), ("matter-a-response | v2", "v2")],
                       [(A, "rag_metadata"), ("matter-a-response:v2", "v2")])
    assert out["stopped_reason"] == "profile_disagreements=0" and out["missing_evidence"] == []


@pytest.mark.parametrize("plain, metadata, only_plain, only_metadata", [
    ((A, "rag_plain"), (B, "rag_metadata"), A, B),
    (("matter-a-response", "v1"), ("matter-a-response", "v2"), "matter-a-response:v1", "matter-a-response:v2"),
])
def test_different_sources_are_still_reported(monkeypatch, plain, metadata, only_plain, only_metadata):
    out = run_ensemble(monkeypatch, [plain], [metadata])
    assert out["stopped_reason"] == "profile_disagreements=1"
    assert out["missing_evidence"][0].startswith(
        f"plain-only sources: ['{only_plain}']; metadata-only sources: ['{only_metadata}']")


def test_unidentified_sources_are_reported_not_compared(monkeypatch):
    out = run_ensemble(monkeypatch, [(A, "rag_plain"), (f"{A} | rag_metadata", "rag_plain")], [(A, "rag_metadata")])
    assert out["stopped_reason"] == "profile_disagreements=0"
    assert out["missing_evidence"] == [
        f"cited sources that could not be identified, left out of the profile comparison: ['{A} | rag_metadata (rag_plain)']"]
