"""Regression tests for the 60 research claims whose client-document citations were all
rejected as an unrecognised version. The claims are copied from the saved R01/R03 runs.

Two things must stay separate: a citation's location being valid, and its text supporting
the claim. The model is scripted (FakeLLMGateway), so these prove that the right text reaches
the support check and that its verdict is kept, not how well Gemini judges.
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from adapters import research_runner as rr
from core import investigate as inv
from core.fake_llm import FakeLLMGateway, ScriptedTurn

LABEL = re.compile(r"^\[([^|\]]+) \| ([^|\]]+) \| (\d+):(\d+)\] ", re.M)


def claim(text, document, start, end, label="supported"):
    return {"text": text, "label": label, "evidence": [
        {"document_id": document, "source_version": document[-2:], "start": start, "end": end}]}


def good_claim():  # R03 I-D claim 9: correct citation, was rejected
    return claim("Horizon Assemblies claims that the full payment of INR 480,000 was made on 30 March 2026.",
                 "matter-a-response:v2", 300, 450)


def wrong_passage_claim():  # R03 I-C claim 3: true, but cites Meera's bank follow-up
    return claim("The legal team has not authorized the dispatch of a demand letter to Horizon Assemblies.",
                 "matter-a-meeting:v2", 750, 850)


def wrong_year_claim():  # R01 I-C claim 6: 2016 instead of 2026
    return claim("Horizon Assemblies asserts that payment was completed in full with INR 480,000 paid on "
                 "30 March 2016 under payment reference TXN-CEDAR-17.", "matter-a-response:v2", 140, 310)


def verdict(label, reason="scripted", quote="INR 480,000 was paid on 30 March 2026"):
    """A scripted support-check reply about one assertion: 'supported' with a quote, or not mentioned."""
    found = label == "supported"
    return ScriptedTurn(text=json.dumps({"reason": reason, "assertions": [{
        "text": "x", "support": "supported" if found else "not_mentioned", "party_allegation": False,
        "attributed_in_claim": False, "quote": quote if found else ""}]}))


class RecordingLLM(FakeLLMGateway):
    def __init__(self, turns):
        super().__init__(turns)
        self.prompts = []

    def generate(self, system, prompt, **kwargs):
        self.prompts.append(prompt)
        return super().generate(system, prompt, **kwargs)


@pytest.fixture
def documents():
    return rr.build_permitted_documents(rr.load_questions()["R03"])


# ---- the three examples from the investigation ----

def test_correct_client_citation_is_accepted_and_reaches_the_support_check(documents):
    c, llm = good_claim(), RecordingLLM([verdict("supported")])
    inv.verify_claims(llm, [c], semantic=True, client_documents=documents)
    assert c["structural_verify"] == {"structurally_valid": True, "problems": []}
    assert c["support_check"] == inv.CHECKED and c["label"] == "supported"
    assert "INR 480,000 was paid on\n30 March 2026" in llm.prompts[0]


def test_valid_location_with_the_wrong_passage_is_not_support(documents):
    c, llm = wrong_passage_claim(), RecordingLLM([verdict("unsupported")])
    inv.verify_claims(llm, [c], semantic=True, client_documents=documents)
    assert c["structural_verify"]["structurally_valid"] is True
    assert "bank statement entries" in llm.prompts[0] and "authorised dispatch" not in llm.prompts[0]
    assert (c["label"], c["support_verdict"], c["label_after_check"]) == ("supported", "unsupported", "unsupported")


def test_wrong_year_reaches_the_support_check_and_loses_its_supported_label(documents):
    c, llm = wrong_year_claim(), RecordingLLM([verdict("unsupported", "The passage gives no payment date.")])
    inv.verify_claims(llm, [c], semantic=True, client_documents=documents)
    assert c["structural_verify"]["structurally_valid"] is True, "the location exists; only the content is wrong"
    assert "30 March 2016" in llm.prompts[0]
    passage = inv._support_evidence(c, documents)[0][0]["text"]
    assert "March" not in passage, "the cited range stops before the payment date"
    assert c["label"] == "supported" and c["label_after_check"] == "unsupported"


def test_context_now_offers_a_passage_that_exposes_the_wrong_year():
    context = rr.build_permitted_context(rr.load_questions()["R01"])
    r2 = next(p for p in context.split("\n\n") if "R2. The respondent says" in p)
    assert r2.startswith("[matter-a-response | v2 | ")
    assert "30 March 2026" in r2 and "2016" not in context


# ---- a valid location must never look like verified support ----

@pytest.mark.parametrize("make", [good_claim, wrong_passage_claim, wrong_year_claim])
def test_without_a_support_check_the_claim_says_so(documents, make):
    c = make()
    inv.verify_claims(FakeLLMGateway([]), [c], semantic=False, client_documents=documents)
    assert c["structural_verify"]["structurally_valid"] is True
    assert c["support_check"] == inv.NOT_RUN_STRATEGY and "semantic_verify" not in c


def test_six_check_limit_is_visible_on_claims_and_in_saved_output(documents):
    claims = [good_claim() | {"text": f"Distinct claim {n}"} for n in range(8)]
    llm = FakeLLMGateway([verdict("supported")] * 6)  # a seventh call would raise
    totals = inv.verify_claims(llm, claims, semantic=True, client_documents=documents)
    assert totals == {"semantically_checked": 6, "semantic_checks_skipped_over_budget": 2}
    assert [c["support_check"] for c in claims] == [inv.CHECKED] * 6 + [inv.NOT_RUN_BUDGET] * 2
    saved = inv.InvestigationResult("I-B", "R03", [], [], claims, [], [], [], {}).as_dict()
    assert saved["verification"] == {
        "max_support_checks_per_pass": 6, "max_support_evidence_chars": 12000,
        "support_check_counts": {inv.CHECKED: 6, inv.NOT_RUN_BUDGET: 2}, "support_verdict_counts": {"supported": 6}}


def test_unreadable_citation_and_unreadable_reply_are_reported_differently(documents):
    outside, garbled = claim("x", "matter-a-petition:v1", 0, 99_999), good_claim()
    inv.verify_claims(FakeLLMGateway([ScriptedTurn(text="not json")]), [outside, garbled],
                      semantic=True, client_documents=documents)
    assert "offsets out of range" in outside["structural_verify"]["problems"][0]
    assert (outside["support_check"], garbled["support_check"]) == (inv.NOT_RUN_NO_PASSAGE, inv.FAILED)


# ---- permissions and versions ----

@pytest.mark.parametrize("document", ["matter-b-response:v1", "matter-b-private-note:v1", "matter-a-petition:v9"])
def test_documents_outside_the_permitted_set_are_rejected(documents, document):
    c = claim("x", document, 0, 10)
    assert "not a court text or a client document permitted" in inv.structural_verify(c, documents)["problems"][0]
    assert inv._support_evidence(c, documents)[0] == []


def test_client_citation_is_rejected_when_no_documents_were_permitted():
    assert inv.structural_verify(good_claim())["structurally_valid"] is False


def test_actor_without_access_gets_no_client_documents():
    question = {**rr.load_questions()["R03"], "actor_id": "farah"}
    assert rr.build_permitted_documents(question) == {} and rr.build_permitted_context(question) == ""


def test_id_suffix_must_agree_with_the_version(documents):
    c = good_claim()
    c["evidence"][0]["document_id"] = "matter-a-response:v1"
    assert inv.structural_verify(c, documents)["structurally_valid"] is False
    c["evidence"][0]["document_id"] = "matter-a-response"  # the form the new labels use
    assert inv.structural_verify(c, documents)["structurally_valid"] is True


def cite(document_id, version, start=331, end=487):
    return {"text": "INR 400,000 remains unpaid.", "label": "supported", "evidence": [
        {"document_id": document_id, "source_version": version, "start": start, "end": end}]}


@pytest.mark.parametrize("document_id", ["matter-a-petition", "matter-a-petition:v1", "matter-a-petition | v1"])
def test_every_id_form_reaches_the_same_text_in_both_checks(documents, document_id):
    c, llm = cite(document_id, "v1"), RecordingLLM([verdict("supported", quote="INR 400,000 remains unpaid")])
    inv.verify_claims(llm, [c], semantic=True, client_documents=documents)
    assert c["structural_verify"]["structurally_valid"] is True and c["support_check"] == inv.CHECKED
    assert "INR 400,000 remains unpaid" in llm.prompts[0].split("Cited passages:")[1]


@pytest.mark.parametrize("separator", [":", " | "])
@pytest.mark.parametrize("base, suffix, version", [
    ("matter-a-response", "v1", "v2"),            # both versions permitted, but they disagree
    ("matter-a-response", "v2", "v1"),
    ("matter-a-petition", "v9", "v9"),            # no such version
    ("matter-b-response", "v1", "v1"),            # another matter
    ("matter-b-private-note", "v1", "v1"),
    ("matter-a-petition", "v1 | 331:487", "v1"),  # a whole label is not an id
    ("", "v1", "v1"),
])
def test_id_forms_do_not_weaken_version_or_permission_checks(documents, separator, base, suffix, version):
    c = cite(f"{base}{separator}{suffix}", version, 0, 50)
    inv.verify_claims(FakeLLMGateway([]), [c], semantic=True, client_documents=documents)
    assert c["structural_verify"]["structurally_valid"] is False
    assert c["support_check"] == inv.NOT_RUN_NO_PASSAGE


@pytest.mark.parametrize("document_id", ["matter-a-petition:v1", "matter-a-petition | v1"])
def test_id_forms_need_a_permitted_document_and_a_real_range(documents, document_id):
    assert inv.structural_verify(cite(document_id, "v1"), {})["structurally_valid"] is False
    assert inv.structural_verify(cite(document_id, "v1", 0, 99_999), documents)["structurally_valid"] is False


COURT_ID = "sc-ab2a746e4d3deaf9"  # R03 I-B claims 8 and 12 cited this as "<id> | rag_plain"


@pytest.mark.parametrize("version", ["rag_plain", "rag_metadata", "clean_v1"])
@pytest.mark.parametrize("form", ["{id}", "{id}:{version}", "{id} | {version}"])
def test_every_court_id_form_reaches_the_same_text_in_both_checks(form, version):
    c = cite(form.format(id=COURT_ID, version=version), version, 57800, 59800)
    llm = RecordingLLM([verdict("supported", quote="consider the evidence")])
    inv.verify_claims(llm, [c], semantic=True)
    assert c["structural_verify"] == {"structurally_valid": True, "problems": []}
    assert c["support_check"] == inv.CHECKED
    expected = inv._source_text(COURT_ID, version)[57800:59800]
    assert expected in llm.prompts[0]


@pytest.mark.parametrize("document_id, version", [
    (f"{COURT_ID} | rag_metadata", "rag_plain"),        # profile mismatch, both ways
    (f"{COURT_ID} | rag_plain", "rag_metadata"),
    (f"{COURT_ID}:clean_v1", "rag_plain"),
    (f"{COURT_ID} | rag_plain", "clean_v1"),
    (f"{COURT_ID} | rag_other", "rag_other"),           # unknown version
    (f"{COURT_ID} | v1", "v1"),                         # a client version on a court id
    ("sc-0000000000000000 | rag_plain", "rag_plain"),   # no such judgment
    ("made-up | rag_plain", "rag_plain"),
    ("matter-a-petition | rag_plain", "rag_plain"),     # a client document is not a court text
    ("matter-b-private-note | rag_plain", "rag_plain"),
    (f"{COURT_ID} | rag_plain | 0:50", "rag_plain"),    # a whole label is not an id
    (f"{COURT_ID} | ", "rag_plain"),                    # separator without a version
    (f"{COURT_ID}:", "rag_plain"),
    (f"x{COURT_ID} | rag_plain", "rag_plain"),
    (f"{COURT_ID}|rag_plain", "rag_plain"),             # not the label's separator
    (" | rag_plain", "rag_plain"),
    ("matter-a-petition:", "v1"),
])
def test_court_id_forms_do_not_weaken_validation(documents, document_id, version):
    c = cite(document_id, version, 0, 50)
    inv.verify_claims(FakeLLMGateway([]), [c], semantic=True, client_documents=documents)
    assert c["structural_verify"]["structurally_valid"] is False
    assert c["support_check"] == inv.NOT_RUN_NO_PASSAGE


@pytest.mark.parametrize("start, end", [(0, 9_999_999), (-1, 50), (50, 50), (60, 50)])
def test_court_label_form_still_needs_a_real_range(start, end):
    c = cite(f"{COURT_ID} | rag_plain", "rag_plain", start, end)
    assert inv.structural_verify(c)["structurally_valid"] is False


# ---- passages ----

def test_every_story_document_splits_into_exact_short_passages():
    for doc in rr._load_story_documents().values():
        text, position = doc["text"], 0
        for start, end in rr.split_passages(text):
            assert text[position:start].strip() == "", "no source text may be dropped between passages"
            assert 0 < end - start <= rr.MAX_PASSAGE_CHARS and text[start:end] == text[start:end].strip()
            position = end
        assert text[position:].strip() == ""


def test_long_text_without_breaks_is_still_split_completely():
    for text in ("word " * 500, "x" * 1500):
        spans = rr.split_passages(text)
        assert all(end - start <= rr.MAX_PASSAGE_CHARS for start, end in spans)
        assert "".join(text[s:e] for s, e in spans).replace(" ", "") == text.replace(" ", "")


@pytest.mark.parametrize("question_id", ["R01", "R02", "R03"])
def test_every_label_shown_to_the_model_is_a_citable_range(question_id):
    question = rr.build_question_dict(rr.load_questions()[question_id])
    labels = list(LABEL.finditer(question["question"]))
    assert labels
    for m in labels:
        doc_id, version, start, end = m[1], m[2], int(m[3]), int(m[4])
        ref = {"text": "x", "evidence": [{"document_id": doc_id, "source_version": version, "start": start, "end": end}]}
        assert inv.structural_verify(ref, question["client_documents"])["structurally_valid"]
        passage = question["client_documents"][(doc_id, version)][start:end]
        assert question["question"][m.end():].startswith(passage)


# ---- through the real runner ----

@pytest.mark.parametrize("strategy", ["I-A", "I-B", "I-C", "I-D"])
def test_every_strategy_passes_client_documents_to_both_checks(monkeypatch, strategy):
    def no_retrieval(question, profile, top_k=6):
        return [], inv.EvidenceCall("retrieve", {"query": question, "profile": profile, "top_k": top_k, "n_results": 0})
    monkeypatch.setattr(inv, "_gather_evidence", no_retrieval)
    findings = ScriptedTurn(text=json.dumps({"claims": [good_claim()]}))
    issue_pass = [ScriptedTurn(text=json.dumps({"issues": ["payment"]})), findings, verdict("supported")]
    challenge = ScriptedTurn(text=json.dumps({"counter_evidence_found": True, "assessment": "a",
                                              "counter_claims": [wrong_year_claim()]}))
    turns = {"I-A": [findings], "I-B": issue_pass, "I-C": issue_pass + [challenge, verdict("unsupported")],
             "I-D": issue_pass * 2}[strategy]
    llm = FakeLLMGateway(turns)
    out = rr.run_question("R03", strategy, llm=llm, save=False)
    assert llm.turns == []
    assert all(c["structural_verify"]["structurally_valid"] for c in out["claims"])
    expected = inv.NOT_RUN_STRATEGY if strategy == "I-A" else inv.CHECKED
    assert {c["support_check"] for c in out["claims"]} == {expected}
    if strategy == "I-C":
        assert [c["label_after_check"] for c in out["claims"]] == ["supported", "unsupported"]
