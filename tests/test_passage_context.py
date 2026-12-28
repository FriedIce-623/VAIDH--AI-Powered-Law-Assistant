"""The judgment passages sent to the model must be complete, exactly labelled, and never cut.

In the R03 I-B run the supplied 2,000-character chunks ended mid-sentence and the assembled block
was then sliced at 6,000 characters, so one retrieved judgment never reached the model. Retrieval
is stubbed with real supplied chunks; no encoder and no Gemini calls are needed."""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from adapters import research_runner as rr
from core import config, investigate as inv, retrieval
from core.fake_llm import FakeLLMGateway, ScriptedTurn

PROFILES = ("plain", "metadata")
CASE_A, CASE_B = "sc-ab2a746e4d3deaf9", "sc-efbf193a24e75f12"
# (document, start, end, first words, last words)
KEY_PASSAGES = [
    (CASE_A, 57264, 58867, "26. Obtaining of undated receipts", "requires to be deprecated."),
    (CASE_A, 58869, 60750, "27. Let us consider what a civil court", "decided in the first instance."),
    (CASE_B, 13804, 14814, "8) In National Insurance Company Limited", 'such party would be arbitrable."'),
]
# What issue 2 of the R03 I-B run retrieved, best first; the last two never reached the model.
ISSUE_2 = [(CASE_A, 57800), (CASE_A, 47600), (CASE_A, 45900), (CASE_B, 13600), ("sc-2844eb1ef658b157", 6800)]
LABEL = re.compile(r"\[(sc-[0-9a-f]+) \| (\w+) \| (\d+):(\d+)\] ")


def chunks(profile, wanted):
    rows = {(c["document_id"], c["source_start"]): c for c in retrieval._load_profile(profile)[0]}
    return [rows[key] for key in wanted]


def fake_chunk(start, end, doc="d", version="v"):
    return {"document_id": doc, "source_version": version, "source_start": start, "source_end": end}


def ranges(passages):
    return [(p["start"], p["end"]) for p in passages]


def assert_context_is_exact(context, call):
    """Every label in the prompt is followed by exactly the source text it names."""
    rebuilt = []
    for ref in call.detail["sent"]:
        text = inv._source_text(ref["document_id"], ref["source_version"])[ref["start"]:ref["end"]]
        rebuilt.append(f"[{ref['document_id']} | {ref['source_version']} | {ref['start']}:{ref['end']}] {text}")
    assert context == "\n\n".join(rebuilt)
    assert len(context) == call.detail["sent_chars"] <= call.detail["limit_chars"]


# ---- the three passages from the R03 I-B run ----

@pytest.mark.parametrize("profile", PROFILES)
@pytest.mark.parametrize("doc, start, end, first, last", KEY_PASSAGES)
def test_key_passages_now_reach_the_prompt_whole(profile, doc, start, end, first, last):
    context, call = inv._build_context(chunks(profile, ISSUE_2))
    text = retrieval.load_profile_documents(profile)[doc]["text"][start:end]
    assert text.startswith(first) and text.endswith(last)
    assert f"[{doc} | rag_{profile} | {start}:{end}] {text}" in context
    assert call.detail["excluded"] == []
    assert_context_is_exact(context, call)


@pytest.mark.parametrize("doc, start, end, first, last", KEY_PASSAGES)
def test_key_passages_are_citable_and_reach_the_support_check_uncut(doc, start, end, first, last):
    prompts = []

    class Recorder(FakeLLMGateway):
        def generate(self, system, prompt, **kwargs):
            prompts.append(prompt)
            return super().generate(system, prompt, **kwargs)

    c = {"text": "x", "label": "supported", "evidence": [
        {"document_id": doc, "source_version": "rag_plain", "start": start, "end": end}]}
    reply = {"reason": "r", "assertions": [{"text": "x", "support": "not_mentioned", "party_allegation": False,
                                            "attributed_in_claim": False, "quote": ""}]}
    inv.verify_claims(Recorder([ScriptedTurn(text=json.dumps(reply))]), [c], semantic=True)
    assert c["structural_verify"]["structurally_valid"] and c["support_check"] == inv.CHECKED
    assert inv._source_text(doc, "rag_plain")[start:end] in prompts[0]


# ---- every supplied chunk, both profiles ----

@pytest.mark.parametrize("profile", PROFILES)
def test_every_chunk_becomes_exact_complete_passages(profile):
    documents = retrieval.load_profile_documents(profile)
    for c in retrieval._load_profile(profile)[0]:
        text, start, end = documents[c["document_id"]]["text"], c["source_start"], c["source_end"]
        assert text[start:end] == c["text"]
        low, high = retrieval.expand_range(text, start, end)
        assert start - config.PASSAGE_REACH_CHARS <= low <= start and end <= high <= end + config.PASSAGE_REACH_CHARS
        position = low
        for a, b in retrieval.split_range(text, low, high):
            assert text[position:a].strip() == "", "only whitespace may fall between passages"
            assert text[a:b] == text[a:b].strip() and 0 < b - a <= config.PASSAGE_MAX_CHARS
            assert b - a <= config.SUPPORT_EVIDENCE_CHARS, "must fit one support check"
            position = b
        assert text[position:high].strip() == ""


def test_both_profiles_give_the_same_passages():
    built = [inv._build_context(chunks(p, ISSUE_2))[1].detail["sent"] for p in PROFILES]
    assert [[(r["document_id"], r["start"], r["end"]) for r in b] for b in built][0] == \
           [(r["document_id"], r["start"], r["end"]) for r in built[1]]
    assert {r["source_version"] for r in built[0]} == {"rag_plain"}
    assert {r["source_version"] for r in built[1]} == {"rag_metadata"}


# ---- nothing is cut; what does not fit is recorded ----

@pytest.mark.parametrize("limit", [0, 500, 2000, 6000, 9000, 24000])
def test_over_budget_passages_are_dropped_whole_and_recorded(monkeypatch, limit):
    everything = inv._build_context(chunks("plain", ISSUE_2))[1].detail["sent"]
    monkeypatch.setattr(config, "RESEARCH_CONTEXT_CHARS", limit)
    context, call = inv._build_context(chunks("plain", ISSUE_2))
    assert_context_is_exact(context, call)
    dropped = [{k: v for k, v in r.items() if k != "reason"} for r in call.detail["excluded"]]
    assert call.detail["sent"] + dropped == everything, "the lowest-ranked go first and none go missing"
    assert {r["reason"] for r in call.detail["excluded"]} <= {"over context limit"}


def test_budget_boundary_is_exact(monkeypatch):
    size = inv._build_context(chunks("plain", ISSUE_2))[1].detail["sent_chars"]
    monkeypatch.setattr(config, "RESEARCH_CONTEXT_CHARS", size)
    assert inv._build_context(chunks("plain", ISSUE_2))[1].detail["excluded"] == []
    monkeypatch.setattr(config, "RESEARCH_CONTEXT_CHARS", size - 1)
    assert len(inv._build_context(chunks("plain", ISSUE_2))[1].detail["excluded"]) == 1


def test_unknown_source_is_recorded_not_sent():
    context, call = inv._build_context([fake_chunk(0, 50, "sc-unknown", "rag_plain")])
    assert context == "" and call.detail["sent"] == []
    assert call.detail["excluded"][0]["reason"] == "source text not found"
    assert inv._build_context([])[0] == ""


# ---- duplicates ----

def test_only_contained_passages_are_removed():
    text = "First paragraph here.\n\nSecond paragraph here.\n\nThird paragraph here."
    get = lambda doc, version: text
    a, b = text.index("Second"), text.index("Third")
    passages, stats = retrieval.whole_passages([fake_chunk(a + 2, a + 9), fake_chunk(a, a + 5)], get)
    assert ranges(passages) == [(a, b - 2)] and stats["duplicates_removed"] == 1
    # identical positions in another document or version are different evidence
    passages, stats = retrieval.whole_passages(
        [fake_chunk(a, b), fake_chunk(a, b, doc="other"), fake_chunk(a, b, version="v2")], get)
    assert stats["duplicates_removed"] == 0 and len({(p["document_id"], p["source_version"]) for p in passages}) == 3


def test_longer_passage_replaces_the_one_it_contains_at_the_better_rank(monkeypatch):
    monkeypatch.setattr(config, "PASSAGE_REACH_CHARS", 0)
    text = "abcdefghij" * 10
    passages, stats = retrieval.whole_passages(
        [fake_chunk(20, 30), fake_chunk(0, 5, doc="other"), fake_chunk(10, 40)], lambda d, v: text)
    assert [(p["document_id"], p["start"], p["end"]) for p in passages] == [("d", 10, 40), ("other", 0, 5)]
    assert stats["duplicates_removed"] == 1


def test_partly_overlapping_passages_are_both_kept(monkeypatch):
    monkeypatch.setattr(config, "PASSAGE_REACH_CHARS", 0)
    passages, stats = retrieval.whole_passages([fake_chunk(0, 60), fake_chunk(40, 100)], lambda d, v: "x" * 100)
    assert ranges(passages) == [(0, 60), (40, 100)] and stats["duplicates_removed"] == 0


# ---- edges ----

def test_document_edges_and_short_texts():
    text = "Only one short paragraph."
    assert retrieval.expand_range(text, 5, 9) == (0, len(text)) == retrieval.expand_range(text, 0, len(text))
    passages, stats = retrieval.whole_passages([fake_chunk(0, 600)], lambda d, v: text)
    assert ranges(passages) == [(0, len(text))], "a label never runs past the document"
    assert stats["expanded"] == 0


def test_long_paragraphs_and_text_without_breaks():
    sentences = "This is one sentence of a long paragraph. " * 300
    for text in (sentences, "word " * 2000, "x" * 9000):
        low, high = retrieval.expand_range(text, 4000, 6000)
        assert 3000 <= low <= 4000 and 6000 <= high <= 7000
        pieces = retrieval.split_range(text, low, high)
        assert all(b - a <= config.PASSAGE_MAX_CHARS for a, b in pieces)
        assert "".join(text[a:b] for a, b in pieces).replace(" ", "") == text[low:high].replace(" ", "")
    a, b = retrieval.split_range(sentences, *retrieval.expand_range(sentences, 4000, 6000))[0]
    assert sentences[a:b].startswith("This is") and sentences[a:b].endswith("paragraph.")


def test_unicode_positions_are_code_points():
    text = "Intro.\n\nThe certiﬁcate “was” signed 😀 on 29 March.\n\nEnd."
    (p,), _ = retrieval.whole_passages([fake_chunk(12, 20)], lambda d, v: text)
    assert text[p["start"]:p["end"]] == p["text"] == "The certiﬁcate “was” signed 😀 on 29 March."


# ---- all four strategies, including the I-C challenge ----

@pytest.mark.parametrize("strategy", ["I-A", "I-B", "I-C", "I-D"])
def test_every_strategy_sends_only_whole_passages(monkeypatch, strategy):
    prompts, profiles = [], []

    def gather(question, profile, top_k=6):
        profiles.append(profile)
        found = chunks(profile, ISSUE_2)
        return found, inv.EvidenceCall("retrieve", {"query": question, "profile": profile, "n_results": len(found)})

    class Recorder(FakeLLMGateway):
        def generate(self, system, prompt, **kwargs):
            prompts.append(prompt)
            return super().generate(system, prompt, **kwargs)

    monkeypatch.setattr(inv, "_gather_evidence", gather)
    findings = ScriptedTurn(text='{"claims": []}')
    issue_pass = [ScriptedTurn(text='{"issues": ["certificate"]}'), findings]
    challenge = ScriptedTurn(text='{"counter_evidence_found": false, "assessment": "a"}')
    turns = {"I-A": [findings], "I-B": issue_pass, "I-C": issue_pass + [challenge], "I-D": issue_pass * 2}[strategy]
    out = rr.run_question("R03", strategy, llm=Recorder(turns), save=False)

    evidence_prompts = [p for p in prompts if LABEL.search(p)]
    records = [c for c in out["evidence_calls"] if c["kind"] == "context"]
    assert len(evidence_prompts) == len(records) == {"I-A": 1, "I-B": 1, "I-C": 2, "I-D": 2}[strategy]
    assert profiles == {"I-A": ["plain"], "I-B": ["plain"], "I-C": ["plain"] * 2, "I-D": list(PROFILES)}[strategy]
    for prompt, record, profile in zip(evidence_prompts, records, profiles):
        shown = [(d, v, int(a), int(b)) for d, v, a, b in LABEL.findall(prompt)]
        assert shown == [(r["document_id"], r["source_version"], r["start"], r["end"]) for r in record["sent"]]
        for doc, version, start, end in shown:
            assert f"[{doc} | {version} | {start}:{end}] {inv._source_text(doc, version)[start:end]}\n" in prompt
        assert {(d, f"rag_{profile}", a, b) for d, a, b, *_ in KEY_PASSAGES} <= set(shown)
