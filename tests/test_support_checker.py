"""The support check: detailed verdicts, evidence limits, repeats and the six-attempt limit.

Replies are scripted, so these prove the rules and what the checker is shown. They do not show how
well Gemini judges. The regression claims are copied from the saved R02 and R03 I-B runs."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from adapters import research_runner as rr
from core import config, investigate as inv
from core.fake_llm import FakeLLMGateway, ScriptedTurn

COURT = "sc-ab2a746e4d3deaf9"


class Recorder(FakeLLMGateway):
    def __init__(self, turns):
        super().__init__(turns)
        self.prompts = []

    def generate(self, system, prompt, **kwargs):
        self.prompts.append(prompt)
        return super().generate(system, prompt, **kwargs)


def ref(document, version, start, end):
    return {"document_id": document, "source_version": version, "start": start, "end": end}


def claim(text, *evidence, label="supported"):
    return {"text": text, "label": label, "evidence": list(evidence) or [ref("matter-a-petition", "v1", 331, 487)]}


def said(text, quote, alleged=False, attributed=False):
    return {"text": text, "support": "supported", "party_allegation": alleged, "attributed_in_claim": attributed, "quote": quote}


def missing(text):
    return {"text": text, "support": "not_mentioned", "party_allegation": False, "attributed_in_claim": False, "quote": ""}


def denied(text, quote):
    return said(text, quote) | {"support": "contradicted"}


def reply(*assertions):
    return ScriptedTurn(text=json.dumps({"assertions": list(assertions), "reason": "scripted"}))


@pytest.fixture
def documents():
    return rr.build_permitted_documents(rr.load_questions()["R03"])


def check(c, documents, *assertions):
    llm = Recorder([reply(*assertions)])
    inv.verify_claims(llm, [c], semantic=True, client_documents=documents)
    assert c["structural_verify"]["structurally_valid"] and c["support_check"] == inv.CHECKED
    return c, llm.prompts[0]


OK = said("INR 80,000 received", "received only INR 80,000", alleged=True, attributed=True)

# ---- the regression claims ----

REGRESSION = {
    "R03 claim 1": (
        claim("The respondent corrected the payment date for invoice INV-2026-017 from 28 March 2026 to 30 March "
              "2026 in the second version of its response.", ref("matter-a-response | v2", "v2", 755, 969)),
        [said("date corrected", "from 28 March 2026 to 30 March 2026"), missing("invoice INV-2026-017")],
        "partially_supported", "INV-2026-017"),
    "R03 claim 3": (
        claim("The no-dues certificate was signed on 29 March 2026.", ref("matter-a-petition | v1", "v1", 488, 703)),
        [said("signed on 29 March 2026", "a no-dues certificate signed on 29 March 2026", alleged=True)],
        "supported_as_allegation", None),
    "R03 claim 8": (
        claim("A civil court or arbitrator must examine evidence of fraud, coercion, or undue influence to determine "
              "if a no-dues certificate is valid.", ref(f"{COURT} | rag_plain", "rag_plain", 57800, 59800)),
        [said("a civil court examines the evidence", "It would consider the evidence as to whether there was any fraud"),
         missing("an arbitrator must do so")],
        "partially_supported", "arbitrator"),
    "R03 claim 12": (
        claim("If a discharge voucher is obtained by coercion, a court may ignore it and examine the claim on its "
              "merits.", ref(f"{COURT} | rag_plain", "rag_plain", 57800, 59800)),
        [said("a court may ignore it", "it will ignore the same"),
         said("and examine the merits", "examine whether plaintiff had made out the claim on merits")],
        "supported", None),
    "R02 claim 7": (
        claim("Aster Components claims that invoice INV-2026-017 for INR 480,000 is only partially paid, with INR "
              "400,000 remaining unpaid.", ref("matter-a-petition:v1", "v1", 0, 300)),
        [said("invoice for INR 480,000", "Invoice INV-2026-017 is for INR 480,000"), missing("INR 400,000 unpaid")],
        "partially_supported", "400,000"),
    "R02 claim 8": (
        claim("Horizon Assemblies asserts that payment of INR 480,000 was completed in full on 30 March 2026 under "
              "reference TXN-CEDAR-17.", ref("matter-a-response:v2", "v2", 0, 350)),
        [said("paid in full", "payment was completed in full", alleged=True, attributed=True),
         missing("on 30 March 2026"), missing("reference TXN-CEDAR-17")],
        "partially_supported", "TXN-CEDAR-17"),
}


@pytest.mark.parametrize("name", REGRESSION)
def test_regression_claims_get_the_expected_verdict(documents, name):
    original, assertions, expected, absent = REGRESSION[name]
    c, prompt = check(json.loads(json.dumps(original)), documents, *assertions)
    assert c["support_verdict"] == expected
    assert c["label"] == "supported", "the model's own label is never changed"
    assert c["label_after_check"] == ("supported" if expected == "supported" else "uncertain")
    if absent:  # the detail really is missing from the text the checker was shown
        assert absent not in prompt.split("Cited passages:")[1].split("Split the claim")[0]


# ---- verdict rules ----

@pytest.mark.parametrize("assertions, expected", [
    ([OK], "supported"),
    ([OK, missing("a")], "partially_supported"),
    ([missing("a"), missing("b")], "unsupported"),
    ([OK, denied("b", "INR 400,000 remains unpaid")], "unsupported"),
    ([OK | {"attributed_in_claim": False}], "supported_as_allegation"),
    ([OK | {"attributed_in_claim": False}, missing("a")], "partially_supported"),
    ([OK, said("invented", "words that are not in the passage")], "uncertain"),
    ([denied("invented", "words that are not in the passage")], "uncertain"),
    ([said("too short to prove anything", "INR")], "uncertain"),
    ([said("no quote", "")], "uncertain"),
])
def test_verdict_rules(documents, assertions, expected):
    c, _ = check(claim("x"), documents, *assertions)
    assert c["support_verdict"] == expected


@pytest.mark.parametrize("label", ["supported", "unsupported", "uncertain"])
@pytest.mark.parametrize("assertion, verdict", [(OK, "supported"), (missing("a"), "unsupported")])
def test_original_label_is_kept_and_never_raised(documents, label, assertion, verdict):
    c, _ = check(claim("x", label=label), documents, assertion)
    assert c["label"] == label and c["support_verdict"] == verdict
    assert c["label_after_check"] == (label if verdict == "supported" else "unsupported")
    assert "label_downgraded_from" not in c


def test_quotes_ignore_ligatures_line_breaks_and_quote_style(documents):
    text = documents[("matter-a-petition", "v1")]
    assert "certiﬁcate signed" in text and "demanded before\nrelease" in text
    passages = [{"text": text}, {"text": "He said “hold the letter” today"}]
    assert inv._quote_found("no-dues certificate signed on 29 March 2026 was demanded before release", passages)
    assert inv._quote_found('He said "hold the letter"', passages)
    assert not inv._quote_found("certificate signed on 28 March 2026", passages)


@pytest.mark.parametrize("text", [
    "not json", "{}", '{"assertions": [], "reason": "r"}', '{"label": "supported", "reason": "old format"}',
    json.dumps({"assertions": [missing("a") | {"support": "maybe"}], "reason": "r"}),
    json.dumps({"assertions": [missing("a") | {"party_allegation": "false"}], "reason": "r"}),
])
def test_unusable_replies_are_failures_not_verdicts(documents, text):
    c = claim("x")
    inv.verify_claims(FakeLLMGateway([ScriptedTurn(text=text)]), [c], semantic=True, client_documents=documents)
    assert c["support_check"] == inv.FAILED and c["support_check_reason"]
    assert not {"support_verdict", "label_after_check", "semantic_verify"} & set(c)


# ---- attribution: naming the party covers every part of what that party says ----

HORIZON = "Horizon Assemblies asserts that payment of INR 480,000 was completed in full on 30 March 2026 under reference TXN-CEDAR-17."


def test_live_reply_for_r02_claim_8_no_longer_flags_the_amount(documents):
    """Gemini's actual reply of 25 December 2026, which left the amount unattributed."""
    c, _ = check(claim(HORIZON, ref("matter-a-response:v2", "v2", 0, 350)), documents,
                 said("Horizon Assemblies asserts that payment was completed in full.",
                      "The respondent says payment was completed in full.", alleged=True, attributed=True),
                 said("The payment amount was INR 480,000.", "invoice INV-2026-017 for INR 480,000", alleged=True),
                 missing("The payment date was 30 March 2026."), missing("The payment reference was TXN-CEDAR-17."))
    amount = c["semantic_verify"]["assertions"][1]
    assert amount["attributed_in_claim"] and amount["attribution_corrected"]
    assert "attribution_corrected" not in c["semantic_verify"]["assertions"][0]
    assert c["support_verdict"] == "partially_supported" and c["label"] == "supported"


def test_fully_cited_attributed_claim_is_supported_not_allegation(documents):
    c, _ = check(claim(HORIZON, ref("matter-a-response", "v2", 252, 412)), documents,
                 said("paid in full", "payment was completed in full", alleged=True, attributed=True),
                 said("INR 480,000", "INR 480,000 was paid on", alleged=True),
                 said("on 30 March 2026", "30 March 2026", alleged=True),
                 said("reference TXN-CEDAR-17", "payment reference as TXN-CEDAR-17", alleged=True))
    assert c["support_verdict"] == "supported" and c["label_after_check"] == "supported"


# Saved claims not used to design the checker, with their saved citations.
UNUSED = {
    "R01 I-C 4": ("The petitioner states that it received only INR 80,000 and that INR 400,000 remains unpaid.",
                  ref("matter-a-petition:v1", "v1", 262, 395),
                  [said("received only INR 80,000", "it has received only INR 80,000", alleged=True),
                   missing("INR 400,000 unpaid")], "partially_supported", "400,000"),
    "R01 I-D 3": ("Aster Components claims that the no-dues certificate signed on 29 March 2026 was demanded as a condition "
                  "before releasing remaining payments and denies that the invoice was fully settled.",
                  ref("matter-a-petition:v1", "v1", 350, 580),
                  [said("signed on 29 March 2026 and demanded", "signed on 29 March 2026 was demanded before", alleged=True),
                   missing("denies the invoice was fully settled")], "partially_supported", "settled"),
    "R03 I-D 24": ("Aster Components claims that only INR 80,000 has been received and that the no-dues certificate was "
                   "signed under pressure.", ref("matter-a-petition:v1", "v1", 250, 450),
                   [said("only INR 80,000 received", "received only INR 80,000", alleged=True),
                    missing("signed under pressure")], "partially_supported", "pressure"),
}


@pytest.mark.parametrize("name", UNUSED)
def test_unused_saved_claims_keep_their_attribution(documents, name):
    text, evidence, assertions, expected, absent = UNUSED[name]
    c, prompt = check(claim(text, evidence), documents, *assertions)
    assert c["support_verdict"] == expected
    assert all(a["attributed_in_claim"] for a in c["semantic_verify"]["assertions"])
    assert absent not in prompt.split("Cited passages:")[1].split("Split the claim")[0]


def test_unused_saved_claim_with_plain_and_is_left_to_the_model(documents):
    """R01 I-D claim 4: "... was signed voluntarily and ended the payment dispute"."""
    text = ("Horizon Assemblies asserts that the no-dues certificate dated 29 March 2026 was signed voluntarily and "
            "ended the payment dispute.")
    evidence = ref("matter-a-response:v2", "v2", 380, 560)
    parts = [("signed voluntarily", "29 March 2026 was signed voluntarily"), ("ended the dispute", "ended the payment dispute")]
    for attributed, expected in ((True, "supported"), (False, "supported_as_allegation")):
        c, _ = check(claim(text, evidence), documents, *[said(t, q, True, attributed) for t, q in parts])
        assert c["support_verdict"] == expected


@pytest.mark.parametrize("join", [", but the", "; the", ". The", ", while the", " and the", ", although the"])
def test_a_separate_factual_statement_is_not_covered(documents, join):
    text = f"The petitioner says that it received only INR 80,000{join} no-dues certificate was signed on 29 March 2026."
    c, _ = check(claim(text, ref("matter-a-petition", "v1", 331, 703)), documents, OK,
                 said("the certificate was signed on 29 March 2026", "certificate signed on 29 March 2026", alleged=True))
    assert c["support_verdict"] == "supported_as_allegation"
    assert [a["attributed_in_claim"] for a in c["semantic_verify"]["assertions"]] == [True, False]


def test_attributed_and_directly_recorded_statements_together(documents):
    text = "The petitioner says that it received only INR 80,000, but the petition does not state the date of the receipt."
    c, _ = check(claim(text), documents, OK,
                 said("the petition gives no date", "petition does not state the date of the INR 80,000 receipt"))
    assert c["support_verdict"] == "supported"


def test_two_parties_in_one_claim_are_left_to_the_model():
    assert not inv._attributed_throughout(
        "Horizon claims that it paid in full and the petitioner denies that the invoice was settled.")
    assert not inv._attributed_throughout("Horizon claims that it paid in full, whereas Aster says that it did not.")


@pytest.mark.parametrize("text, expected", [
    (HORIZON, True),
    ("The petitioner alleges that the certificate was signed under pressure.", True),
    ("Aster Components claims that it received INR 80,000 and that INR 400,000 remains unpaid.", True),
    ("The respondent denies that the certificate was obtained under pressure.", True),
    ("Aster Components claims payment from Horizon Assemblies.", False),            # a demand, not a statement
    ("The no-dues certificate was signed on 29 March 2026.", False),
    ("The retrieved text states that the question can be referred to arbitration.", False),
    ("The Supreme Court states that the voucher was obtained by coercion.", False),
    ("The certificate was signed, and Horizon asserts that it was voluntary.", False),
    ("It is not true that Horizon asserts that it paid.", False),
    ("The petitioner acknowledges receipt of INR 80,000 but disputes that the invoice was settled.", False),
    ("The petitioner claims that the certificate was demanded as a condition for payment.", True),
    ("The petitioner claims that it was unpaid, as the certificate was signed under pressure.", False),
    ("The petitioner claims that it was unpaid because the certificate was signed under pressure.", False),
])
def test_the_rule_only_covers_the_plain_form(text, expected):
    assert inv._attributed_throughout(text) is expected


def test_the_prompt_explains_attribution_without_using_a_test_claim(documents):
    _, prompt = check(claim("x"), documents, OK)
    assert "this covers every part of that statement" in prompt and "in its own voice" in prompt
    instructions = prompt.split("Split the claim")[1]
    assert not any(word in instructions for word in ("Horizon", "Aster", "petitioner", "respondent", "arbitrator", "settled"))


# ---- who is speaking: read from the source's own title, never assumed ----

TITLES = "Titles of the cited documents, copied from the documents:\n"


def titles_in(prompt):
    return prompt.split(TITLES)[1].split("\n\nCited passages:")[0].split("\n")


R01_ID_4 = ("Horizon Assemblies asserts that the no-dues certificate dated 29 March 2026 was signed voluntarily and "
            "ended the payment dispute.")


def test_r01_id_claim_4_is_shown_who_the_respondent_is(documents):
    """Rejected in the live check of 25 December 2026: the passage only says "the respondent"."""
    c, prompt = check(claim(R01_ID_4, ref("matter-a-response:v2", "v2", 380, 560)), documents,
                      said("signed voluntarily", "29 March 2026 was signed voluntarily", True, True),
                      said("ended the dispute", "ended the payment dispute", True, True))
    assert titles_in(prompt) == ["[matter-a-response:v2 | v2] HORIZON ASSEMBLIES - RESPONSE V2"]
    assert "horizon" not in prompt.split("Cited passages:")[1].split("Split the claim")[0].lower()
    assert c["support_verdict"] == c["label_after_check"] == "supported"
    assert c["support_evidence"]["sent"][0]["title"] == "HORIZON ASSEMBLIES - RESPONSE V2"


def test_the_wrong_party_instruction_is_gone(documents):
    _, prompt = check(claim("x"), documents, OK)
    assert "different party" not in prompt
    assert "are not a contradiction" in prompt and "do not guess" in prompt


# Saved claims that use a party's name where the cited passage says only "the petitioner" or "the respondent".
NAMED = {
    "R03 I-A 2": ("Aster Components claims that only INR 80,000 has been received.",
                  ref("matter-a-petition:v1", "v1", 331, 487), "received only INR 80,000", "ASTER COMPONENTS - PETITION"),
    "R03 I-D 5": ("Horizon Assemblies asserts that the full amount of INR 480,000 was paid on 30 March 2026.",
                  ref("matter-a-response:v2", "v2", 252, 412), "INR 480,000 was paid on 30 March 2026",
                  "HORIZON ASSEMBLIES - RESPONSE V2"),
    "response v1": ("Horizon Assemblies claims that INR 480,000 was paid on 28 March 2026.",
                    ref("matter-a-response | v1", "v1", 252, 412), "INR 480,000 was paid on 28 March 2026",
                    "HORIZON ASSEMBLIES - RESPONSE V1"),
}


@pytest.mark.parametrize("name", NAMED)
def test_named_party_claims_come_with_the_title_that_identifies_it(documents, name):
    text, evidence, quote, title = NAMED[name]
    c, prompt = check(claim(text, evidence), documents, said("the statement", quote, True, True))
    assert [line.split("] ")[1] for line in titles_in(prompt)] == [title]
    assert text.split()[0].lower() not in prompt.split("Cited passages:")[1].split("Split the claim")[0].lower()
    assert c["support_verdict"] == "supported"


def test_statement_credited_to_a_party_the_source_does_not_show_is_not_fully_supported(documents):
    """Aster credited with Horizon's statement: flagged as unestablished, not called contradicted."""
    c, prompt = check(claim("Aster Components asserts that payment was completed in full.",
                            ref("matter-a-response", "v2", 252, 412)), documents,
                      said("payment was completed in full", "payment was completed in full", True, True),
                      missing("this is Aster Components' statement"))
    assert titles_in(prompt) == ["[matter-a-response | v2] HORIZON ASSEMBLIES - RESPONSE V2"]
    assert c["support_verdict"] == "partially_supported" and c["label_after_check"] == "uncertain"


def test_titles_are_copied_from_whatever_the_source_says():
    made_up = {("d1", "v1"): "\nZED LTD - REPLY\nThe tenant says rent was paid.", ("d2", "v1"): "x" * 201 + "\nbody"}
    assert inv._source_title("d1 | v1", "v1", made_up) == "ZED LTD - REPLY"
    assert inv._source_title("d2", "v1", made_up) == "", "an over-long first line is left out, not cut"
    assert inv._source_title("d3", "v1", made_up) == "", "a document that may not be read has no title either"
    llm = Recorder([reply(missing("a"))])
    inv.semantic_verify(llm, claim("x", ref("d2", "v1", 202, 206)), made_up)
    assert titles_in(llm.prompts[0]) == ["[d2 | v1] (no title)"]


def test_project_code_names_no_party():
    source = (Path(inv.__file__).read_text(encoding="utf-8") + Path(rr.__file__).read_text(encoding="utf-8")).lower()
    assert "horizon" not in source and "aster " not in source and "aster'" not in source


@pytest.mark.parametrize("version", ["rag_plain", "rag_metadata", "clean_v1"])
def test_a_judgment_is_titled_once_however_many_passages_are_cited(documents, version):
    c, prompt = check(claim("x", ref(COURT, version, 100, 200), ref(COURT, version, 300, 400)), documents, missing("a"))
    assert titles_in(prompt) == [f"[{COURT} | {version}] National Insurance Co. Ltd vs M/S. Boghara Polyfab Pvt.Ltd"]


def test_each_client_version_keeps_its_own_title(documents):
    _, prompt = check(claim("x", ref("matter-a-response", "v1", 252, 412), ref("matter-a-response", "v2", 252, 412)),
                      documents, missing("a"))
    assert [line[-2:] for line in titles_in(prompt)] == ["V1", "V2"]


def test_a_title_cannot_support_a_detail(documents):
    """The title was not cited, so words found only there leave the claim unproven."""
    c, _ = check(claim("The second version of the response gives the payment date.", ref("matter-a-response", "v2", 252, 412)),
                 documents, said("second version", "HORIZON ASSEMBLIES - RESPONSE V2"),
                 said("gives the payment date", "INR 480,000 was paid on"))
    assert c["support_verdict"] == "uncertain"


# ---- inference: what must follow, not what is likely ----

def test_r01_id_claim_3_denial_that_is_not_in_the_passage_blocks_full_support(documents):
    """The live check inferred the denial from "INR 400,000 remains unpaid"."""
    text, evidence, assertions, _, absent = UNUSED["R01 I-D 3"]
    c, prompt = check(claim(text, evidence), documents, *assertions)
    assert c["support_verdict"] == "partially_supported" and c["label_after_check"] == "uncertain"
    assert absent not in prompt.split("Cited passages:")[1].split("Split the claim")[0]
    assert "only likely, usual" in prompt and "must itself be reported" in prompt
    assert "that the passages do not name" in prompt


@pytest.mark.parametrize("found", [1, 3, 6])
def test_one_absent_detail_always_blocks_full_support(documents, found):
    c, _ = check(claim("x"), documents, *[OK] * found, missing("one important detail"))
    assert c["support_verdict"] == "partially_supported" and c["label_after_check"] != "supported"


# ---- evidence: whole, or recorded as left out ----

def test_several_long_passages_all_reach_the_checker_whole(documents):
    ranges = [(57264, 58867), (58869, 60750), (47600, 49600)]
    c, prompt = check(claim("x", *[ref(COURT, "rag_plain", a, b) for a, b in ranges]), documents, missing("a"))
    source = inv._source_text(COURT, "rag_plain")
    assert all(f"[{COURT} | rag_plain | {a}:{b}] {source[a:b]}" in prompt for a, b in ranges)
    assert len(c["support_evidence"]["sent"]) == 3 and c["support_evidence"]["excluded"] == []


def test_over_limit_passage_is_left_out_whole_and_recorded(documents, monkeypatch):
    monkeypatch.setattr(config, "SUPPORT_EVIDENCE_CHARS", 200)
    c, prompt = check(claim("x", ref("matter-a-petition", "v1", 331, 487), ref("matter-a-petition", "v1", 488, 703)),
                      documents, OK)
    assert [e["reason"] for e in c["support_evidence"]["excluded"]] == ["over support evidence limit"]
    assert "P3. The petitioner" not in prompt and "could not be included" in prompt


@pytest.mark.parametrize("assertions, expected", [
    ([OK], "supported"),
    ([missing("a")], "uncertain"),
    ([OK, missing("a")], "uncertain"),
    ([denied("a", "INR 400,000 remains unpaid")], "uncertain"),
    ([OK | {"attributed_in_claim": False}], "uncertain"),
])
@pytest.mark.parametrize("unread", [ref("matter-a-petition", "v9", 0, 50), ref("matter-a-petition", "v1", 0, 99_999)])
def test_unread_evidence_never_leads_to_unsupported(documents, assertions, expected, unread):
    c = claim("x", ref("matter-a-petition", "v1", 331, 487), unread)
    inv.verify_claims(FakeLLMGateway([reply(*assertions)]), [c], semantic=True, client_documents=documents)
    assert c["support_verdict"] == expected
    assert c["support_evidence"]["excluded"][0]["reason"] == "citation could not be read"


def test_claims_with_nothing_readable_are_not_judged(documents, monkeypatch):
    monkeypatch.setattr(config, "SUPPORT_EVIDENCE_CHARS", 100)
    none, unreadable, long = claim("a"), claim("b", ref("nope", "v1", 0, 5)), claim("c")
    none["evidence"] = []
    inv.verify_claims(FakeLLMGateway([]), [none, unreadable, long], semantic=True, client_documents=documents)
    assert [c["support_check"] for c in (none, unreadable, long)] == [
        inv.NOT_RUN_NO_PASSAGE, inv.NOT_RUN_NO_PASSAGE, inv.NOT_RUN_EVIDENCE]
    assert all(c["support_check_reason"] and "support_verdict" not in c for c in (none, unreadable, long))


# ---- repeats ----

BASE = "Horizon claims that the full payment of INR 480,000 was made on 30 March 2026."


@pytest.mark.parametrize("other", [
    BASE.replace("480,000", "400,000"), BASE.replace("30 March", "28 March"), BASE.replace("2026", "2016"),
    BASE.replace("was made", "was not made"), BASE.replace("Horizon", "Aster"), BASE.replace("claims", "denies"),
    BASE.replace("full payment", "payment"), BASE.replace("Horizon claims that the", "The"),
    BASE.replace("2026.", "2026, if the certificate is valid."), BASE.replace("INR", "USD"),
])
def test_claims_that_differ_in_substance_are_never_grouped(other):
    assert inv._claim_key(claim(BASE)) != inv._claim_key(claim(other))


@pytest.mark.parametrize("a, b", [
    ("Aster paid Horizon.", "Horizon paid Aster."),
    ("A civil court may ignore the voucher.", "A civil court or arbitrator may ignore the voucher."),
    ("The dispatch has been authorized.", "The dispatch has been authorized by the client."),
    ("A court must consider it.", "A court may consider it."),
    ("The certificate was signed.", "The certificate was signed under pressure."),
    ("The date moved from 28 March to 30 March.", "The date moved from 30 March to 28 March."),
])
def test_order_actors_and_conditions_matter(a, b):
    assert inv._claim_key(claim(a)) != inv._claim_key(claim(b))


def test_same_words_are_repeats_but_a_different_label_is_not():
    assert inv._claim_key(claim(BASE)) == inv._claim_key(claim(BASE.replace("claims", "asserts").replace("was", "has been")))
    assert inv._claim_key(claim(BASE)) != inv._claim_key(claim(BASE, label="unsupported"))


def test_repeats_wait_and_never_copy_a_verdict(documents):
    claims = [claim("Point one."), claim("Point one."), claim("Point two.")]
    turns = [reply(OK), reply(missing("a"))]
    inv.verify_claims(FakeLLMGateway(turns), claims, semantic=True, budget=2, client_documents=documents)
    assert [c.get("support_verdict") for c in claims] == ["supported", None, "unsupported"]
    assert claims[1]["support_check"] == inv.NOT_RUN_REPEAT and "label_after_check" not in claims[1]
    saved = inv.InvestigationResult("I-B", "R03", [], [], claims, [], [], [], {}).as_dict()
    assert saved["claims"][1]["repeat_of_claim"] == 1 and "repeat_of_claim" not in saved["claims"][0]
    # with checks to spare a repeat gets its own check, which may differ
    claims = [claim("Point one."), claim("Point one.")]
    inv.verify_claims(FakeLLMGateway([reply(OK), reply(missing("a"))]), claims, semantic=True, client_documents=documents)
    assert [c["support_verdict"] for c in claims] == ["supported", "unsupported"]


# ---- the limit ----

@pytest.mark.parametrize("unreadable", [0, 1, 3, 6])
def test_never_more_than_six_attempts(documents, unreadable):
    claims = [claim(f"Point {n}.") for n in range(9)] + [claim("Point 0.")]
    llm = Recorder([ScriptedTurn(text="not json")] * unreadable + [reply(OK)] * (6 - unreadable))
    totals = inv.verify_claims(llm, claims, semantic=True, client_documents=documents)
    assert len(llm.prompts) == 6 and totals["semantically_checked"] == 6 - unreadable
    assert [c["support_check"] for c in claims] == (
        [inv.FAILED] * unreadable + [inv.CHECKED] * (6 - unreadable) + [inv.NOT_RUN_BUDGET] * 3 + [inv.NOT_RUN_REPEAT])
    assert all(("support_check_reason" in c) != (c["support_check"] == inv.CHECKED) for c in claims)


def test_every_status_without_a_verdict_has_a_reason():
    statuses = {v for k, v in vars(inv).items() if k.startswith("NOT_RUN_") or k == "FAILED"}
    assert statuses == set(inv.CHECK_REASONS)
