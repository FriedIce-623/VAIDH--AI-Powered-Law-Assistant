"""Task 3 — four autonomous-investigation strategies over the SAME evidence surface (both
RAG profiles, all 8 NLP units, raw judgment/sentence text). Verification is built into every
strategy (never bolted on only to the proposed one): a free structural check (does the cited range
exist in a source this question may use — NOT whether it supports the claim) runs on every
claim in every strategy; I-B/I-C/I-D add a bounded LLM-based semantic check of support on
top, which is the genuine strategy-level difference in "how seriously is support actually
checked." Each claim's `support_check` says whether that second check ran, and if not, why.

  I-A single_pass_rag        — one retrieval call, one synthesis call. Baseline: fast, cheap,
                                 shallow — no issue decomposition, no re-querying.
  I-B iterative_issue_driven  — decompose into issues, retrieve per issue, re-query once for
                                 any issue whose evidence came back thin, then synthesize.
  I-C adversarial_challenger  — I-B plus an explicit challenger pass that deliberately queries
                                 for the STRONGEST counter-evidence against the leading
                                 interpretation (mirrors Kavya's role: "does this citation
                                 actually say what it's being used to say?").
  I-D dual_profile_ensemble   — runs I-B once per retrieval profile (plain, metadata) and
                                 cross-checks: where the two profiles' top evidence disagrees,
                                 that disagreement is itself reported as an uncertainty, not
                                 silently resolved by picking one.

Every strategy returns the SAME result shape so comparisons are direct; `evidence_calls`
records every unit/retrieval call made (for "contribution of selected resources"), and
`claims` carry a structural_verify (always) and, where the support check ran, a detailed
`support_verdict` and the three-way `label_after_check` it leads to (this is how false
acceptance gets caught). The model's own `label` is never changed.
"""
from __future__ import annotations

import json
import re
import unicodedata
from collections import Counter
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Optional

from core import config, units, retrieval
from core.llm_gateway import LLMGateway

MAX_SEMANTIC_VERIFICATIONS = 6  # bounded, cost-aware; overflow is reported, never silently dropped

ISSUES_SCHEMA = {
    "type": "object",
    "properties": {"issues": {"type": "array", "items": {"type": "string"}}},
    "required": ["issues"],
}

EVIDENCE_REF_SCHEMA = {
    "type": "object",
    "properties": {
        "document_id": {"type": "string"}, "source_version": {"type": "string"},
        "start": {"type": "integer"}, "end": {"type": "integer"},
    },
    "required": ["document_id", "source_version", "start", "end"],
}

CLAIM_SCHEMA = {
    "type": "object",
    "properties": {
        "text": {"type": "string"},
        "label": {"type": "string", "enum": ["supported", "unsupported", "uncertain"]},
        "issue": {"type": "string"},
        "evidence": {"type": "array", "items": EVIDENCE_REF_SCHEMA},
    },
    "required": ["text", "label", "evidence"],
}

FINDINGS_SCHEMA = {
    "type": "object",
    "properties": {
        "competing_interpretations": {
            "type": "array",
            "items": {"type": "object", "properties": {
                "position": {"type": "string"},
                "evidence_document_ids": {"type": "array", "items": {"type": "string"}},
                "weaknesses": {"type": "string"},
            }, "required": ["position"]},
        },
        "claims": {"type": "array", "items": CLAIM_SCHEMA},
        "missing_evidence": {"type": "array", "items": {"type": "string"}},
        "recommended_next_steps": {"type": "array", "items": {"type": "string"}},
    },
    "required": ["claims"],
}

CHALLENGE_SCHEMA = {
    "type": "object",
    "properties": {
        "counter_evidence_found": {"type": "boolean"},
        "counter_position": {"type": "string"},
        "counter_claims": {"type": "array", "items": CLAIM_SCHEMA},
        "overturns_leading_interpretation": {"type": "boolean"},
        "assessment": {"type": "string"},
    },
    "required": ["counter_evidence_found", "assessment"],
}

# The support check reports on each assertion separately; code, not the model, sets the verdict.
SEMANTIC_VERIFY_SCHEMA = {
    "type": "object",
    "properties": {
        "assertions": {"type": "array", "items": {"type": "object", "properties": {
            "text": {"type": "string"},
            "support": {"type": "string", "enum": ["supported", "contradicted", "not_mentioned"]},
            "party_allegation": {"type": "boolean"},
            "attributed_in_claim": {"type": "boolean"},
            "quote": {"type": "string"},
        }, "required": ["text", "support", "party_allegation", "attributed_in_claim", "quote"]}},
        "reason": {"type": "string"},
    },
    "required": ["assertions", "reason"],
}


def _investigator_system_prompt() -> str:
    return (
        "You are a legal research investigator working over a public library of 230 court "
        "judgments. Never invent a citation, offset, or quotation. Every claim you assert must "
        "carry an evidence reference (document_id, source_version, start, end) that genuinely "
        "appears in material you retrieved. If you cannot find support, label the claim "
        "'unsupported' or 'uncertain' rather than omitting the problem. An offered passage from "
        "another party is a CHALLENGE to test, not an authority to accept at face value — read "
        "surrounding context before judging what it actually establishes. Distinguish what a "
        "judgment holds from what a party merely argued or a court merely reported."
    )


@dataclass
class EvidenceCall:
    kind: str  # "retrieve" | "unit" | "read_text" | "context"
    detail: dict


@dataclass
class InvestigationResult:
    strategy: str
    question_id: str
    issues: list
    competing_interpretations: list
    claims: list
    missing_evidence: list
    recommended_next_steps: list
    evidence_calls: list
    usage: dict
    stopped_reason: str = "completed"

    def as_dict(self) -> dict:
        claims, first = [], {}
        for number, c in enumerate(self.claims, 1):  # numbered here because I-C and I-D join two passes
            original = first.setdefault(_claim_key(c), number)
            claims.append(c | {"repeat_of_claim": original} if c.get("support_check") == NOT_RUN_REPEAT else c)
        return {
            "strategy": self.strategy, "question_id": self.question_id, "issues": self.issues,
            "competing_interpretations": self.competing_interpretations, "claims": claims,
            "missing_evidence": self.missing_evidence, "recommended_next_steps": self.recommended_next_steps,
            "evidence_calls": [c.detail | {"kind": c.kind} for c in self.evidence_calls],
            "usage": self.usage, "stopped_reason": self.stopped_reason,
            # Shows how many claims were never checked for support, and the cap behind it.
            "verification": {
                "max_support_checks_per_pass": MAX_SEMANTIC_VERIFICATIONS,
                "max_support_evidence_chars": config.SUPPORT_EVIDENCE_CHARS,
                "support_check_counts": dict(Counter(c.get("support_check", NOT_RUN_STRATEGY) for c in self.claims)),
                "support_verdict_counts": dict(Counter(c["support_verdict"] for c in self.claims if "support_verdict" in c)),
            },
        }


# --------------------------------------------------------------------------------------
# Structural (free) verification — applied to EVERY claim, in EVERY strategy
# --------------------------------------------------------------------------------------

# Values of claim["support_check"]. Only CHECKED means the cited text was compared with the claim.
CHECKED = "checked"
NOT_RUN_STRATEGY = "not_run_strategy_has_no_support_check"
NOT_RUN_BUDGET = "not_run_over_budget"
NOT_RUN_NO_PASSAGE = "not_run_no_readable_citation"
NOT_RUN_REPEAT = "not_run_repeat_of_earlier_claim"
NOT_RUN_EVIDENCE = "not_run_evidence_over_limit"
FAILED = "failed_unreadable_reply"

# Saved as claim["support_check_reason"] on every claim that has no verdict.
CHECK_REASONS = {
    NOT_RUN_STRATEGY: "This strategy does not check support.",
    NOT_RUN_BUDGET: "The limit on support checks was reached before this claim.",
    NOT_RUN_NO_PASSAGE: "None of the claim's citations could be read, so there was nothing to check it against.",
    NOT_RUN_REPEAT: "It repeats an earlier claim, and the limit on support checks was reached. "
                    "The earlier claim's verdict does not apply to it.",
    NOT_RUN_EVIDENCE: "Its cited text is longer than one support check allows, so none of it was sent.",
    FAILED: "The check was attempted, but the model's reply could not be read.",
}

# Values of claim["support_verdict"], and the three-way label each leads to.
SUPPORTED, AS_ALLEGATION = "supported", "supported_as_allegation"
PARTIAL, UNSUPPORTED, UNCERTAIN = "partially_supported", "unsupported", "uncertain"
LABEL_AFTER = {SUPPORTED: "supported", AS_ALLEGATION: "uncertain", PARTIAL: "uncertain",
               UNSUPPORTED: "unsupported", UNCERTAIN: "uncertain"}

COURT_VERSIONS = ("clean_v1", "rag_plain", "rag_metadata")


def _source_text(document_id: str, version: str, client_documents: Optional[dict] = None) -> Optional[str]:
    """The one text lookup behind both checks. Court texts are public; a client document is
    found only in `client_documents` ({(document_id, version): text}), which the caller has
    already limited to what this question's actor may read. Offsets are never moved between
    versions."""
    # Models also write the id as "matter-a-petition:v1" or, copying the passage labels,
    # "matter-a-petition | v1" / "sc-... | rag_plain"; accept these only if the versions agree.
    base_id, separator, suffix = (document_id or "").replace(" | ", ":").partition(":")
    if separator and suffix != version:
        return None
    if version == "clean_v1":
        doc = units.load_judgments().get(base_id)
        return doc["text"] if doc else None
    if version in COURT_VERSIONS:
        doc = retrieval.load_profile_documents(version[len("rag_"):]).get(base_id)
        return doc["text"] if doc else None
    return (client_documents or {}).get((base_id, version))


def _source_title(document_id: str, version: str, client_documents: Optional[dict] = None) -> str:
    """The source's own title, word for word: a judgment's recorded title, or a client document's
    first line. Empty if there is none or the first line is too long to be a title."""
    text = _source_text(document_id, version, client_documents)
    if text is None:
        return ""
    if version in COURT_VERSIONS:
        base_id = document_id.replace(" | ", ":").partition(":")[0]
        return units.load_judgments().get(base_id, {}).get("title") or ""
    first_line = text.strip().partition("\n")[0].strip()
    return first_line if len(first_line) <= 200 else ""


def _source_key(ref: dict, client_documents: Optional[dict] = None) -> Optional[str]:
    """One name for one source, however its id was written; None unless it really resolves.
    A judgment is the same source in every profile. A client document is a different source in
    each version."""
    doc_id, version = ref.get("document_id"), ref.get("source_version")
    if _source_text(doc_id, version, client_documents) is None:
        return None
    base_id = doc_id.replace(" | ", ":").partition(":")[0]
    return base_id if version in COURT_VERSIONS else f"{base_id}:{version}"


def structural_verify(claim: dict, client_documents: Optional[dict] = None) -> dict:
    """Does each cited range exist in a source this question may use? This says nothing about
    whether the text there supports the claim; that is semantic_verify's job."""
    problems = []
    for ref in claim.get("evidence", []):
        doc_id, version = ref.get("document_id"), ref.get("source_version")
        start, end = ref.get("start"), ref.get("end")
        text = _source_text(doc_id, version, client_documents)
        if text is None:
            if version in COURT_VERSIONS:
                problems.append(f"unknown document_id {doc_id} for version {version}")
            else:
                problems.append(f"{doc_id} version '{version}' is not a court text or a client document "
                                "permitted for this question")
            continue
        if start is None or end is None or not (0 <= start < end <= len(text)):
            problems.append(f"offsets out of range for {doc_id} ({start}:{end}, len={len(text)})")
    return {"structurally_valid": len(problems) == 0, "problems": problems}


def _support_evidence(claim: dict, client_documents: Optional[dict] = None) -> tuple:
    """(passages to check the claim against, what was left out and why), using the same lookup
    as structural_verify. Passages are whole: one that does not fit is left out, never cut."""
    sent, excluded, size = [], [], 0
    for ref in claim.get("evidence", []):
        doc_id, version = ref.get("document_id"), ref.get("source_version")
        start, end = ref.get("start"), ref.get("end")
        place = {"document_id": doc_id, "source_version": version, "start": start, "end": end}
        text = _source_text(doc_id, version, client_documents)
        if text is None or start is None or end is None or not 0 <= start < end <= len(text):
            excluded.append(place | {"reason": "citation could not be read"})
        elif size + end - start > config.SUPPORT_EVIDENCE_CHARS:
            excluded.append(place | {"reason": "over support evidence limit"})
        elif place not in [{k: p[k] for k in place} for p in sent]:
            sent.append(place | {"title": _source_title(doc_id, version, client_documents), "text": text[start:end]})
            size += end - start
    return sent, excluded


def _plain(text: str) -> str:
    """For comparing a quote with its source: ignores case, line breaks, ligatures and quote style."""
    text = re.sub("[“”]", '"', re.sub("[‘’`]", "'", unicodedata.normalize("NFKC", text)))
    return " ".join(text.split()).casefold()


def _quote_found(quote: str, passages: list) -> bool:
    quote = _plain(quote).strip("\"' ")
    return len(quote) >= 8 and any(quote in _plain(p["text"]) for p in passages)


def _verdict(assertions: list, evidence_missing: bool) -> str:
    """Fixed rules, so the same findings always give the same verdict. When some cited evidence
    was not read, only full support counts: anything else might be answered by the missing text."""
    support = [a["support"] for a in assertions]
    quotes_ok = all(a["quote_found"] for a in assertions if a["support"] != "not_mentioned")
    alleged = any(a["support"] == "supported" and a["party_allegation"] and not a["attributed_in_claim"]
                  for a in assertions)
    if set(support) == {"supported"} and quotes_ok and not alleged:
        return SUPPORTED
    if evidence_missing or not quotes_ok:
        return UNCERTAIN
    if "contradicted" in support or "supported" not in support:
        return UNSUPPORTED
    return PARTIAL if "not_mentioned" in support else AS_ALLEGATION


_SAYS = r"(?:asserts|alleges|claims|contends|maintains|says|states|denies|disputes)"
_NAMED_SPEAKER = re.compile(rf"(?P<speaker>[\w.&'-]+(?: [\w.&'-]+){{0,5}}) {_SAYS} that\b(?P<rest>.*)", re.I | re.S)
_NOT_A_PARTY = re.compile(  # a text or a court, or an opening that is not simply "<party> asserts that"
    r"\b(?:court|judge|judgments?|tribunal|arbitrator|text|passage|document|record|evidence|authority|library|"
    r"meeting|law|that|which|who|if|when|not|no|nobody|neither|is|was|and|or|but)\b", re.I)
_MAY_CHANGE_VOICE = re.compile(
    rf"[;:]|[.?!]\s+\S|\b(?:but|while|whereas|however|although|though|yet|which|because|since|as(?! an? ))\b"
    rf"|\band\b(?! (?:that|{_SAYS} that)\b)", re.I)


def _attributed_throughout(claim_text: str) -> bool:
    """True only for the plain form "<party> asserts that ..." with nothing that might start a
    separate statement in the claim's own voice. Every other wording is left to the model."""
    match = _NAMED_SPEAKER.fullmatch(" ".join(claim_text.replace("’", "'").split()))
    return bool(match) and not _NOT_A_PARTY.search(match["speaker"]) and not _MAY_CHANGE_VOICE.search(match["rest"])


def semantic_verify(llm: LLMGateway, claim: dict, client_documents: Optional[dict] = None) -> Optional[dict]:
    """One support check. None when there is nothing to check against or the reply is unusable."""
    passages, excluded = _support_evidence(claim, client_documents)
    if not passages:
        return None
    shown = "\n\n".join(f"[{p['document_id']} | {p['source_version']} | {p['start']}:{p['end']}] {p['text']}"
                        for p in passages)
    titles = "\n".join(dict.fromkeys(f"[{p['document_id']} | {p['source_version']}] {p['title'] or '(no title)'}"
                                     for p in passages))
    prompt = (
        f"Claim: {claim['text']}\n\nTitles of the cited documents, copied from the documents:\n{titles}\n\n"
        f"Cited passages:\n{shown}\n\n"
        + ("Some of the evidence cited for this claim could not be included.\n" if excluded else "")
        + "Split the claim into its separate assertions. Treat each name, date, amount, reference number, "
        "actor and condition as something that must itself appear in the passages. Judge each assertion "
        "only from the passages. The one exception is the name of the party whose statement it is, "
        "explained under 'Who is speaking'.\n"
        "- support: 'supported' if a passage states it, 'contradicted' if a passage states otherwise, "
        "'not_mentioned' if the passages do not say. Do not fill gaps from general knowledge.\n"
        "- What counts as stated: the same thing in other words, or something that must be true given the "
        "passage's own words, such as a total of figures it gives. Something that is only likely, usual or "
        "a natural next step is an assumption: use 'not_mentioned'. A statement, denial, admission or act "
        "by a party must itself be reported; do not work it out from something else that party said. A rule "
        "stated for one kind of person or body does not cover another that the passages do not name. "
        "Example: 'the tenant says two months' rent is owed' does not state that the tenant denies "
        "receiving a notice.\n"
        "- party_allegation: true if the passage only reports that a party says, claims, alleges or denies "
        "it; false if a court states it or the document records it directly.\n"
        "- attributed_in_claim: true if the claim itself says whose assertion it is. When the claim says that "
        "a party asserts, claims, states, alleges or denies something, this covers every part of that "
        "statement, including each amount, date and reference number you split out, even if your wording "
        "leaves out the party's name. It does not cover a separate statement the claim makes in its own "
        "voice. Example: in 'The seller says it sent 5 crates on Monday, but the gate was locked', the "
        "crates and the day are true and the gate is false.\n"
        "- quote: the exact continuous words from one passage that support or contradict it, copied "
        "without changes; empty if not mentioned. Never quote a title.\n"
        "Who is speaking: a passage may call a party by its role, such as 'the tenant', while the claim uses "
        "its name. Use the titles and passages, and nothing else, to see whether they are the same party. A "
        "title that names a party as the author of that kind of document is enough. If they are the same, "
        "accept the name and do not list the speaker as an assertion. A name and a role that differ in "
        "wording are not a contradiction. If the titles and passages do not show that the named party made "
        "the statement, do not guess: add one assertion saying whose statement it is, marked "
        "'not_mentioned'. Use the titles only for this, never as support for any other detail.\n"
        "Give a short overall reason.")
    resp = llm.generate(_investigator_system_prompt(), prompt, response_schema=SEMANTIC_VERIFY_SCHEMA)
    try:
        reply = json.loads(resp.text)
        assertions = [{"text": str(a["text"]), "support": a["support"], "party_allegation": a["party_allegation"],
                       "attributed_in_claim": a["attributed_in_claim"], "quote": str(a["quote"])}
                      for a in reply["assertions"]]
        reason = str(reply["reason"])
    except Exception:
        return None
    if not assertions or any(a["support"] not in ("supported", "contradicted", "not_mentioned")
                             or not isinstance(a["party_allegation"], bool)
                             or not isinstance(a["attributed_in_claim"], bool) for a in assertions):
        return None
    for a in assertions:
        a["quote_found"] = a["support"] != "not_mentioned" and _quote_found(a["quote"], passages)
        if not a["attributed_in_claim"] and _attributed_throughout(claim["text"]):
            a["attributed_in_claim"] = True
            a["attribution_corrected"] = True  # the model's own answer was false
    return {"verdict": _verdict(assertions, bool(excluded)), "reason": reason, "assertions": assertions}


_FILLER = {"a", "an", "the", "was", "were", "is", "are", "be", "been", "has", "have", "had", "that", "of"}


def _claim_key(claim: dict) -> tuple:
    """Claims are repeats only when these match exactly: the same words in the same order, apart
    from small filler words and says/claims/asserts/states "that". Any other difference (an
    amount, date, party, negation or condition) keeps them separate."""
    text = unicodedata.normalize("NFKC", claim.get("text") or "").replace("’", "'").casefold()
    text = re.sub(r"\b(claims|asserts|states|says) that\b", "says", text)
    words = re.findall(r"\w+(?:[-.,/:']\w+)*|[^\w\s.,;:!?'\"()“”]", text)
    return (claim.get("label"), *(w for w in words if w not in _FILLER))


def verify_claims(llm: LLMGateway, claims: list, *, semantic: bool, budget: int = MAX_SEMANTIC_VERIFICATIONS,
                  client_documents: Optional[dict] = None) -> dict:
    """Runs both checks and records them separately: `structural_verify` for the location,
    `support_check` (plus `support_verdict` when it ran) for the support. The claim's own
    `label` is never changed.

    Distinct claims are checked before repeats. A repeat only waits; it never takes another
    claim's verdict. Every attempt counts towards the budget, readable or not."""
    seen, distinct, repeats = set(), [], []
    for claim in claims:
        claim["structural_verify"] = structural_verify(claim, client_documents)
        claim["support_check"] = NOT_RUN_STRATEGY
        key = _claim_key(claim)
        (repeats if key in seen else distinct).append(claim)
        seen.add(key)
    attempted, checked, skipped = 0, 0, 0
    for position, claim in enumerate(distinct + repeats if semantic else []):
        sent, excluded = _support_evidence(claim, client_documents)
        claim["support_evidence"] = {"sent": [{k: v for k, v in p.items() if k != "text"} for p in sent],
                                     "excluded": excluded}
        if not sent:
            too_long = any(e["reason"] == "over support evidence limit" for e in excluded)
            claim["support_check"] = NOT_RUN_EVIDENCE if too_long else NOT_RUN_NO_PASSAGE
        elif attempted >= budget:
            claim["support_evidence"]["sent"] = []
            claim["support_check"] = NOT_RUN_BUDGET if position < len(distinct) else NOT_RUN_REPEAT
            skipped += 1
        else:
            attempted += 1
            result = semantic_verify(llm, claim, client_documents)
            claim["support_check"] = FAILED if result is None else CHECKED
            if result is not None:
                checked += 1
                claim["semantic_verify"] = result
                claim["support_verdict"] = result["verdict"]
                # A check can lower the model's own label but never raise it.
                after = LABEL_AFTER[result["verdict"]]
                keep = after == "supported" or claim.get("label") == "unsupported"
                claim["label_after_check"] = claim.get("label") if keep else after
    for claim in claims:
        if claim["support_check"] in CHECK_REASONS:
            claim["support_check_reason"] = CHECK_REASONS[claim["support_check"]]
    return {"semantically_checked": checked, "semantic_checks_skipped_over_budget": skipped}


# --------------------------------------------------------------------------------------
# Shared retrieval/evidence-gathering helpers
# --------------------------------------------------------------------------------------

def _gather_evidence(question: str, profile: str, top_k: int = 6) -> tuple:
    bundle = retrieval.retrieve_passages(question, profile=profile, top_k=top_k)
    call = EvidenceCall(kind="retrieve", detail={"query": question, "profile": profile, "top_k": top_k,
                                                  "n_results": len(bundle["results"])})
    return bundle["results"], call


@lru_cache(maxsize=1)
def _title_index() -> dict:
    """judgment title (lowercased) -> document_id, so a citation's reported case_name can be
    resolved to an actual document in this library, where present."""
    index = {}
    for doc_id, doc in units.load_judgments().items():
        title = (doc.get("title") or "").strip().lower()
        if title:
            index[title] = doc_id
    return index


def _resolve_case_name_to_document_id(case_name: str) -> Optional[str]:
    if not case_name:
        return None
    needle = case_name.strip().lower()
    index = _title_index()
    if needle in index:
        return index[needle]
    for title, doc_id in index.items():
        if needle and (needle in title or title in needle):
            return doc_id
    return None


def _follow_citations(document_ids: list) -> tuple:
    """For each already-relevant document, read its citations unit and try to resolve each
    cited case to a document_id IN THIS LIBRARY, returning {document_id: case_name} for any
    that resolve. Citations to cases outside the 230-record library correctly resolve to
    nothing — that absence is itself reported via missing_evidence, not silently dropped."""
    calls = []
    resolved = {}
    for doc_id in document_ids:
        result = units.get_unit("citations", doc_id)
        calls.append(EvidenceCall(kind="unit", detail={"unit_id": "citations", "document_id": doc_id,
                                                          "available": result.get("available")}))
        if not result.get("available"):
            continue
        for row in result["data"]:
            if row.get("scope") != "cited_case":
                continue
            target_id = _resolve_case_name_to_document_id(row.get("case_name", ""))
            if target_id and target_id not in resolved and target_id not in document_ids:
                resolved[target_id] = row.get("case_name")
    return resolved, calls


def _build_context(retrieved: list) -> tuple:
    """The judgment passages for one prompt, plus an EvidenceCall recording what was sent and
    what was left out. Passages go in best first and always whole: at the first one that does not
    fit RESEARCH_CONTEXT_CHARS, it and everything ranked below it are excluded and recorded."""
    passages, stats = retrieval.whole_passages(retrieved, _source_text)
    limit, blocks, sent, excluded, size = config.RESEARCH_CONTEXT_CHARS, [], [], stats.pop("unreadable"), 0
    full = False
    for p in passages:
        ref = {k: p[k] for k in ("document_id", "source_version", "start", "end")}
        block = f"[{p['document_id']} | {p['source_version']} | {p['start']}:{p['end']}] {p['text']}"
        cost = len(block) + (2 if blocks else 0)
        full = full or size + cost > limit
        if full:
            excluded.append(ref | {"reason": "over context limit"})
            continue
        blocks.append(block)
        sent.append(ref)
        size += cost
    return "\n\n".join(blocks), EvidenceCall(kind="context", detail={
        "limit_chars": limit, "sent_chars": size, "chunks_retrieved": len(retrieved), **stats,
        "sent": sent, "excluded": excluded})


def _synthesize_findings(llm: LLMGateway, question: str, context_text: str, issue: str = "") -> dict:
    prompt = (f"Research question: {question}\n{('Focus issue: ' + issue) if issue else ''}\n"
              f"Retrieved evidence:\n{context_text}\n"
              "Produce competing interpretations, claims (each with a real evidence reference), "
              "missing evidence, and recommended next enquiries. Do not accept an offered passage "
              "as authoritative without checking what it actually says in context.")
    resp = llm.generate(_investigator_system_prompt(), prompt, response_schema=FINDINGS_SCHEMA)
    try:
        return json.loads(resp.text)
    except Exception:
        return {"competing_interpretations": [], "claims": [], "missing_evidence": [], "recommended_next_steps": []}


# --------------------------------------------------------------------------------------
# I-A: single-pass RAG baseline
# --------------------------------------------------------------------------------------

def run_single_pass_rag(question: dict, llm: LLMGateway) -> InvestigationResult:
    calls = []
    passages, call = _gather_evidence(question["question"], profile="plain", top_k=6)
    calls.append(call)
    context, context_call = _build_context(passages)
    calls.append(context_call)
    findings = _synthesize_findings(llm, question["question"], context)
    verify_claims(llm, findings["claims"], semantic=False, client_documents=question.get("client_documents"))
    return InvestigationResult(
        strategy="I-A single_pass_rag", question_id=question["question_id"], issues=[],
        competing_interpretations=findings.get("competing_interpretations", []),
        claims=findings["claims"], missing_evidence=findings.get("missing_evidence", []),
        recommended_next_steps=findings.get("recommended_next_steps", []),
        evidence_calls=calls, usage=llm.usage.as_dict(),
    )


# --------------------------------------------------------------------------------------
# I-B: iterative issue-driven investigation
# --------------------------------------------------------------------------------------

def _identify_issues(llm: LLMGateway, question: str) -> list:
    resp = llm.generate(_investigator_system_prompt(),
                         f"Research question: {question}\nIdentify 2-4 distinct legal/factual issues to investigate.",
                         response_schema=ISSUES_SCHEMA)
    try:
        return json.loads(resp.text)["issues"]
    except Exception:
        return [question]


def run_iterative_issue_driven(question: dict, llm: LLMGateway, profile: str = "plain") -> InvestigationResult:
    calls = []
    issues = _identify_issues(llm, question["question"])
    all_claims, all_interps, all_missing, all_next = [], [], [], []
    for issue in issues:
        passages, call = _gather_evidence(issue, profile=profile, top_k=5)
        calls.append(call)
        if len(passages) < 2:  # thin evidence -> one bounded re-query with a broadened query
            broader_passages, call2 = _gather_evidence(f"{question['question']} {issue}", profile=profile, top_k=5)
            calls.append(call2)
            passages = list({p["chunk_id"]: p for p in passages + broader_passages}.values())

        top_doc_ids = list(dict.fromkeys(p["document_id"] for p in passages))[:3]
        resolved_citations, cite_calls = _follow_citations(top_doc_ids)
        calls.extend(cite_calls)
        for cited_doc_id in list(resolved_citations)[:2]:  # bounded: at most 2 followed authorities per issue
            excerpt = units.read_judgment_text(cited_doc_id, 0, 600)
            calls.append(EvidenceCall(kind="read_text", detail={"document_id": cited_doc_id,
                                                                    "reason": "followed citation"}))
            if excerpt.get("available"):
                passages = list(passages) + [{"document_id": cited_doc_id, "source_version": excerpt["source_version"],
                                               "source_start": 0, "source_end": 600, "text": excerpt["text"]}]

        context, context_call = _build_context(passages)
        calls.append(context_call)
        findings = _synthesize_findings(llm, question["question"], context, issue=issue)
        all_claims.extend(findings["claims"])
        all_interps.extend(findings.get("competing_interpretations", []))
        all_missing.extend(findings.get("missing_evidence", []))
        all_next.extend(findings.get("recommended_next_steps", []))
    verify_claims(llm, all_claims, semantic=True, client_documents=question.get("client_documents"))
    return InvestigationResult(
        strategy="I-B iterative_issue_driven", question_id=question["question_id"], issues=issues,
        competing_interpretations=all_interps, claims=all_claims, missing_evidence=all_missing,
        recommended_next_steps=all_next, evidence_calls=calls, usage=llm.usage.as_dict(),
    )


# --------------------------------------------------------------------------------------
# I-C: adversarial challenger (proposed)
# --------------------------------------------------------------------------------------

def run_adversarial_challenger(question: dict, llm: LLMGateway, profile: str = "plain") -> InvestigationResult:
    base = run_iterative_issue_driven(question, llm, profile=profile)
    leading = next((c for c in base.competing_interpretations), None)
    leading_position = leading["position"] if leading else question["question"]
    challenge_query = f"strongest evidence AGAINST the position that: {leading_position}"
    passages, call = _gather_evidence(challenge_query, profile=profile, top_k=6)
    base.evidence_calls.append(call)
    context, context_call = _build_context(passages)
    base.evidence_calls.append(context_call)
    prompt = (f"Leading interpretation so far: {leading_position!r}\n"
              f"Potentially contradicting evidence:\n{context}\n"
              "Actively try to refute or qualify the leading interpretation. If you find genuine "
              "counter-evidence, say so plainly and assess whether it overturns the leading "
              "interpretation or merely narrows it.")
    resp = llm.generate(_investigator_system_prompt(), prompt, response_schema=CHALLENGE_SCHEMA)
    try:
        challenge = json.loads(resp.text)
    except Exception:
        challenge = {"counter_evidence_found": False, "assessment": "challenge parse failure"}

    counter_claims = challenge.get("counter_claims", [])
    verify_claims(llm, counter_claims, semantic=True, client_documents=question.get("client_documents"))
    claims = base.claims + counter_claims
    interps = list(base.competing_interpretations)
    if challenge.get("counter_evidence_found"):
        interps.append({"position": challenge.get("counter_position", "(counter-position)"),
                         "evidence_document_ids": [p["document_id"] for p in passages[:3]],
                         "weaknesses": challenge.get("assessment", "")})
    return InvestigationResult(
        strategy="I-C adversarial_challenger", question_id=question["question_id"], issues=base.issues,
        competing_interpretations=interps, claims=claims,
        missing_evidence=base.missing_evidence, recommended_next_steps=base.recommended_next_steps,
        evidence_calls=base.evidence_calls, usage=llm.usage.as_dict(),
        stopped_reason=f"challenge_overturns={challenge.get('overturns_leading_interpretation', False)}",
    )


# --------------------------------------------------------------------------------------
# I-D: dual-profile retrieval ensemble
# --------------------------------------------------------------------------------------

def run_dual_profile_ensemble(question: dict, llm: LLMGateway) -> InvestigationResult:
    plain_result = run_iterative_issue_driven(question, llm, profile="plain")
    metadata_result = run_iterative_issue_driven(question, llm, profile="metadata")

    disagreements, unresolved = [], set()

    def cited_sources(claims: list) -> set:
        keys = set()
        for ref in (ref for c in claims for ref in c.get("evidence", [])):
            key = _source_key(ref, question.get("client_documents"))
            if key is None:
                unresolved.add(f"{ref.get('document_id')} ({ref.get('source_version')})")
            else:
                keys.add(key)
        return keys

    plain_claim_docs, metadata_claim_docs = cited_sources(plain_result.claims), cited_sources(metadata_result.claims)
    only_in_plain = plain_claim_docs - metadata_claim_docs
    only_in_metadata = metadata_claim_docs - plain_claim_docs
    if only_in_plain or only_in_metadata:
        disagreements.append(
            f"plain-only sources: {sorted(only_in_plain)}; metadata-only sources: {sorted(only_in_metadata)} "
            "— cross-check before relying on either profile alone."
        )
    notes = list(disagreements)
    if unresolved:
        notes.append(f"cited sources that could not be identified, left out of the profile comparison: {sorted(unresolved)}")

    merged_claims = plain_result.claims + metadata_result.claims
    return InvestigationResult(
        strategy="I-D dual_profile_ensemble", question_id=question["question_id"],
        issues=sorted(set(plain_result.issues) | set(metadata_result.issues)),
        competing_interpretations=plain_result.competing_interpretations + metadata_result.competing_interpretations,
        claims=merged_claims,
        missing_evidence=sorted(set(plain_result.missing_evidence) | set(metadata_result.missing_evidence) | set(notes)),
        recommended_next_steps=sorted(set(plain_result.recommended_next_steps) | set(metadata_result.recommended_next_steps)),
        evidence_calls=plain_result.evidence_calls + metadata_result.evidence_calls,
        usage=llm.usage.as_dict(),
        stopped_reason=f"profile_disagreements={len(disagreements)}",
    )


STRATEGIES = {
    "I-A": run_single_pass_rag,
    "I-B": run_iterative_issue_driven,
    "I-C": run_adversarial_challenger,
    "I-D": run_dual_profile_ensemble,
}


def run_investigation(strategy_name: str, question: dict, llm: LLMGateway) -> InvestigationResult:
    if strategy_name not in STRATEGIES:
        raise ValueError(f"unknown investigation strategy: {strategy_name}")
    return STRATEGIES[strategy_name](question, llm)


def persist_findings(state, result: InvestigationResult, visibility: str = "team_internal") -> list:
    """Bridge Task 3's output into queryable state (core/impact_graph.py reads state.findings),
    so a finding is something the system can later recognise as affected by new evidence —
    not just text returned once and forgotten. Each finding keeps its originating evidence
    refs (document_id/version) so the impact graph can connect it back to source documents.
    """
    finding_ids = []
    for i, c in enumerate(result.claims):
        finding_id = f"FINDING-{result.question_id}-{len(state.findings) + 1:03d}"
        state.findings[finding_id] = {
            "finding_id": finding_id, "question_id": result.question_id, "strategy": result.strategy,
            "text": c["text"], "label": c.get("label", "uncertain"), "issue": c.get("issue"),
            "evidence": c.get("evidence", []), "structural_verify": c.get("structural_verify"),
            "semantic_verify": c.get("semantic_verify"), "support_verdict": c.get("support_verdict"),
            "label_after_check": c.get("label_after_check"), "matter": getattr(state, "matter", "A"),
            "org": getattr(state, "org", "O1"), "visibility": visibility, "active": True,
            "stale": False, "stale_reason": None,
        }
        finding_ids.append(finding_id)
    return finding_ids
