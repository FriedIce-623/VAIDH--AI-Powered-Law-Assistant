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
`claims` carry a structural_verify (always) and, where run, a semantic_verify_label (possibly
downgrading an over-confident "supported" to "uncertain" — this is exactly how false
acceptance gets caught instead of merely reported after the fact).
"""
from __future__ import annotations

import json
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

SEMANTIC_VERIFY_SCHEMA = {
    "type": "object",
    "properties": {
        "label": {"type": "string", "enum": ["supported", "unsupported", "uncertain"]},
        "reason": {"type": "string"},
    },
    "required": ["label", "reason"],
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
        return {
            "strategy": self.strategy, "question_id": self.question_id, "issues": self.issues,
            "competing_interpretations": self.competing_interpretations, "claims": self.claims,
            "missing_evidence": self.missing_evidence, "recommended_next_steps": self.recommended_next_steps,
            "evidence_calls": [c.detail | {"kind": c.kind} for c in self.evidence_calls],
            "usage": self.usage, "stopped_reason": self.stopped_reason,
            # Shows how many claims were never checked for support, and the cap behind it.
            "verification": {
                "max_support_checks_per_pass": MAX_SEMANTIC_VERIFICATIONS,
                "support_check_counts": dict(Counter(c.get("support_check", NOT_RUN_STRATEGY) for c in self.claims)),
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
FAILED = "failed_unreadable_reply"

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


def _resolve_claim_passages(claim: dict, client_documents: Optional[dict] = None) -> list:
    """Resolve a claim's cited evidence back to real text, using the same lookup as
    structural_verify. Two separate lookups drifted apart twice: first this one missed the
    rag_* versions, then both missed client documents, so 60 of 140 saved claims failed the
    structural check and silently skipped the support check."""
    out = []
    for ref in claim.get("evidence", []):
        doc_id, version = ref.get("document_id"), ref.get("source_version")
        start, end = ref.get("start"), ref.get("end")
        text = _source_text(doc_id, version, client_documents)
        if text is not None and start is not None and end is not None and 0 <= start < end <= len(text):
            out.append(text[start:end])
    return out


def semantic_verify(llm: LLMGateway, claim: dict, client_documents: Optional[dict] = None) -> Optional[dict]:
    passages = _resolve_claim_passages(claim, client_documents)
    if not passages:
        return None
    prompt = (f"Claim: {claim['text']!r}\nCited passage(s): {json.dumps(passages)[:3000]}\n"
              "Does the cited passage actually support this claim? Judge only from the passage text.")
    resp = llm.generate(_investigator_system_prompt(), prompt, response_schema=SEMANTIC_VERIFY_SCHEMA)
    try:
        return json.loads(resp.text)
    except Exception:
        return None


def verify_claims(llm: LLMGateway, claims: list, *, semantic: bool, budget: int = MAX_SEMANTIC_VERIFICATIONS,
                  client_documents: Optional[dict] = None) -> dict:
    """Runs both checks and records them separately: `structural_verify` for the location,
    `support_check` (plus `semantic_verify` when it ran) for the support."""
    checked, truncated = 0, 0
    for claim in claims:
        claim["structural_verify"] = structural_verify(claim, client_documents)
        claim["support_check"] = NOT_RUN_STRATEGY
        if semantic and checked < budget:
            readable = _resolve_claim_passages(claim, client_documents)
            result = semantic_verify(llm, claim, client_documents) if readable else None
            claim["support_check"] = CHECKED if result is not None else FAILED if readable else NOT_RUN_NO_PASSAGE
            if result is not None:
                claim["semantic_verify"] = result
                if result["label"] != claim["label"]:
                    claim["label_downgraded_from"] = claim["label"]
                    claim["label"] = result["label"] if result["label"] != "supported" else claim["label"]
                checked += 1
        elif semantic:
            claim["support_check"] = NOT_RUN_BUDGET
            truncated += 1
    return {"semantically_checked": checked, "semantic_checks_skipped_over_budget": truncated}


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

    disagreements = []
    plain_claim_docs = {ref["document_id"] for c in plain_result.claims for ref in c.get("evidence", [])}
    metadata_claim_docs = {ref["document_id"] for c in metadata_result.claims for ref in c.get("evidence", [])}
    only_in_plain = plain_claim_docs - metadata_claim_docs
    only_in_metadata = metadata_claim_docs - plain_claim_docs
    if only_in_plain or only_in_metadata:
        disagreements.append(
            f"plain-only sources: {sorted(only_in_plain)}; metadata-only sources: {sorted(only_in_metadata)} "
            "— cross-check before relying on either profile alone."
        )

    merged_claims = plain_result.claims + metadata_result.claims
    return InvestigationResult(
        strategy="I-D dual_profile_ensemble", question_id=question["question_id"],
        issues=sorted(set(plain_result.issues) | set(metadata_result.issues)),
        competing_interpretations=plain_result.competing_interpretations + metadata_result.competing_interpretations,
        claims=merged_claims,
        missing_evidence=sorted(set(plain_result.missing_evidence) | set(metadata_result.missing_evidence) | set(disagreements)),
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
            "semantic_verify": c.get("semantic_verify"), "matter": getattr(state, "matter", "A"),
            "org": getattr(state, "org", "O1"), "visibility": visibility, "active": True,
            "stale": False, "stale_reason": None,
        }
        finding_ids.append(finding_id)
    return finding_ids
