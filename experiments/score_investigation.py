#!/usr/bin/env python
"""Task 3 scoring, OFFLINE and evaluation-only (reads research/reference_evidence.json after the runs).

Evidence item covered: some claim's cited text shares >= 60% of the reference passage's 5-word sequences,
in the same document. A required finding is "evidence-touched" when any of its evidence items is covered;
that shows the right passage was cited, not that the finding was stated correctly.
`--verify` also runs the support checker on the reference's own labelled claims (false accept / reject)."""
import json, re, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments"))
from adapters import research_runner
from core import investigate
from core.llm_gateway import LLMGateway, UsageTracker, PRIMARY

REF = json.loads((ROOT / "research/reference_evidence.json").read_text(encoding="utf-8"))
EVIDENCE = {e["evidence_id"]: e for e in REF["evidence"]}


def grams(text):
    words = re.findall(r"[a-z0-9]+", text.lower())
    return {tuple(words[i:i + 5]) for i in range(max(1, len(words) - 4))}


def score(run_dir):
    questions = research_runner.load_questions()
    rows = []
    for path in sorted(Path(run_dir).glob("R0*_I-*.json")):
        qid, strategy = path.stem.split("_")
        run = json.loads(path.read_text(encoding="utf-8"))
        if "claims" not in run:
            rows.append({"question": qid, "strategy": strategy, "error": run.get("error")})
            continue
        documents = research_runner.build_permitted_documents(questions[qid])
        cited = {}
        for claim in run["claims"]:
            for ref in claim.get("evidence", []):
                text = investigate._source_text(ref["document_id"], ref["source_version"], documents)
                if text:
                    cited.setdefault(ref["document_id"].split(" | ")[0], set()).update(grams(text[ref["start"]:ref["end"]]))
        spec = next(q for q in REF["questions"] if q["question_id"] == qid)
        needed = sorted({i for f in spec["required_findings"] for i in f["evidence_ids"]})
        covered = [i for i in needed
                   if len(grams(EVIDENCE[i]["text"]) & cited.get(EVIDENCE[i]["document_id"], set()))
                   >= 0.6 * len(grams(EVIDENCE[i]["text"]))]
        verdicts = [c["support_verdict"] for c in run["claims"] if "support_verdict" in c]
        usage = run["usage"]
        rows.append({"question": qid, "strategy": strategy, "model": usage["model"], "claims": len(run["claims"]),
                     "structurally_invalid": sum(not c["structural_verify"]["structurally_valid"] for c in run["claims"]),
                     "support_checked": len(verdicts), "checked_supported": verdicts.count("supported"),
                     "evidence_covered": f"{len(covered)}/{len(needed)}",
                     "findings_evidence_touched": f"{sum(any(i in covered for i in f['evidence_ids']) for f in spec['required_findings'])}/{len(spec['required_findings'])}",
                     "missing_evidence_items": len(run.get("missing_evidence", [])),
                     "model_calls": usage["model_calls"], "input_tokens": usage["input_tokens"],
                     "output_tokens": usage["output_tokens"], "wall_seconds": run.get("wall_seconds"),
                     "cost": usage["cost"]})
    (Path(run_dir) / "scores.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
    for row in rows:
        print(row)


def verify(run_dir):
    llm = LLMGateway(model_config=PRIMARY, usage=UsageTracker())
    questions = research_runner.load_questions()
    rows = []
    for spec in REF["questions"]:
        documents = research_runner.build_permitted_documents(questions[spec["question_id"]])
        for item in spec["checked_claims"]:
            claim = {"text": item["claim"], "label": "supported",
                     "evidence": [{k: EVIDENCE[i][k] for k in ("document_id", "source_version", "start", "end")}
                                  for i in item["evidence_ids"]]}
            investigate.verify_claims(llm, [claim], semantic=True, client_documents=documents)
            verdict = claim.get("support_verdict")
            rows.append({"question": spec["question_id"], "claim": item["claim"], "reference": item["label"],
                         "support_check": claim["support_check"], "verdict": verdict,
                         "accepted": verdict == "supported",
                         "structurally_valid": claim["structural_verify"]["structurally_valid"]})
    bad = [r for r in rows if r["reference"] == "unsupported"]
    good = [r for r in rows if r["reference"] == "supported"]
    summary = {"false_acceptance": f"{sum(r['accepted'] for r in bad)}/{len(bad)}",
               "false_rejection": f"{sum(not r['accepted'] for r in good)}/{len(good)}",
               "structure_only_would_accept_unsupported": f"{sum(r['structurally_valid'] for r in bad)}/{len(bad)}",
               "model": llm.usage.model, "model_calls": llm.usage.model_calls,
               "input_tokens": llm.usage.input_tokens, "output_tokens": llm.usage.output_tokens}
    (Path(run_dir) / "verification.json").write_text(json.dumps({"summary": summary, "rows": rows}, indent=2),
                                                     encoding="utf-8")
    print(summary)
    for r in rows:
        print(r["question"], r["reference"], "->", r["verdict"], r["support_check"])


if __name__ == "__main__":
    (verify if "--verify" in sys.argv else score)(sys.argv[1])
