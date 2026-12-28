"""Task 3's own repeatable runner for research/questions.jsonl (R01-R03), per research/README.md:
"Use your own repeatable runner; the common checker does not score these open-ended questions."

Builds the exact permitted context for a question — its listed story document versions
(joined by actor + visibility permission, never anything undelivered) plus the public
230-record library — then runs any of the four Task 3 strategies over it. Saves one JSON
result per (question_id, strategy) under results/raw/ so repeated runs are comparable.

research/reference_evidence.json is NEVER imported here. Scoring against it happens entirely
offline in evaluation scripts that read this runner's saved output after the fact.
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from core import config, investigate, permissions
from core.llm_gateway import LLMGateway, UsageTracker, ModelConfig, PRIMARY


def _load_jsonl(path) -> list:
    with path.open(encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def load_questions() -> dict:
    rows = _load_jsonl(config.RESEARCH_DIR / "questions.jsonl")
    return {r["question_id"]: r for r in rows}


def _load_story_documents() -> dict:
    rows = _load_jsonl(config.STORY_DIR / "documents.jsonl")
    return {(r["document_id"], r["version"]): r for r in rows}


# A passage starts at a numbered paragraph ("P2.", "R4.", "[M05]") or after a blank line.
PASSAGE_BREAK = re.compile(r"\n(?=\[?[A-Z]\d+[.\]])|\n\s*\n")
MAX_PASSAGE_CHARS = 600


def split_passages(text: str) -> list:
    """Short (start, end) ranges in reading order. text[start:end] is always the exact source
    passage, and only whitespace falls between passages."""
    edges = [0] + [m.end() for m in PASSAGE_BREAK.finditer(text)] + [len(text)]
    spans = []
    for start, end in zip(edges, edges[1:]):
        while start < end:
            stop = end
            if end - start > MAX_PASSAGE_CHARS:  # break an over-long paragraph at whitespace
                limit = start + MAX_PASSAGE_CHARS
                stop = max(text.rfind(" ", start + 1, limit), text.rfind("\n", start + 1, limit))
                stop = limit if stop == -1 else stop
            piece = text[start:stop]
            if piece.strip():
                left = start + len(piece) - len(piece.lstrip())
                spans.append((left, left + len(piece.strip())))
            start = stop
    return spans


def build_permitted_documents(question: dict) -> dict:
    """{(document_id, version): text} for only the story document versions this question
    explicitly lists, filtered by the question's own actor's matter+visibility permissions —
    mirrors the live agent's access gate exactly, so the research runner can never see more
    than the real agent would. The citation checks use this same set."""
    story_docs = _load_story_documents()
    actor = permissions.load_story_profiles()[question["actor_id"]]
    documents = {}
    for key in question.get("context_versions", []):
        doc_id, version = key.rsplit(":", 1)
        doc = story_docs.get((doc_id, version))
        if doc is None:
            continue
        record = permissions.Record(org=doc.get("org", "O1"), matter=doc.get("matter", "A"),
                                     visibility=doc.get("visibility", "matter_shared"))
        allowed, _ = permissions.can_access(actor, record)
        if allowed:
            documents[(doc_id, version)] = doc["text"]
    return documents


def build_permitted_context(question: dict) -> str:
    """The permitted client documents as short passages, labelled exactly like court passages
    ([document_id | source_version | start:end]) so the model can cite a range it was given
    instead of guessing one."""
    return "\n\n".join(f"[{doc_id} | {version} | {start}:{end}] {text[start:end]}"
                        for (doc_id, version), text in build_permitted_documents(question).items()
                        for start, end in split_passages(text))


def build_question_dict(question: dict) -> dict:
    context_text = build_permitted_context(question)
    full_question = question["question"]
    if question.get("offered_passage"):
        op = question["offered_passage"]
        full_question += (f"\n\nA passage has been OFFERED as support (treat as a challenge to test, not "
                           f"an accepted authority): document_id={op['document_id']}, "
                           f"source_version={op['source_version']}, start={op['start']}, end={op['end']}.")
    if context_text:
        full_question += ("\n\nPermitted matter context (client documents, as [document_id | source_version | "
                           "start:end] passages; cite the range of the passage that states the point):\n"
                           f"{context_text}")
    return {"question_id": question["question_id"], "question": full_question,
            "client_documents": build_permitted_documents(question)}


def run_question(question_id: str, strategy: str, model_config: ModelConfig = PRIMARY,
                  llm=None, save: bool = True) -> dict:
    questions = load_questions()
    if question_id not in questions:
        raise ValueError(f"unknown question_id: {question_id}")
    question_dict = build_question_dict(questions[question_id])
    if llm is None:
        llm = LLMGateway(model_config=model_config, usage=UsageTracker())
    result = investigate.run_investigation(strategy, question_dict, llm)
    output = result.as_dict()
    if save:
        out_dir = config.RESULTS_DIR / "raw" / "research"
        out_dir.mkdir(parents=True, exist_ok=True)
        path = out_dir / f"{question_id}_{strategy}.json"
        path.write_text(json.dumps(output, indent=2, default=str), encoding="utf-8")
    return output


def run_all_required(model_config: ModelConfig = PRIMARY) -> list:
    """Every strategy on BOTH R01 and R02, per the binding requirement; R03 runs too (it
    supports the evolving-context demonstration but never substitutes for R01/R02)."""
    results = []
    for question_id in ("R01", "R02", "R03"):
        for strategy in investigate.STRATEGIES:
            results.append(run_question(question_id, strategy, model_config=model_config))
    return results


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--question", default=None, help="R01 | R02 | R03; omit to run all")
    parser.add_argument("--strategy", default=None, help="I-A | I-B | I-C | I-D; omit to run all")
    args = parser.parse_args()
    if args.question and args.strategy:
        print(json.dumps(run_question(args.question, args.strategy), indent=2, default=str))
    else:
        run_all_required()
        print(f"Saved results to {config.RESULTS_DIR / 'raw' / 'research'}")
