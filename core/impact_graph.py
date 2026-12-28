"""The Evidence-to-Action Impact Graph: the central differentiator connecting Tasks 2, 3 and
4 through one real, queryable structure, not three independent features that happen to share
a UI tab.

Nodes: documents (by document_id:version, with a supersedes chain), memory facts (Task 2),
investigation findings (Task 3, persisted via investigate.persist_findings), experiential
lessons (Task 2/M-D), and proposals/approvals (Task 4).

Edges: `derived_from` (fact/finding -> the document version it was read from), `supersedes`
(a newer document version -> the one it replaces), `depends_on` (a proposal/approval -> the
document version(s) its action relies on).

The graph is rebuilt on demand from SandboxState (cheap at this scale, and guarantees it is
never stale relative to state itself — there is no separate copy to keep in sync).
`impact_of_new_version()` is the actual integration point: given a newly-arrived document
version, it walks backward through `derived_from`/`depends_on` edges from every PRIOR version
of that same document to find every fact, finding, proposal and approval that relied on the
now-superseded text — this is what lets Task 4's review genuinely answer "what does this
change affect and why", instead of an LLM guessing from the notification text alone.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional


@dataclass
class Node:
    id: str
    kind: str  # document | fact | finding | lesson | proposal | approval
    data: dict = field(default_factory=dict)


@dataclass
class Edge:
    source: str
    target: str
    relation: str  # derived_from | supersedes | depends_on


class ImpactGraph:
    def __init__(self):
        self.nodes: dict = {}
        self.edges: list = []

    def add_node(self, node_id: str, kind: str, **data) -> None:
        if node_id not in self.nodes:
            self.nodes[node_id] = Node(id=node_id, kind=kind, data=data)

    def add_edge(self, source: str, target: str, relation: str) -> None:
        if source in self.nodes and target in self.nodes:
            self.edges.append(Edge(source=source, target=target, relation=relation))

    def edges_to(self, target_id: str, relation: Optional[str] = None) -> list:
        return [e for e in self.edges if e.target == target_id and (relation is None or e.relation == relation)]

    def as_dict(self) -> dict:
        """A JSON-friendly export for the UI (node/edge lists), not used internally."""
        return {
            "nodes": [{"id": n.id, "kind": n.kind, **n.data} for n in self.nodes.values()],
            "edges": [{"source": e.source, "target": e.target, "relation": e.relation} for e in self.edges],
        }


def _doc_node_id(document_id: str, version: str) -> str:
    return f"doc:{document_id}:{version}"


def build_graph(state) -> ImpactGraph:
    g = ImpactGraph()

    for doc in state.documents.values():
        node_id = _doc_node_id(doc["document_id"], doc["version"])
        g.add_node(node_id, "document", document_id=doc["document_id"], version=doc["version"], kind_label=doc.get("kind"))
    for doc in state.documents.values():  # second pass: supersedes edges need both nodes to already exist
        if doc.get("supersedes"):
            g.add_edge(_doc_node_id(doc["document_id"], doc["version"]),
                       _doc_node_id(doc["document_id"], doc["supersedes"]), "supersedes")

    for mem_id, m in state.memory.items():
        g.add_node(mem_id, "fact", text=m.get("text", "")[:200], active=m.get("active", True))
        if m.get("source_document_id") and m.get("source_version"):
            target = _doc_node_id(m["source_document_id"], m["source_version"])
            g.add_node(target, "document", document_id=m["source_document_id"], version=m["source_version"], external=True)
            g.add_edge(mem_id, target, "derived_from")

    for fid, f in state.findings.items():
        g.add_node(fid, "finding", text=f.get("text", "")[:200], label=f.get("label"),
                   issue=f.get("issue"), active=f.get("active", True))
        for ref in f.get("evidence", []):
            doc_id, version = ref.get("document_id"), ref.get("source_version")
            if not doc_id or not version:
                continue
            target = _doc_node_id(doc_id, version)
            g.add_node(target, "document", document_id=doc_id, version=version, external=True)
            g.add_edge(fid, target, "derived_from")

    for lid, l in state.lessons.items():
        g.add_node(lid, "lesson", text=l.get("lesson_text", "")[:200], trigger_tags=l.get("trigger_tags", []))

    for aid, p in state.proposals.items():
        node_id = f"proposal:{aid}"
        g.add_node(node_id, "proposal", operation=p.get("operation"), status=p.get("status"), intent_id=p.get("intent_id"))
        for ref in p.get("source_versions", []):
            target = _doc_node_id(ref["document_id"], ref["version"])
            if target in g.nodes:
                g.add_edge(node_id, target, "depends_on")

    for approval in state.approval_records:
        node_id = f"approval:{approval['approval_id']}"
        g.add_node(node_id, "approval", intent_id=approval["intent_id"], action_id=approval["action_id"])
        for ref in approval.get("source_versions", []):
            target = _doc_node_id(ref["document_id"], ref["version"])
            if target in g.nodes:
                g.add_edge(node_id, target, "depends_on")

    return g


@dataclass
class ImpactReport:
    document_id: str
    new_version: str
    affected: list = field(default_factory=list)  # [{"node_id","kind","reason"}]

    def as_dict(self) -> dict:
        return {"document_id": self.document_id, "new_version": self.new_version, "affected": self.affected}

    def summary(self) -> str:
        if not self.affected:
            return f"No existing fact, finding or proposal depended on an earlier version of {self.document_id}."
        lines = [f"{item['kind']} {item['node_id']}: {item['reason']}" for item in self.affected]
        return "\n".join(lines)


def impact_of_new_version(graph: ImpactGraph, document_id: str, new_version: str) -> ImpactReport:
    prior_nodes = [n for n in graph.nodes.values()
                   if n.kind == "document" and n.data.get("document_id") == document_id and n.data.get("version") != new_version]
    affected, seen = [], set()
    for prior in prior_nodes:
        for e in graph.edges_to(prior.id):
            if e.relation not in ("derived_from", "depends_on") or e.source in seen:
                continue
            seen.add(e.source)
            node = graph.nodes[e.source]
            affected.append({
                "node_id": e.source, "kind": node.kind,
                "reason": f"relies on {document_id}:{prior.data.get('version')}, now superseded by {new_version}",
            })
    return ImpactReport(document_id=document_id, new_version=new_version, affected=affected)


def apply_staleness_flags(state, report: ImpactReport) -> int:
    """Actually mutates state (not just a report): a finding/fact that depended on a
    now-superseded document is flagged for review. This never silently changes the text
    itself — only an explicit write_memory correction or a re-investigation does that — it
    marks WHY it needs attention, satisfying 'flag stale conclusions' as a real state change,
    not just a UI annotation."""
    flagged = 0
    for item in report.affected:
        if item["kind"] == "finding" and item["node_id"] in state.findings:
            state.findings[item["node_id"]]["stale"] = True
            state.findings[item["node_id"]]["stale_reason"] = item["reason"]
            state.log("finding_flagged_stale", finding_id=item["node_id"], reason=item["reason"])
            flagged += 1
        elif item["kind"] == "fact" and item["node_id"] in state.memory:
            state.memory[item["node_id"]]["flagged_for_review"] = True
            state.memory[item["node_id"]]["flag_reason"] = item["reason"]
            state.log("fact_flagged_for_review", memory_id=item["node_id"], reason=item["reason"])
            flagged += 1
        elif item["kind"] == "proposal":
            action_id = item["node_id"].split("proposal:", 1)[-1]
            if action_id in state.proposals:
                state.proposals[action_id]["status"] = "needs_review"
                state.proposals[action_id]["review_reason"] = item["reason"]
                state.log("proposal_flagged_for_review", action_id=action_id, reason=item["reason"])
                flagged += 1
    return flagged
