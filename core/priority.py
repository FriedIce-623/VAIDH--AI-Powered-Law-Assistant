"""Task 4: order the matter's pending work, and say why each item sits where it does.

Deterministic on purpose: no model call, so the same state always gives the same order and a reader can
check it. Rules, in order:
  1. Urgency tier: 1 the source it relies on was superseded; 2 overdue; 3 due within 3 days;
     4 due within 14 days; 5 needs a re-check but has no date; 6 later or undated.
  2. Within a tier: earlier due time, then work that unblocks an effect (approved and ready) before work
     waiting for a decision, before ordinary tasks, before research re-checks; then item id.
  3. Dependencies: an item is never listed before something it depends on, and a prerequisite inherits
     the urgency of the most urgent item waiting for it.
"""
from __future__ import annotations

from datetime import datetime, timezone
from typing import Optional

from core import permissions
from core.state_store import SandboxState

KIND_ORDER = {"approved_action": 0, "proposal": 1, "task": 2, "research_recheck": 3}
TIER_REASON = {1: "relies on a superseded source", 2: "overdue", 3: "due within 3 days",
               4: "due within 14 days", 5: "needs a re-check", 6: "no near deadline"}
_FAR = datetime.max.replace(tzinfo=timezone.utc)


def _when(value) -> Optional[datetime]:
    if not value:
        return None
    try:
        parsed = datetime.fromisoformat(str(value))
    except ValueError:
        return None
    return parsed if parsed.tzinfo else parsed.replace(tzinfo=timezone.utc)


def superseded_sources(state: SandboxState, source_versions: list) -> list:
    replaced = {(d.get("document_id"), d.get("supersedes")) for d in state.documents.values() if d.get("supersedes")}
    return [f"{v['document_id']}:{v['version']}" for v in source_versions or []
            if v.get("document_id") in state.stale_document_ids or (v.get("document_id"), v.get("version")) in replaced]


def open_items(state: SandboxState, approver: str = "nisha") -> list:
    """Every piece of pending work in the state, before ordering."""
    items = []
    for intent in {a["intent_id"] for a in state.approval_records}:
        approval = state.current_approval_for(intent)  # only the latest approval of an intent counts
        if state.find_ledger_entry(approval["action_id"]):
            continue
        payload = approval.get("payload", {})
        items.append({"id": approval["action_id"], "kind": "approved_action", "title": payload.get("title") or
                      payload.get("operation"), "owner": payload.get("owner") or approval.get("approver_id"),
                      "due": payload.get("remind_at") or payload.get("due"), "depends_on": [],
                      "superseded": superseded_sources(state, approval.get("source_versions")),
                      "next_step": "execute", "matter": state.matter, "visibility": "team_internal"})
    approved = {a["action_id"] for a in state.approval_records}
    for action_id, p in state.proposals.items():
        if p.get("status") != "needs_approval" or action_id in approved or state.find_ledger_entry(action_id):
            continue
        payload = p.get("payload") or {}
        items.append({"id": action_id, "kind": "proposal", "title": payload.get("title") or p.get("operation"),
                      "owner": approver, "due": payload.get("remind_at") or payload.get("due"),
                      "depends_on": p.get("depends_on", []),
                      "superseded": superseded_sources(state, p.get("source_versions")),
                      "next_step": "approve or reject", "matter": state.matter, "visibility": "team_internal"})
    for task_id, t in state.tasks.items():
        if str(t.get("status", "open")).lower() in ("done", "completed", "cancelled"):
            continue
        items.append({"id": task_id, "kind": "task", "title": t.get("title") or task_id, "owner": t.get("owner"),
                      "due": t.get("due"), "depends_on": t.get("depends_on", []), "superseded": [],
                      "next_step": "complete", "matter": t.get("matter", state.matter),
                      "visibility": t.get("visibility", "team_internal")})
    for finding_id, f in state.findings.items():
        if f.get("stale") and f.get("active", True):
            items.append({"id": finding_id, "kind": "research_recheck", "title": str(f.get("text", ""))[:120],
                          "owner": "arjun", "due": None, "depends_on": [], "superseded": [f.get("stale_reason")],
                          "next_step": "re-check the finding", "matter": f.get("matter", state.matter),
                          "visibility": f.get("visibility", "team_internal")})
    return items


def _tier(item: dict, now: Optional[datetime]) -> int:
    if item["superseded"] and item["kind"] != "research_recheck":
        return 1
    due = _when(item["due"])
    if due and now:
        if due < now:
            return 2
        days = (due - now).total_seconds() / 86400
        if days <= 3:
            return 3
        if days <= 14:
            return 4
        return 6
    return 5 if item["kind"] == "research_recheck" else 6


def order(items: list, now: str = "") -> list:
    """Return the items in priority order, each with `rank`, `tier` and `reason`."""
    moment = _when(now)
    by_id = {i["id"]: i for i in items}
    keys = {i["id"]: (_tier(i, moment), _when(i["due"]) or _FAR, KIND_ORDER.get(i["kind"], 9), i["id"])
            for i in items}
    effective = dict(keys)
    for _ in range(len(items)):  # prerequisites inherit the urgency of whatever waits for them
        for item in items:
            for dep in item.get("depends_on", []):
                if dep in by_id:
                    effective[dep] = min(effective[dep], effective[item["id"]])
    done, ordered, remaining = set(), [], dict(by_id)
    while remaining:
        ready = [i for i in remaining if all(d in done or d not in by_id for d in remaining[i].get("depends_on", []))]
        cycle = not ready
        chosen = min(ready or remaining, key=lambda i: effective[i])
        item = remaining.pop(chosen)
        done.add(chosen)
        tier = keys[chosen][0]
        reasons = [TIER_REASON[tier]]
        if item["superseded"]:
            reasons.append("source: " + ", ".join(str(s) for s in item["superseded"]))
        if item["due"]:
            reasons.append(f"due {item['due']}")
        if item.get("depends_on"):
            reasons.append("after " + ", ".join(item["depends_on"]))
        if effective[chosen] < keys[chosen]:
            reasons.append("raised because more urgent work waits for it")
        if cycle:
            reasons.append("dependency cycle: listed without its prerequisites")
        ordered.append({**item, "rank": len(ordered) + 1, "tier": tier, "reason": "; ".join(reasons)})
    return ordered


def prioritise(state: SandboxState, actor: permissions.ActorProfile, now: str = "") -> list:
    """The ordered pending work this actor may see."""
    visible = permissions.filter_accessible(
        actor, open_items(state), lambda i: permissions.Record(org=state.org, matter=i["matter"],
                                                              visibility=i["visibility"]))
    return order(visible, now or state.clock)
