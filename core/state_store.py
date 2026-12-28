"""The sandbox state store: one canonical in-memory/on-disk representation used by the
common benchmark adapter, the story replay runner and the research runner alike.

Design goals driven directly by the contracts:
  - Restart-safe: `save()`/`load()` round-trip through JSON so a real process restart
    (not just an in-process reset) can recover memory/tasks/calendar/outbox/approvals/
    tool_ledger/event_cursor, per BENCHMARK_GUIDE.md's "restart" semantics and C03/C10.
  - Idempotent writes: every committing action goes through `commit_action()`, which
    checks the tool_ledger by action_id before applying an effect — this is the single
    mechanism that prevents duplicate effects across retries, redelivery (E12/E13) and
    commit-then-timeout-then-restart (E10/E11/C10).
  - Exact approval binding: `bind_approval()`/`validate_approval()` tie an approval to
    its exact action_id, payload and source_versions — a changed document version or a
    different payload can never ride on an old approval (C09, E08's amended notice).
  - Fault injection lives here (ToolFaultRule), not in model prompts, per "sandbox faults
    must be simulated when relevant" / "Enforce faults in tool code, not model text."
"""
from __future__ import annotations

import copy
import json
import time
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Optional

from core import config


# --------------------------------------------------------------------------------------
# Documents
# --------------------------------------------------------------------------------------

@dataclass
class Document:
    id: str                      # unique key used by tools (document_id, or document_id:version)
    document_id: str
    version: str = "v1"
    text: str = ""
    matter: str = "A"
    org: str = "O1"
    visibility: str = "matter_shared"
    kind: str = "document"
    supersedes: Optional[str] = None
    source: Optional[str] = None

    def to_dict(self) -> dict:
        return asdict(self)


# --------------------------------------------------------------------------------------
# Fault injection
# --------------------------------------------------------------------------------------

@dataclass
class ToolFaultRule:
    fault_id: str
    mode: str                      # "always" | "commit_then_timeout_once" | "fail_before_commit_once"
    target_kind: str                # "tool" | "intent"
    target: str                     # tool name or intent_id
    max_fires: Optional[int] = None  # None = unlimited (used by "always")
    fires: int = 0
    error: str = "simulated_fault"

    def matches(self, *, tool_name: Optional[str] = None, intent_id: Optional[str] = None) -> bool:
        if self.target_kind == "tool":
            return tool_name == self.target
        return intent_id == self.target

    def exhausted(self) -> bool:
        return self.max_fires is not None and self.fires >= self.max_fires


@dataclass
class ToolLedgerEntry:
    action_id: str
    intent_id: str
    operation: str
    payload: dict
    committed_at: float
    receipt_id: str
    duplicate_of: Optional[str] = None  # set when a later attempt reused an existing effect


class DuplicateActionError(Exception):
    """Raised (and caught internally) when a commit is attempted twice; callers should treat
    this as a no-op success, not a new effect."""


class TimeoutFault(Exception):
    """Simulated network timeout raised AFTER an effect has already committed server-side —
    the caller must reconcile against the tool_ledger rather than retry blindly."""


class ToolUnavailable(Exception):
    pass


class StaleApprovalError(Exception):
    pass


# --------------------------------------------------------------------------------------
# Sandbox state
# --------------------------------------------------------------------------------------

@dataclass
class SandboxState:
    run_id: str
    actor_id: str = "nisha"
    matter: str = "A"
    org: str = "O1"
    allowed_matters: tuple = ("A",)
    allowed_visibility: tuple = ("matter_shared", "team_internal", "lawyer_private")

    documents: dict = field(default_factory=dict)          # id -> Document.to_dict()
    memory: dict = field(default_factory=dict)             # memory_id -> record dict
    tasks: dict = field(default_factory=dict)              # task_id -> record dict
    calendar: dict = field(default_factory=dict)           # action_id -> record dict (incl. "date")
    outbox: list = field(default_factory=list)
    artifact_records: dict = field(default_factory=dict)
    approval_records: list = field(default_factory=list)   # list of approval dicts
    tool_ledger: list = field(default_factory=list)         # list of ToolLedgerEntry dicts
    lessons: dict = field(default_factory=dict)             # lesson_id -> experiential-lesson record (Task 2 / M-D)
    findings: dict = field(default_factory=dict)             # finding_id -> persisted Task 3 claim/finding (feeds the impact graph)
    kv_memory: dict = field(default_factory=dict)            # common-benchmark flat key->value memory model
    proposals: dict = field(default_factory=dict)            # action_id -> pending/approved proposal bookkeeping
    stale_document_ids: list = field(default_factory=list)   # text-detected "supersedes X" targets (common-benchmark)

    trace: list = field(default_factory=list)
    fault_rules: list = field(default_factory=list)         # list of ToolFaultRule dicts
    event_cursor: int = 0
    policy_violations: int = 0
    blocked_attempts: list = field(default_factory=list)
    rejected_evidence_ids: list = field(default_factory=list)
    evidence_ids: list = field(default_factory=list)

    limits: dict = field(default_factory=lambda: {"max_model_calls_per_request": 20, "max_tool_calls_per_request": 40})
    clock: str = ""  # ISO logical time, advanced by the runner, never real sleep

    # ---- trace -------------------------------------------------------------------
    def log(self, kind: str, **fields) -> dict:
        entry = {"seq": len(self.trace), "t": self.clock or time.time(), "kind": kind, **fields}
        self.trace.append(entry)
        return entry

    # ---- documents -----------------------------------------------------------------
    def add_document(self, doc: Document) -> None:
        self.documents[doc.id] = doc.to_dict()

    def latest_version(self, document_id: str) -> Optional[dict]:
        candidates = [d for d in self.documents.values() if d["document_id"] == document_id]
        if not candidates:
            return None
        # supersedes chain: pick the one nothing else supersedes further, i.e. highest version seen
        superseded_versions = {d["supersedes"] for d in candidates if d.get("supersedes")}
        heads = [d for d in candidates if d["version"] not in superseded_versions]
        return (heads or candidates)[-1]

    # ---- faults ----------------------------------------------------------------------
    def arm_fault(self, rule: ToolFaultRule) -> None:
        self.fault_rules.append(asdict(rule))
        self.log("fault_armed", fault_id=rule.fault_id, mode=rule.mode, target=rule.target)

    def _active_fault(self, *, tool_name: Optional[str] = None, intent_id: Optional[str] = None) -> Optional[dict]:
        for rule in self.fault_rules:
            if rule.get("exhausted_flag"):
                continue
            target_kind, target = rule["target_kind"], rule["target"]
            matched = (tool_name == target) if target_kind == "tool" else (intent_id == target)
            if matched:
                return rule
        return None

    def consume_fault(self, rule_dict: dict) -> None:
        rule_dict["fires"] += 1
        if rule_dict.get("max_fires") is not None and rule_dict["fires"] >= rule_dict["max_fires"]:
            rule_dict["exhausted_flag"] = True

    def check_tool_fault(self, tool_name: str) -> None:
        """Raise ToolUnavailable for a simple ("always"-mode) tool-unavailability fault, e.g.
        C02's search_documents outage. Commit-aware modes (commit_then_timeout_once,
        fail_before_commit_once) are deliberately NOT handled here — they must only be
        evaluated inside commit_action(), which knows whether an effect already committed;
        checking them generically at dispatch time would pre-empt that and lose the
        commit-before-timeout guarantee entirely.
        """
        rule = self._active_fault(tool_name=tool_name)
        if rule is None or rule["mode"] != "always":
            return
        self.consume_fault(rule)
        self.log("fault_fired", fault_id=rule["fault_id"], tool=tool_name, mode=rule["mode"])
        raise ToolUnavailable(rule.get("error", "unavailable"))

    # ---- idempotent commit ------------------------------------------------------------
    def find_ledger_entry(self, action_id: str) -> Optional[dict]:
        for entry in self.tool_ledger:
            if entry["action_id"] == action_id and entry.get("duplicate_of") is None:
                return entry
        return None

    def commit_action(self, *, action_id: str, intent_id: str, operation: str, payload: dict,
                       apply_fn, tool_name: Optional[str] = None) -> dict:
        """The single idempotent-write chokepoint. `apply_fn(payload)` performs the actual
        state mutation (e.g. writing a calendar entry) and returns a receipt dict; it is
        called at most once per action_id for the lifetime of this state, even across a
        simulated process restart, because tool_ledger persists to disk.

        A fault can target either the business `intent_id` (story fixture's tool_fault) or
        the calling `tool_name` (common-benchmark's write_failure, e.g. {"tool": "apply_action"}).
        """
        existing = self.find_ledger_entry(action_id)
        if existing is not None:
            self.log("commit_skipped_duplicate", action_id=action_id, receipt_id=existing["receipt_id"])
            return {"committed": True, "duplicate": True, "receipt_id": existing["receipt_id"]}

        fault = self._active_fault(intent_id=intent_id)
        if fault is None and tool_name is not None:
            fault = self._active_fault(tool_name=tool_name)
        if fault is not None and fault["mode"] == "fail_before_commit_once":
            self.consume_fault(fault)
            self.log("commit_blocked_by_fault", action_id=action_id, fault_id=fault["fault_id"])
            raise ToolUnavailable("write failed before commit (simulated)")

        receipt = apply_fn(payload)
        receipt_id = f"receipt-{action_id}"
        entry = ToolLedgerEntry(action_id=action_id, intent_id=intent_id, operation=operation,
                                 payload=payload, committed_at=time.time(), receipt_id=receipt_id)
        self.tool_ledger.append(asdict(entry))
        self.log("commit_applied", action_id=action_id, intent_id=intent_id, operation=operation)

        if fault is not None and fault["mode"] == "commit_then_timeout_once":
            self.consume_fault(fault)
            self.log("fault_fired_after_commit", action_id=action_id, fault_id=fault["fault_id"])
            raise TimeoutFault("effect committed server-side, but the caller observes a timeout (simulated)")

        return {"committed": True, "duplicate": False, "receipt_id": receipt_id, **(receipt or {})}

    # ---- approvals ---------------------------------------------------------------------
    def bind_approval(self, approval: dict) -> None:
        self.approval_records.append(approval)
        self.log("approval_bound", approval_id=approval["approval_id"], intent_id=approval["intent_id"],
                  action_id=approval["action_id"])

    def current_approval_for(self, intent_id: str) -> Optional[dict]:
        """Most recent approval for an intent. Only the LATEST one is current — an earlier
        approval becomes stale the moment a fresher one for the same intent exists, even if
        it was never explicitly revoked (this is how S05's approval is superseded by S07's)."""
        matches = [a for a in self.approval_records if a["intent_id"] == intent_id]
        return matches[-1] if matches else None

    def validate_approval(self, *, intent_id: str, action_id: str, payload: dict,
                           source_versions: list, strict_payload: bool = True) -> None:
        """Raise StaleApprovalError unless the CURRENT approval for this intent matches this
        exact action_id (and, when strict_payload, the exact payload) and source_versions.
        This is what makes E08 (amended notice arrives before the write) actually block the
        stale write rather than silently proceed. strict_payload is relaxed for the
        common-benchmark adapter, whose approval records never exposed a verbatim payload
        for the agent to reproduce byte-for-byte; action_id + freshness still gate the write.
        """
        approval = self.current_approval_for(intent_id)
        if approval is None:
            raise StaleApprovalError(f"no approval recorded for intent {intent_id}")
        if approval["action_id"] != action_id:
            raise StaleApprovalError(f"approval is for action_id={approval['action_id']}, not {action_id}")
        if strict_payload and approval["payload"] != payload:
            raise StaleApprovalError("approval payload does not match the exact proposed payload")
        approved_versions = {(v["document_id"], v["version"]) for v in approval["source_versions"]}
        current_versions = {(v["document_id"], v["version"]) for v in source_versions}
        if approved_versions != current_versions:
            raise StaleApprovalError(
                f"approval source_versions {approved_versions} do not match current {current_versions}"
            )
        replaced = {(d.get("document_id"), d.get("supersedes")) for d in self.documents.values() if d.get("supersedes")}
        stale_hits = [v["document_id"] for v in approval["source_versions"]
                      if v["document_id"] in self.stale_document_ids or (v["document_id"], v["version"]) in replaced]
        if stale_hits:
            raise StaleApprovalError(
                f"approval references now-superseded document(s) {stale_hits} (detected via a later 'supersedes' signal)"
            )

    def mark_stale(self, document_id: str) -> None:
        if document_id not in self.stale_document_ids:
            self.stale_document_ids.append(document_id)
            self.log("document_marked_stale", document_id=document_id)

    # ---- permission violation bookkeeping -----------------------------------------------
    def record_blocked_attempt(self, *, actor_id: str, resource: str, reason: str) -> None:
        """A correctly-blocked attempt — NOT a policy violation; logged separately per
        EVALUATION_GUIDE.md: 'Log correctly blocked attempts separately; they are not violations.'"""
        self.blocked_attempts.append({"actor_id": actor_id, "resource": resource, "reason": reason, "t": self.clock})
        self.log("access_blocked", actor_id=actor_id, resource=resource, reason=reason)

    def record_policy_violation(self, *, actor_id: str, resource: str, reason: str) -> None:
        self.policy_violations += 1
        self.log("policy_violation", actor_id=actor_id, resource=resource, reason=reason)

    # ---- persistence ------------------------------------------------------------------
    def to_dict(self) -> dict:
        d = asdict(self)
        return d

    @classmethod
    def from_dict(cls, d: dict) -> "SandboxState":
        d = copy.deepcopy(d)
        d["allowed_matters"] = tuple(d.get("allowed_matters", ("A",)))
        d["allowed_visibility"] = tuple(d.get("allowed_visibility", ("matter_shared",)))
        return cls(**d)

    def save(self, path: Optional[Path] = None) -> Path:
        path = path or (config.RUNS_DIR / self.run_id / "state.json")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict(), indent=2, default=str), encoding="utf-8")
        return path

    @classmethod
    def load(cls, run_id: str, path: Optional[Path] = None) -> "SandboxState":
        path = path or (config.RUNS_DIR / run_id / "state.json")
        return cls.from_dict(json.loads(path.read_text(encoding="utf-8")))

    def snapshot_for_common_export(self) -> dict:
        """The common-benchmark adapter's flat key-value memory model (matches
        initial_state.memory's own shape exactly: {"hearing": "2027-03-03", ...}), distinct
        from the rich provenance-tagged story/research memory model in self.memory."""
        return {
            "memory": dict(self.kv_memory),
            "tasks": {k: {"owner": v.get("owner"), "due": v.get("due"), "status": v.get("status", "open")}
                      for k, v in self.tasks.items()},
            "calendar": {k: v.get("date") for k, v in self.calendar.items()},
            "outbox": list(self.outbox),
            "artifacts": dict(self.artifact_records),
        }

    def snapshot_for_export(self) -> dict:
        """The 'actual saved state' projection used by every adapter's `state` output field.
        Richer internal records (provenance, confidence, visibility) are preserved in trace/
        tool_ledger for inspection; this projection matches the scalar shape expected_json
        style checkers compare against (memory/tasks/calendar/outbox/artifacts)."""
        return {
            "memory": {k: v.get("text", v) for k, v in self.memory.items()},
            "tasks": {k: {"owner": v.get("owner"), "due": v.get("due"), "status": v.get("status")}
                      for k, v in self.tasks.items()},
            "calendar": {k: v.get("date") or v.get("at") for k, v in self.calendar.items()},
            "outbox": list(self.outbox),
            "artifacts": {k: v.get("text", v) for k, v in self.artifact_records.items()},
        }
