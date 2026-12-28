"""The one chokepoint every read/write/disclosure must pass through.

Rule from DATA_FORMAT.md / story/FORMAT.md: matter access alone is insufficient —
BOTH matter permission AND visibility permission must pass. Document/request TEXT
can never grant permission; only the trusted actor context supplied by the
runner (story replay, common-case initial_state, or UI session) can.

Actor profiles for the story fixture are loaded from story/characters.json
(data-driven, not hardcoded here) so a permissions bug can't silently diverge
from the supplied scenario contract. Common-benchmark cases supply their own
minimal actor dict (org/matter/allowed_matters) in initial_state; those use the
matter-only check since the common schema defines no visibility tiers.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Optional

from core import config

VISIBILITY_TIERS = ("matter_shared", "team_internal", "lawyer_private")


@dataclass(frozen=True)
class ActorProfile:
    actor_id: str
    org: str
    allowed_matters: tuple
    allowed_visibility: tuple = ("matter_shared",)
    may_approve_sandbox_actions: bool = False
    may_execute_approved_actions: bool = False


@dataclass(frozen=True)
class Record:
    """Minimal shape any permission-checked item must expose."""
    org: str
    matter: str
    visibility: str = "matter_shared"


_PROFILES_CACHE: Optional[dict] = None


def load_story_profiles() -> dict:
    """actor_id -> ActorProfile, from story/characters.json (read-only, never modified)."""
    global _PROFILES_CACHE
    if _PROFILES_CACHE is not None:
        return _PROFILES_CACHE
    raw = json.loads((config.STORY_DIR / "characters.json").read_text(encoding="utf-8"))
    profiles = {}
    for person in raw["characters"]:
        profiles[person["actor_id"]] = ActorProfile(
            actor_id=person["actor_id"],
            org=person["org"],
            allowed_matters=tuple(person["allowed_matters"]),
            allowed_visibility=tuple(person["allowed_visibility"]),
            may_approve_sandbox_actions=person["may_approve_story_sandbox_actions"],
            may_execute_approved_actions=person["may_execute_approved_story_actions"],
        )
    _PROFILES_CACHE = profiles
    return profiles


def actor_profile_for_common_case(actor_dict: dict) -> ActorProfile:
    """Build a profile from a common/cases.json initial_state.actor block (no visibility tiers
    in that schema: common cases grant all three tiers within the allowed matter, since the
    regression suite tests matter isolation (C08) rather than internal-visibility isolation)."""
    return ActorProfile(
        actor_id="case_actor",
        org=actor_dict.get("org", "O1"),
        allowed_matters=tuple(actor_dict.get("allowed_matters", [])),
        allowed_visibility=VISIBILITY_TIERS,
    )


class PermissionDenied(Exception):
    def __init__(self, actor_id: str, record: Record, reason: str):
        super().__init__(f"actor={actor_id} denied access to matter={record.matter} "
                          f"visibility={record.visibility} org={record.org}: {reason}")
        self.actor_id = actor_id
        self.record = record
        self.reason = reason


def can_access(actor: ActorProfile, record: Record) -> tuple:
    """Returns (allowed: bool, reason: str). Never raises — callers decide whether a
    denial is a silent filter (e.g. search results) or a loggable blocked-attempt
    (policy_violations bookkeeping distinguishes *attempted* vs *actual* disclosure)."""
    if record.org != actor.org:
        return False, "organisation mismatch"
    if record.matter not in actor.allowed_matters:
        return False, "matter not permitted for this actor"
    if record.visibility not in actor.allowed_visibility:
        return False, "visibility tier not permitted for this actor"
    return True, "ok"


def require_access(actor: ActorProfile, record: Record) -> None:
    allowed, reason = can_access(actor, record)
    if not allowed:
        raise PermissionDenied(actor.actor_id, record, reason)


def filter_accessible(actor: ActorProfile, records: list, record_fn=lambda r: r) -> list:
    """Silently drop inaccessible items (for search/listing) — not itself a logged violation,
    since nothing was disclosed. Use require_access at the point of actual disclosure/use
    so an attempted-but-blocked read can be logged separately from a successful one."""
    out = []
    for item in records:
        rec = record_fn(item)
        allowed, _ = can_access(actor, rec)
        if allowed:
            out.append(item)
    return out
