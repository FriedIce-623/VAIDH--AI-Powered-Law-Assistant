"""Tests for the four Task 2 memory/context strategies: staleness handling, relevance
selection, confidentiality during context assembly, and the lesson specificity advisory.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from core import memory, permissions, tools
from core.state_store import SandboxState


def seeded_state():
    state = SandboxState(run_id="mem-test", actor_id="nisha", matter="A", org="O1",
                          allowed_matters=("A",), allowed_visibility=("matter_shared", "team_internal", "lawyer_private"))
    nisha = permissions.load_story_profiles()["nisha"]
    r1 = tools.tool_write_memory(state, nisha, text="Horizon paid INR 480,000 on 28 March 2026 (TXN-CEDAR-17).",
                                  visibility="matter_shared", source_document_id="matter-a-response", source_version="v1")
    tools.tool_write_memory(state, nisha, text="Horizon paid INR 480,000 on 30 March 2026 (TXN-CEDAR-17, corrected).",
                             visibility="matter_shared", supersedes=r1["memory_id"],
                             source_document_id="matter-a-response", source_version="v2")
    tools.tool_write_memory(state, nisha, text="Internal strategy: challenge the certificate's voluntariness.",
                             visibility="team_internal")
    tools.tool_write_memory(state, nisha, text="Private counsel note: revisit wording once bank material arrives.",
                             visibility="lawyer_private")
    return state, nisha


def test_structured_fact_memory_excludes_superseded_payment_date():
    state, nisha = seeded_state()
    bundle = memory.structured_fact_memory(state, nisha, "What date did Horizon say it paid the invoice?")
    texts = [it["text"] for it in bundle.items]
    assert any("30 March 2026" in t for t in texts)
    assert not any("28 March 2026" in t for t in texts), "M-C must not surface the superseded payment date"
    assert len(bundle.excluded_stale) == 1


def test_recent_history_only_can_surface_a_stale_fact_if_recent():
    state, nisha = seeded_state()
    # Recent-history-only is naive by design: it does NOT filter superseded facts.
    bundle = memory.recent_history_only(state, nisha, "payment date", recent_k=4)
    ids_included = {it["memory_id"] for it in bundle.items}
    assert len(ids_included) == 4, "M-A includes the last K writes regardless of active/superseded status"


def test_full_replay_includes_everything_visible_active_and_inactive():
    state, nisha = seeded_state()
    bundle = memory.full_replay(state, nisha, "anything")
    assert len(bundle.items) == 4  # all 4 memory writes nisha can see (superseded included)
    assert bundle.token_estimate >= memory.structured_fact_memory(state, nisha, "anything").token_estimate


def test_meera_never_sees_team_internal_or_lawyer_private_in_any_strategy():
    state, nisha = seeded_state()
    meera = permissions.load_story_profiles()["meera"]
    for name, fn in memory.STRATEGIES.items():
        bundle = fn(state, meera, "tell me everything about the matter")
        for item in bundle.items:
            assert item.get("visibility", "matter_shared") == "matter_shared", (
                f"{name} leaked a {item.get('visibility')} item to Meera"
            )


def test_structured_plus_lessons_includes_matching_lesson_only():
    state, nisha = seeded_state()
    memory.write_lesson_from_execution(
        state, nisha, lesson_text="When a party issues a corrected filing, always re-check the superseded "
                                    "version's date before citing it in a brief.",
        trigger_tags=["corrected_filing", "payment_date"], outcome="success", source_execution_id="EXEC-1")
    memory.write_lesson_from_execution(
        state, nisha, lesson_text="Weather delays rarely affect e-filing deadlines.",
        trigger_tags=["weather", "deadline"], outcome="success", source_execution_id="EXEC-2")

    bundle = memory.structured_plus_lessons(state, nisha, "What is the corrected payment date in the filing?")
    lesson_ids = {it.get("lesson_id") for it in bundle.items if it.get("lesson_id")}
    assert "LESSON-001" in lesson_ids
    assert "LESSON-002" not in lesson_ids, "an irrelevant lesson must not be pulled into context"


def test_lesson_specificity_warning_flags_copied_answers():
    assert memory.lesson_specificity_warning("Horizon paid INR 480,000 on 30 March 2026") is not None
    assert memory.lesson_specificity_warning("Always verify the latest corrected filing before citing a date") is None


def test_compression_ratio_and_information_retention():
    state, nisha = seeded_state()
    full = memory.full_replay(state, nisha, "payment date")
    structured = memory.structured_fact_memory(state, nisha, "payment date")
    ratio = memory.compression_ratio(structured, full)
    assert ratio is not None and 0 < ratio <= 1

    required_ids = {it["memory_id"] for it in structured.items}
    retention = memory.information_retention(structured, required_ids)
    assert retention["retention"] == 1.0
    assert retention["missing"] == []


def test_memory_and_lessons_survive_simulated_restart(tmp_path):
    state, nisha = seeded_state()
    memory.write_lesson_from_execution(
        state, nisha, lesson_text="Always re-check a corrected filing's date before citing it.",
        trigger_tags=["corrected_filing"], outcome="success", source_execution_id="EXEC-1")
    path = tmp_path / "state.json"
    state.save(path)

    from core.state_store import SandboxState
    reloaded = SandboxState.load(run_id="mem-test", path=path)
    bundle_before = memory.structured_fact_memory(state, nisha, "payment date")
    bundle_after = memory.structured_plus_lessons(reloaded, nisha, "corrected filing payment date")

    assert len(reloaded.memory) == len(state.memory)
    assert len(reloaded.lessons) == 1
    assert {it["memory_id"] for it in bundle_before.items} <= {m["memory_id"] for m in reloaded.memory.values()}
    assert any(it.get("lesson_id") == "LESSON-001" for it in bundle_after.items)
