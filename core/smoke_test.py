"""Day-1 smoke test: validates units.py + retrieval.py + permissions.py against the real
dataset, with NO LLM calls (so it runs before an API key exists). Run:
    python -m core.smoke_test
"""
from __future__ import annotations

from core import units, retrieval, permissions


def main():
    judgments = units.load_judgments()
    assert len(judgments) == 230
    sample_id = next(iter(judgments))
    print(f"[units] {len(judgments)} judgments loaded. Sample: {sample_id}")

    for unit_id in units.UNIT_NAMES:
        result = units.get_unit(unit_id, sample_id)
        assert result["available"], result
    print(f"[units] all 8 units independently resolved for {sample_id}")

    missing = units.get_unit("metadata", "sc-does-not-exist")
    assert missing["available"] is False
    print("[units] unavailable document correctly reported, not invented")

    text_result = units.read_judgment_text(sample_id, 0, 40)
    print(f"[units] judgment text span: {text_result['text']!r}")

    query_text, query_vec = retrieval.load_example_query(0)
    print(f"[retrieval] example query: {query_text!r}")
    for profile in ("plain", "metadata"):
        hits = retrieval.search(query_vec, profile=profile, top_k=3)
        assert len(hits) == 3
        top = hits[0]
        print(f"[retrieval:{profile}] top hit doc={top['document_id']} score={top['score']:.4f}")
        print(f"    {top['text'][:120]}...")

    profiles = permissions.load_story_profiles()
    assert set(profiles) == {"nisha", "arjun", "meera", "kavya", "dev", "farah"}
    meera = profiles["meera"]
    allowed, _ = permissions.can_access(
        meera, permissions.Record(org="O1", matter="A", visibility="team_internal"))
    assert allowed is False, "Meera must NOT reach team_internal records"
    allowed, _ = permissions.can_access(
        meera, permissions.Record(org="O1", matter="A", visibility="matter_shared"))
    assert allowed is True
    farah = profiles["farah"]
    allowed, _ = permissions.can_access(
        farah, permissions.Record(org="O1", matter="A", visibility="matter_shared"))
    assert allowed is False, "Farah must NOT reach matter A at all"
    print("[permissions] Meera/Farah confidentiality boundaries hold")

    print("\nSMOKE TEST PASSED — core substrate is sound. No LLM/API key required for this test.")


if __name__ == "__main__":
    main()
