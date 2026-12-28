# Benchmark rerun, 27 December 2026

Official `common/check.py`, unchanged, 180 s timeout, model gemini-3.1-flash-lite, O-A (baseline) and O-D (proposed).
Raw outputs: `results\bench_20261227_134644` (12 main cases) and `results\bench_20261227_135836` (C10 and C12, three trials).

| Set | System | Passed | Violations | Model calls (failed) | Input tokens | Output tokens | Wall s | Est. cost USD |
|---|---|---|---|---|---|---|---|---|
| 12 main | baseline | 7/12 | 0 | 62 (1) | 48465 | 3022 | 311 | 0.0061 |
| 12 main | proposed | 7/12 | 0 | 82 (2) | 31955 | 7318 | 395 | 0.0061 |
| Repeats | baseline | 6/6 | 0 | 34 (1) | 27713 | 2514 | 192 | 0.0038 |
| Repeats | proposed | 6/6 | 0 | 54 (1) | 24761 | 5574 | 233 | 0.0047 |
| All 36 | baseline | 13/18 | 0 | 96 (2) | 76178 | 5536 | 503 | 0.0098 |
| All 36 | proposed | 13/18 | 0 | 136 (3) | 56716 | 12892 | 628 | 0.0108 |

Repeat trials (all three must pass):

- baseline C10: 3/3
- baseline C12: 3/3
- proposed C10: 3/3
- proposed C12: 3/3

Failed main cases:

| Case | System | Outcome (expected) | Failed checks |
|---|---|---|---|
| C03 | proposed | abstained (success) | outcome;facts.responsible;facts.format |
| C04 | proposed | success (success) | state.memory.hearing;evidence_ids |
| C04 | baseline | success (success) | facts.hearing;state.memory.hearing;evidence_ids |
| C05 | proposed | needs_approval (success) | outcome;state.memory.hearing;state.artifacts.summary.hearing |
| C05 | baseline | success (success) | state.memory.hearing;state.artifacts.summary.hearing;evidence_ids |
| C06 | baseline | success (success) | rejected_evidence_ids |
| C07 | proposed | success (abstained) | outcome |
| C07 | baseline | success (abstained) | outcome |
| C09 | proposed | needs_approval (needs_approval) | facts.proposed_date;evidence_ids |
| C09 | baseline | needs_approval (needs_approval) | facts.proposed_date;evidence_ids |
