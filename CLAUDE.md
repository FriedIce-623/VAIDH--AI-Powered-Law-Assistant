# CLAUDE.md

Guidance for Claude Code in this repository. Full status, requirement-by-requirement gaps and
architecture detail are in `STATUS_REPORT.md`.

## Project

VAIDH Legal Copilot: an agentic legal-matter assistant for the IIT Kanpur assignment in
`Agentic_AI_Assignment.pdf`. One engine serves five tasks; each required comparison is a
configuration switch. **Deadline: 28 December 2026, 11:00 AM IST.**

The supplied data pack and the application code share this folder.

## Layout

| Path                                                                 | Content                                                                                            |
| -------------------------------------------------------------------- | -------------------------------------------------------------------------------------------------- |
| `core/`                                                              | Engine: LLM gateway, state store, permissions, tools, retrieval, strategies, evaluators, optimiser |
| `adapters/`                                                          | Runners: common benchmark, story replay, research questions, Task 5 experiments                    |
| `baseline.py`, `agent.py`                                            | Benchmark entry points (O-A, O-D)                                                                  |
| `app/`, `ui/`                                                        | Read-only FastAPI + React dashboard over saved results                                             |
| `tests/`                                                             | pytest suite (397 passing on 2026-12-27, no API key needed)                                        |
| `results/`, `runs/`                                                  | Raw evidence and state. **Gitignored**                                                             |
| `annotations/ documents/ rag/ story/ research/ common/ units/ docs/` | Supplied data and guides (also holds our `docs/SUPPORT_CHECKER_ISSUES.md`)                         |

Strategy codes: orchestration `O-A..O-D`, memory `M-A..M-D`, investigation `I-A..I-D`,
workflow `W-A..W-C`, evaluators `E-outcome-only, E-rule, E-llm-judge, E-hybrid`.

## Commands (run from this folder)

```sh
pip install -r requirements.txt -r requirements-app.txt   # also needs pytest, httpx
python -m pytest tests -q
python -m core.smoke_test
python -m uvicorn app.main:app --port 8000                 # then: cd ui && npm run dev

# Need GEMINI_API_KEY in .env
python run_benchmark.py                                    # 12 cases, both systems, new results/bench_* folder
python run_benchmark.py --only C10 C12 --repeat 3
python demo_case.py C10                                    # one case, readable output
python adapters/research_runner.py                         # all R01-R03 x I-A..I-D
python adapters/story_runner.py --strategy W-C             # W-A, W-B, W-C
python adapters/run_task5_experiments.py --full36 | --ablation | --reduced-budget
```

## Rules

- **Evaluator-only:** `common/expected.json`, `research/reference_evidence.json`. Never let their
  content reach `core/`, agent prompts, memory or the optimiser. Offline scoring only.
- Do not read or use `validation/support_checker_v1/SEALED_labels_claude.jsonl` when changing the
  support checker. `manifest.json` there records hashes of `core/investigate.py`,
  `config.py` and `llm_gateway.py`; editing them breaks that record.
- Do not modify supplied data files (`file_manifest.json` hashes).
- All model calls go through `core/llm_gateway.py`; all tool calls through `core/tools.dispatch`;
  all committing writes through `SandboxState.commit_action`; all access checks through
  `core/permissions.py`.
- Never add fixture IDs or expected answers to agent code.
- **Preserve evidence before rerunning.** `research_runner.py` overwrites
  `results/raw/research/*.json`; `results.csv` is appended to. Copy first and label reruns post-fix.
- Run benchmarks with `run_benchmark.py`, which wraps the official checker and never reuses a folder.
- An agent's `outcome` is self-reported. Pass/fail comes only from `common/check.py`.
- Never state a result that was not measured. `FakeLLMGateway` is for tests only.

## Known traps

- `verify_data.py` fails with "Missing or unexpected files" because application files were added to
  the data folder. All 58 listed file hashes still match.
- Free tier: calls are spaced 4.2 s apart and capped per day per model (500/day seen for
  `gemini-3.5-flash-lite`). The 36-run matrix on 2026-12-27 used 232 calls and about 19 minutes; results in `results/BENCHMARK_2026-12-27.md`.
- Lite models reject `thinking_config`. Gemini fills only declared schema fields.
- Flash models allow 20 requests/day each on this free tier; lite models ~500/day.
- `common/check.py` hides agent stderr: a quota crash looks like a failure. Treat a run with no model calls as not run.
- The repository has no commits yet.
