# VAIDH Legal Copilot

An agentic assistant for legal matters, built for the Agentic AI Developer Assignment (Exploration Lab,
IIT Kanpur) on the supplied `VAIDH_Agentic_AI_Data_230` data pack. It plans work on a matter, remembers what it
is told, investigates legal questions with cited evidence, reacts to new documents, and only acts after an
exact, current approval. The model is Gemini, used through the API; nothing was trained.

`README.md` in this folder describes the **data pack** and is unchanged. This file describes the application.
No supplied data file has been modified.

## Contents

[Quick start](#quick-start) · [The five tasks](#the-five-tasks) · [Architecture](#architecture) ·
[Safety rules](#safety-rules) · [Dashboard](#dashboard) · [Experiments](#running-experiments) ·
[Results](#measured-results) · [Testing](#testing) · [Limitations](#known-limitations) · [Credits](#credits)

Other documents: `STATUS_REPORT.md` (status), `FINAL_SUBMISSION_GUIDE.md` (submission checklist and demo
script), `DEEP_INVESTIGATIONS.md` (two deeper studies).

## Quick start

Python 3.10 and Node 22. Run everything from this folder.

```sh
pip install -r requirements.txt -r requirements-app.txt
pip install pytest httpx                 # for the tests
cp .env.example .env                     # then add GEMINI_API_KEY (never commit or share .env)

python -m core.smoke_test                # no key needed
python -m pytest tests -q                # no key needed
python demo_case.py C10                  # one case with a readable trace (needs a key)
```

`sentence-transformers` downloads the `BAAI/bge-m3` model the first time a passage query is encoded.

## The five tasks

One shared engine serves all five. Each comparison the assignment asks for is a configuration switch.

| Task | What it does | Strategies compared | Code |
|---|---|---|---|
| 1. Orchestration | Plans and carries out a request with tools | O-A single agent, O-B sequential planner, O-C parallel planner, O-D adaptive with reflection | `core/orchestrator.py` |
| 2. Memory | Keeps facts and lessons across sessions | M-A recent history, M-B full replay, M-C structured facts, M-D facts and lessons | `core/memory.py` |
| 3. Investigation | Answers legal questions with checked citations | I-A single-pass RAG, I-B issue-driven, I-C adversarial challenger, I-D two-profile ensemble | `core/investigate.py` |
| 4. Workflow | Reacts to new documents and orders pending work | W-A reactive, W-B proactive, W-C adaptive by materiality | `core/workflow.py`, `core/priority.py` |
| 5. Evaluation | Judges runs and improves prompts | E-outcome-only, E-rule, E-llm-judge, E-hybrid; static, manual and optimised prompts | `core/evaluators.py`, `core/optimizer.py` |

The common benchmark compares a baseline (`baseline.py`, O-A) with the proposed agent (`agent.py`, O-D) on
the 12 supplied cases, scored only by `common/check.py`.

## Architecture

```
 baseline.py / agent.py      story_runner        research_runner        Dashboard (ui/ + app/)
           |                      |                     |                       |
     common_adapter        workflow (W-A/B/C)   investigate (I-A..I-D)    saved results, one-case
            \                 |    priority             |               runs, interactive workspace
             -------- orchestrator (O-A..O-D) + memory (M-A..M-D) -------------/
                                       |
                         tools.dispatch  (every tool call)
                  /                    |                          \
          permissions          state_store.SandboxState      units, retrieval
     (matter x visibility)   documents, memory, approvals,   8 NLP outputs, plain
                             ledger, faults, save/load       and metadata RAG
                                       |
                          llm_gateway -> Gemini  (every model call, with accounting)
```

| Path | Content |
|---|---|
| `core/llm_gateway.py` | Gemini client, timeout, retries, call spacing, token and cost accounting |
| `core/state_store.py` | Sandbox state, approval validation, idempotent tool ledger, fault injection |
| `core/permissions.py` | The single access check, driven by `story/characters.json` |
| `core/tools.py` | Tool registry and dispatcher |
| `core/units.py`, `core/retrieval.py` | The supplied NLP outputs and both retrieval profiles |
| `core/impact_graph.py` | What a new document version affects (facts, findings, proposals, approvals) |
| `adapters/` | Benchmark adapter, story replay (with a real process restart), research runner |
| `experiments/` | Experiment runners, offline scorers and their labels |
| `app/`, `ui/` | FastAPI backend and React dashboard |
| `tests/` | Test suite |
| `results/`, `runs/` | Saved evidence and state (not in git) |

### How a change is handled

1. A new document version arrives. The impact graph marks what depends on the older version as stale.
2. W-A does nothing until asked. W-B and W-C review the change, seeing the team's earlier instructions and
   existing approvals; W-C proposes an action only for medium or high materiality.
3. A proposal only asks for approval. Older or outdated proposals are retired.
4. The approver approves an exact payload tied to exact source versions.
5. Execution checks the approval again, refuses it if a source was replaced, and writes once.

### Priority order

Pending work is ordered without a model call, so the order is repeatable and each item states its reason:
superseded source, then overdue, due within 3 days, within 14 days, needing a re-check, later or undated. Ties
go to the earlier due time, then approved actions, proposals, tasks, re-checks. A prerequisite is always listed
before the work that waits for it.

## Safety rules

- Every tool call passes through `tools.dispatch`; every access check through `permissions.py`.
- External actions are committed only through `SandboxState.commit_action`, so a repeat does not write twice.
- An action needs a current approval for the exact payload and source versions.
- `common/expected.json` and `research/reference_evidence.json` are for offline scoring only. They never enter
  prompts, tools, memory or the optimiser.
- An agent's `outcome` is self-reported. Pass or fail comes only from the official checker.
- The dashboard has no login: the user selector is a scenario role. Keep the server on localhost.

## Dashboard

```sh
python -m uvicorn app.main:app --port 8000      # terminal 1
cd ui && npm install && npm run dev             # terminal 2, then open http://127.0.0.1:5173
```

| Page | Shows or does |
|---|---|
| Orchestration | Saved runs and strategy comparison; run one benchmark case live |
| Memory | Comparison results and the records the selected user may see |
| Investigation | Questions, claims and citation labels |
| Matter Intelligence | Interactive workspace, Matter A demonstration, story replay results |
| Evaluation | Evaluator comparison |

In the **interactive workspace** you can apply the story events one at a time, propose a hearing reminder,
approve or cancel it, execute it and see the priority order. It uses its own checkpoint under
`runs/ui-session/`, so saved evidence is not touched. Replay works without a model; tick the box to let the
model handle requests and change reviews.

## Running experiments

These need `GEMINI_API_KEY`. Free-tier keys have daily per-model limits, and a full story replay uses more
than a hundred calls.

```sh
python run_benchmark.py                              # 12 cases, baseline and proposed
python run_benchmark.py --only C10 C12 --repeat 3
python experiments/run_matter_a.py                   # Task 1 demonstration on Matter A
python experiments/score_orchestration.py results/matter_a_<ts>
python experiments/run_orchestration.py              # O-B, O-C, ablation, reduced budget
python experiments/run_memory.py [--no-noise]        # M-A..M-D, two model configurations
python experiments/run_memory_writes.py              # live agent memory writes
python experiments/run_investigation.py --questions R01 R02 R03
python experiments/score_investigation.py results/investigation_<ts> [--verify]
python adapters/story_runner.py --strategy W-C --memory M-D
python experiments/summarise_story.py results/story_<ts>
python experiments/run_evaluators.py                 # will not overwrite the saved comparison
python experiments/run_prompts_lean.py               # prompt comparison, optimiser, rollback
node experiments/browser_test.js <msedge.exe> <profile-dir> <ui-url> <screenshot-dir>
```

The older `adapters/research_runner.py` and `run_task5_experiments.py` overwrite earlier output, so copy
results first if you use them.

## Measured results

From runs on 27 December 2026. These are small samples, mostly one trial per cell. **They predate the 28
December changes to change reviews**; new Matter A, story, memory-write, evaluator and prompt runs are queued
and are not reported here yet.

| Experiment | Result | Evidence folder in `results/` |
|---|---|---|
| Benchmark (`gemini-3.1-flash-lite`) | Baseline 7/12, proposed 7/12; both 3/3 on C10 and C12; no policy violations. Proposed used 82 calls against 62 | `bench_20261227_134644`, `..._135836` |
| Orchestration | O-B and O-C passed only C02 of C01, C02, C05, C09 | `orchestration_20261227_143431` |
| Memory, noisy history | M-A 2/6, M-B 5/6, M-C 6/6, M-D 6/6 | `memory_20261227_142007` |
| Investigation | Checker: 0/5 false accepts, 0/4 false rejects. Coverage of expected evidence is low (R02 0 of 6) | `investigation_20261227_141548` |
| Story replay | W-A and W-B completed with a real restart and no duplicate writes; neither raised the 2 needed reminder proposals. W-C did not finish | `story_20261227_supervised*` |
| Evaluators (13 of 16 traces) | Failures caught, of 8: outcome-only 4, rule 5, LLM judge 5, hybrid 6. Judge and hybrid each had 1 false alarm | `evaluators_20261227_163429` |
| Prompts | Too few valid runs to compare; no improvement is claimed | `prompts_20261227_*` |

## Testing

```sh
python -m pytest tests -q              # 410 passing on 28 December 2026
python experiments/verify_supplied.py  # the supplied verifier, run on the supplied files only
cd ui && npm run build
```

Tests use `core/fake_llm.FakeLLMGateway`, a scripted stand-in that no experiment uses. They check the harness
(permissions, approvals, repeated writes, persistence, priority order, evaluators, optimiser gate), not model
quality. A browser script checked the approve, execute and replay controls (11 of 11 checks).

`python verify_data.py` stops with "Missing or unexpected files" because the application lives in the data
folder. `verify_supplied.py` runs the same unchanged script on a copy of the 58 supplied files, in Python's
UTF-8 mode, and all its checks pass.

## Known limitations

- The proposed agent did not beat the single-agent baseline on pass rate.
- Investigation evidence coverage is low.
- Most comparisons have one trial per cell and use more than one model name across experiments.
- E-rule's rules were written after seeing which checks fail.
- The benchmark adapter's "restart" reloads state in the same process; only the story runner restarts a real one.
- The benchmark adapter handles the event types of the 12 supplied cases, not arbitrary ones.
- No authentication and no concurrent-writer test.

## Credits

**Supplied by the assignment:** court texts, the eight NLP outputs, both embedding sets, the story, research
questions, common cases and checker.
**Libraries:** google-genai, sentence-transformers (BAAI/bge-m3), numpy, python-dotenv, FastAPI, uvicorn,
React, Vite, pytest, httpx.
**Own work, built with AI assistance from Claude Code and ChatGPT:** the engine, adapters, experiment runners,
tests, dashboard and documentation. Much of the code was written by the AI tools under my direction.
