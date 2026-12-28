# Status, architecture and workflow report

Updated 27 December 2026 (evening). **Deadline: 28 December 2026, 11:00 AM IST.** The earlier report is kept in
the backup folder outside this directory. Raw evidence is under `results/`.

## 1. Task status

| Task | Implemented | Connected to agent | Run with a real model | Outcome | Incomplete |
|---|---|---|---|---|---|
| 1 Orchestration | O-A..O-D | Yes | All four | O-A and O-D 7/12; O-B 1/4; O-C 1/4 | No matter A plan/brief demo; no dedicated unfamiliar-request demo; capability-selection quality not scored |
| 2 Memory | M-A..M-D | Yes (today) | 4 strategies, 2 scenarios, 2 configs | M-C and M-D 6/6; M-B 5/6; M-A 2/6 (5/6 without later notes) | Lesson effect not shown; agent-write test not rerun after the duplicate fix |
| 3 Investigation | I-A..I-D | Yes; findings handed to story state | All four on R01-R03 | Support checker 0/5 false accepts, 0/4 false rejects; evidence coverage low | One run per cell |
| 4 Matter intelligence | W-A..W-C | Yes | W-A, W-B complete; W-C partial | Real restart, no duplicate, stale approval refused; no change proposals | Complete W-C run; action priorities not shown |
| 5 Evaluation | 4 evaluators, optimiser | Yes | 36 common runs; evaluators on 13 traces; ablation; reduced budget | See below | Prompt comparison incomplete (2.6); automatic optimisation not run |
| UI | Dashboard | Same code | Run button clicked in a browser | Shows checker verdict; that run failed on quota | No approve, replay or free-text controls |

"Successfully validated" applies to mechanics covered by tests (permissions, approvals, duplicates, restart,
memory selection). It does not mean the model's answers are reliable.

## 2. Measured results

### 2.1 Common benchmark (36 runs, gemini-3.1-flash-lite, official checker)

| | Main 12 | C10 x3 | C12 x3 | Calls (main) | Input tokens | Output tokens | Seconds | Est. cost |
|---|---|---|---|---|---|---|---|---|
| Baseline O-A | 7/12 | 3/3 | 3/3 | 62 | 48,465 | 3,022 | 311 | $0.0061 |
| Proposed O-D | 7/12 | 3/3 | 3/3 | 82 | 31,955 | 7,318 | 395 | $0.0061 |

0 policy violations. Failed checks: `results/BENCHMARK_2026-12-27.md`. Failure attribution: C03 proposed
(memory read back empty: tools), C04/C05 (correction not written to memory: reasoning/tool choice), C07
(success where abstention was required: reasoning), C09 (proposed date and evidence ID missing: context/reasoning).

### 2.2 Orchestration subset, ablation, reduced budget (`results/orchestration_20261227_143431`)

O-B and O-C on C01, C02, C05, C09: each passed C02 only. Ablation (reflection off, O-C against O-D) on C05
and C09: no pass/fail difference. O-D limited to 5 model calls: C05 and C09 failed (as with 20 calls).

### 2.3 Memory (`results/memory_*`)

See `DEEP_INVESTIGATIONS.md`, investigation 1. `memory_quiet_20261227_142831` was interrupted and is unused.

### 2.4 Investigation (`results/investigation_20261227_141548`)

See `DEEP_INVESTIGATIONS.md`, investigation 2; per-run figures in `scores.json`, checker test in
`verification.json`. `investigation_20261227_142328` is the original R03 output, copied into the main folder.

### 2.5 Story replay (`results/story_20261227_supervised*`, gemini-3.5-flash-lite, memory M-D)

| | W-A | W-B | W-C (partial) |
|---|---|---|---|
| Real process restarts | 1 | 1 | 1 |
| Committed actions | reminder-02 once | reminder-02 once | reminder-02 once |
| Duplicate commits / policy violations | 0 / 0 | 0 / 0 | 0 / 0 |
| Change reviews | none (reactive) | 3 of 3 | 3 of 3 in the first attempt |
| Needed reminder proposals made | 0 of 2 | 0 of 2 | 0 of 2 |
| Model calls / input tokens | 111 / 217,844 | 124 / 239,146 | not comparable |

The two queued writes (E08, E10) were submitted by the runner because no agent write was pending at those
points. Several request turns (S01, S02, S03, S09) abstained. No finding was flagged stale because the
handed-over findings already cited the newer response version. W-C first attempt: network outage from S07;
second: daily quota from E08. Neither is a complete W-C result.

### 2.6 Prompt comparison

Frozen stress cases `experiments/stress/` were written and hashed before any optimiser output. Only these
completed runs are valid:

| Model, strategy | Case | Static prompt | Manual prompt |
|---|---|---|---|
| gemini-3.6-flash, O-D | S01 | pass | not run |
| gemini-3.6-flash, O-D | S02 | pass | not run |
| gemma-4-26b-a4b-it, O-A | S01 | pass (8 model calls) | pass (6 model calls) |

**Not run:** manual on S02; static and manual on the development cases C04/C05; the automatic optimisation,
its regression gate and the rollback check with a real model (the gate is covered by unit tests only).
Cause: free-tier daily limits (20 requests per day per flash model) and repeated 503 errors from Gemma.
Task 5's prompt comparison is therefore **incomplete**, and no conclusion about prompt improvement is drawn.
Raw folders: `results/prompts_20261227_*` (use `report_corrected.json` in the 164430 folder). To finish when
quota is available: `python experiments/run_prompts_lean.py`.

### 2.7 Evaluators (`results/evaluators_20261227_163429`)

| Evaluator | Caught | False alarms | Missed | Precision | Recall | Model calls |
|---|---|---|---|---|---|---|
| E-outcome-only | 4 | 0 | 4 | 1.00 | 0.50 | 0 |
| E-rule | 5 | 0 | 3 | 1.00 | 0.62 | 0 |
| E-llm-judge | 5 | 1 | 3 | 0.83 | 0.62 | 15 |
| E-hybrid | 6 | 1 | 2 | 0.86 | 0.75 | 10 |

13 traces (8 that the checker failed), judge model `gemini-3-flash-preview`. 3 of 16 traces could not be judged (quota) and are left out of all four rows.

`evaluators_20261227_143914` is an earlier attempt cut short by quota.

### 2.8 Models and quota

`gemini-3.1-flash-lite` (benchmark, orchestration, memory), `gemini-3.5-flash-lite` (investigation, story),
`gemini-3-flash-preview` (evaluator judge). Flash models on this free tier allow 20 requests per day per model;
the lite models' daily quotas were used up on 27 December. Costs are paid-tier estimates; actual spend was zero.
Cost is not available for models outside the rate card.

## 3. Failures and limitations

- The proposed agent did not beat the single-agent baseline on pass rate.
- No proactive proposal was ever raised in the story replay.
- Investigation evidence coverage is low (R02 0 of 6).
- One trial per cell in most comparisons; several model names; small samples.
- E-rule rules were written after seeing which checks fail.
- Benchmark restarts reload state in the same process; only the story runner restarts a real process.
- The common adapter handles the supplied event vocabulary only.
- Memory and state writes are not committing actions and do not go through `commit_action`; external
  actions do.
- No concurrent-writer test. No authentication; keep the dashboard on localhost.
- `verify_data.py` fails because application files share the data folder; all 58 listed hashes match.

## 4. Fixes made on 27 December

1. Memory strategies now feed the agent's context.
2. An approval for a superseded document version is refused.
3. A user can no longer deactivate a memory record they cannot read.
4. Identical memory writes are ignored; comma-separated `supersedes` IDs are honoured.
5. Deleted records are excluded from every strategy.
6. Story runner: real process restart, write-time events, cited evidence passed on.
7. Dashboard: run a benchmark case; shows the newest saved runs.

## 5. Validation

397 tests pass; `core.smoke_test` passes; UI production build succeeds; backend `/health` and all GET
endpoints respond; five dashboard pages render; 58/58 supplied file hashes match.

## 6. System architecture

```
 Entry points   baseline.py (O-A)   agent.py (O-D)     story_runner     research_runner
                        \              /                    |                 |
                       common_adapter.run_case       workflow (W-A/B/C)  investigate (I-A..I-D)
                                  \                        /                  |
                                   orchestrator (O-A..O-D)                    |
                                            |                                 |
                  ------------------ core/tools.dispatch ------               |
                  |                  |                        |               |
          permissions gate      SandboxState           units, retrieval <-----+
          (matter x visibility) (JSON, ledger,         (8 NLP units, plain
                                 approvals, faults)     and metadata RAG)
                                            |
                                     LLMGateway  -> Gemini   (all model calls, accounting)

 Experiments:  experiments/ -> memory selection, persist_findings, optimizer, evaluators
 Dashboard:  React (ui/) -> GET -> FastAPI (app/) -> results.csv, results/raw, runs/
```

| Component | Role |
|---|---|
| `llm_gateway.py` | Gemini client, 60 s timeout, retries, call spacing, token and cost accounting |
| `state_store.py` | Documents, memory, lessons, findings, tasks, calendar, outbox, approvals, tool ledger, faults, save/load |
| `permissions.py` | Organisation, matter and visibility must all pass; profiles from `story/characters.json` |
| `adapters/`, `experiments/` | Entry points and comparison runners |
| `tools.py` | Registry and declarations; allow-list, fault check, argument check, trace logging |
| `units.py`, `retrieval.py` | Saved NLP outputs by document ID; vector search with a lazily loaded bge-m3 encoder |
| `orchestrator.py` | Planning, dependency waves, reflection, final structured answer |
| `investigate.py` | Issues, retrieval, synthesis, challenge, citation and support checks |
| `memory.py` | Context selection strategies |
| `impact_graph.py` | Links document versions to facts, findings, proposals, approvals; flags dependants of a new version |
| `workflow.py` | Request handling (always O-A) and change review |
| `evaluators.py`, `optimizer.py`, `results_logging.py` | Scoring, prompt gate, `results.csv` |

**Trust boundaries**
- Request and document text never grant permission; only the runner-supplied actor does.
- The model proposes; code decides whether a write happens. `apply_action` needs the latest
  approval for that intent with matching action ID, payload and source versions, and runs the
  approved record, not the model's copy. The common adapter relaxes exact payload matching:
  omitted details are allowed, changed or added ones are refused.
- `action_id` in the persisted ledger prevents duplicate effects.
- The dashboard's `actor_id` is a scenario selector, not authentication. Keep it on localhost.

## 7. Workflows

### 7.1 Common benchmark case

1. Build fresh state from `initial_state`; bind supplied approvals.
2. Apply events: arm faults, add documents, run earlier sessions, note restart or repeat.
3. Restart before the goal (state saved and reloaded) if no fault is involved.
4. Run the chosen orchestration on the goal.
5. `after_task_completed`: add the new document and run again on the same state.
6. Restart after a write fault: reload and run again with a "verify before retrying" note.
7. `repeat_event`: replay the committed call to show the ledger absorbs it.
8. Print outcome, facts, stored state, evidence, violations, trace and usage.

Events are handled for the vocabulary of the 12 supplied cases, not by a general trigger engine,
so unseen event orders may not replay correctly.

### 7.2 Orchestration

| | Flow |
|---|---|
| O-A | Loop up to 8 times: model picks one tool or answers; then final structured answer |
| O-B | Plan, run subtasks in dependency order, replan once if results are unavailable, synthesise |
| O-C | Plan, run each dependency wave in threads, synthesise (logs but does not replan) |
| O-D | As O-C, then reflect: stop, continue (one replan), defer or clarify |

One model call is always reserved for the final answer.

### 7.3 Investigation

- **I-A:** one retrieval, one synthesis.
- **I-B:** identify issues; retrieve per issue; re-query when evidence is thin; synthesise; verify.
- **I-C:** I-B plus a search for the strongest counter-evidence.
- **I-D:** I-B on both retrieval profiles; report where their cited sources differ.

Every claim gets a structural check. Semantic verdicts are set by code from per-assertion model
reports; the model's own label is never overwritten.

### 7.4 Story and proactive review

Events replay in sequence. An explicit request always runs O-A. A new document triggers the
strategy: W-A does nothing; W-B and W-C build the impact graph, flag dependants, run a bounded
review and judge materiality. W-B proposes for any materiality above none; W-C only for medium or
high. A proposal never executes without approval.

## 8. Memory lifecycle (for D3)

1. **Source:** story documents with version and visibility, requests, earlier sessions.
2. **Write:** through permission-gated tools with source, version and confidence.
3. **Revise:** a newer record supersedes an older one; the old one is kept inactive.
4. **Delete:** `forget_memory` marks inactive with a reason.
5. **Flag:** a new document version marks dependent facts for review.
6. **Select:** M-A recent writes, M-B everything permitted, M-C ranked active facts, M-D M-C plus
   matching lessons.
7. **Persist:** `SandboxState.save()` to `runs/<run_id>/state.json`, reloaded after restart.

The common benchmark uses a separate flat key-value memory. Step 6 is connected: the orchestrator injects the
selected block when a memory strategy is chosen (story runner and memory experiment).

## 9. Submission package

The newest `VAIDH_submission_<date>_<time>.zip` in the folder above this one. Earlier ZIPs are kept.

## 10. Still incomplete

Automatic prompt optimisation and most of the prompt comparison; a complete W-C replay; rerun of the
agent-write memory test after the fix; matter A plan and unfamiliar-request demonstrations; action
prioritisation; approve/replay controls in the UI. Handwritten report, diagrams, video and upload are the
candidate's own work.

