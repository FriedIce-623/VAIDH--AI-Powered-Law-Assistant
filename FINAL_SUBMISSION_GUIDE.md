# Final submission guide

Deadline: **28 December 2026, 11:00 AM IST**, through the Agentic AI submission form. Aim to submit by
9:00 AM.

This guide gives outlines and facts. **Write the report in your own words.** Read
`DEEP_INVESTIGATIONS.md` and open the files you quote, so you can explain them if asked.

## 0. Words you need

| Word | Meaning |
|---|---|
| Model | Gemini, used through its API. Nothing was trained. |
| Tool | A function the model may ask to run (read a document, save a memory, prepare or apply an action). |
| Orchestration | Who decides the steps: one loop, or a plan with steps in order or in parallel. |
| Context | The text sent to the model in one call. |
| Ledger | A list of writes already done, so the same action is never done twice. |
| Approval binding | A write happens only if it matches the exact approved action and source version. |
| Checker | `common/check.py`, the supplied script that decides pass or fail. The agent's own "success" is not used. |

## 1. Q1 to Q10: answer outlines

### Q1. Why this orchestration and resource-selection design? (use D1, D2)
- One engine, four switches: O-A single loop (baseline), O-B plan then run in order, O-C plan then run
  independent steps in parallel, O-D parallel plus a reflection step that can stop, continue, defer or clarify.
- Measured, 12 common cases: O-A and O-D both passed **7/12**, and 3/3 on C10 and C12 repeats. O-D used
  fewer input tokens (31,955 v 48,465) but more model calls (82 v 62), more output tokens and more time
  (395 s v 311 s). Cost was about equal (about $0.006).
- Subset C01, C02, C05, C09: O-B passed 1/4, O-C 1/4.
- Ablation (reflection removed, O-C against O-D): C05 failed both ways, C09 failed both ways, so no
  difference in pass rate was shown.
- Say honestly: a single agent is enough for short requests. Planning helps when parts are independent
  (C01: parallel waves of 2). Parallel speed-up was hidden because calls are spaced 4.2 s apart for the free tier.

### Q2. Discovering capabilities, revising dependencies, stopping or asking
- The agent sees only the tools allowed for that request. The planner picks a tool per step. A tool
  outside the list is recorded as a planning error, not run.
- Replanning: C01 made 3 plans because a new document arrived; the final answer used the newer hearing
  date (17 January, not 10) and passed.
- Stop/continue: C01 reflection said "continue" to read a second document, then "stop".
- Defer: C05 deferred because it believed an approval was needed for an ordinary memory update. **Failed.**
- Clarify: C03 asked for clarification although the information had been saved earlier. **Failed**
  (memory was stored but read back as empty).
- C07: should have abstained on an unconfirmed date but reported success. **Failed.**
- Not shown: a dedicated unfamiliar-request demonstration on the matter A records.

### Q3. Retain, compress, retrieve, revise, forget
- Records carry source, version, visibility. A correction supersedes the old record (kept, inactive).
  Deletion marks it with a reason; deleted records appear in no strategy.
- Results with later unrelated notes (6 questions): M-A 2/6, M-B 5/6, M-C 6/6, M-D 6/6. Context tokens
  about 52, 1,628, 80, 80. Without later notes: M-A 5/6, M-B 5/6, M-C 6/6, M-D 6/6.
- Information loss: M-A forgot older facts, including invoice amounts.
- Stale knowledge: M-B returned both the old (28 March) and new (30 March) payment dates.
- Confidentiality: Meera never got the private note; Farah got nothing about matter A.
- Limit: compression was measured by token count and by whether the needed record survived, on a small store.

### Q4. A useful lesson
- Source: benchmark case C05 failed because a correction was not saved.
- Lesson: save corrections with `supersedes`. Stored with trigger words and outcome "failure".
- Transfer test on a different request (a payment reference): the agent superseded correctly **with and
  without** the lesson. So the lesson showed **no measurable benefit**. Say this plainly.
- Pollution control: lessons are retrieved only when trigger words match; lessons containing specific
  amounts or dates get a warning.
- Unsuccessful behaviour found: the agent saved one record five times. Fixed in the write tool.

### Q5. Investigation: issues, authorities, competing views
- I-B splits the question into issues, retrieves per issue, follows citations; I-C searches for counter-evidence;
  I-D compares two retrieval profiles.
- Competing positions on R01: "a no-dues certificate always bars further claims" against "it can be
  challenged if signed under pressure".
- Contradiction: Kavya's offered Gamdoor passage was marked **unsupported**: it is a request to research
  the question, not a rule.
- Unanswered: a readable signed certificate; Horizon's bank proof; any protest sent at the time.
- Weakness to admit: on R02 no strategy found any of the 6 required passages.

### Q6. When were more retrieval or reasoning worthwhile?
- Checker test on 9 labelled claims: citation-exists check accepted 5/5 unsupported claims; support check
  accepted 0/5 and rejected 0/4 supported.
- R01 calls: I-A 1, I-B 10, I-C 13, I-D 19. Required passages: 1, 1, 1, 2 of 6. More reasoning gave little
  more evidence; better retrieval is what is needed.
- Stopping: each strategy stops after its bounded passes; I-D re-investigates when the two profiles disagree.
- Verification limit: at most 6 claims are support-checked per pass; the rest are marked not checked.

### Q7. Reactive, proactive, adaptive
- W-A acts only on requests. W-B reviews every change. W-C reviews every change and proposes only on
  medium or high materiality.
- Useful: on the amended court notice, W-B judged materiality **high** and named the approval that became
  invalid.
- Missed: **neither W-B nor W-C proposed the two needed reminders** (0 of 2). So action recall was 0, and
  precision is undefined because nothing was proposed.
- Unnecessary: none proposed, but reviewing cost extra calls (W-A 111, W-B 124 model calls).
- W-C caveat: its replay was cut twice (network, then quota). Its change reviews from the first run are
  usable; its later request turns are not. It is **not** a complete result.
- Owners, priorities and dependencies are handled by the approval records and impact graph; a priority
  ordering of upcoming work was **not** demonstrated.

### Q8. Changes of information, permission or approval; interruption
- Real process restart in all replays (the worker exits and a new process loads saved state).
- Stale approval: the old reminder (notice v1) was rejected after v2 arrived. Only `hearing-reminder-02`
  was committed, once, in W-A and W-B.
- Commit-then-timeout: the write was saved, the caller saw a timeout; the retry did not duplicate it.
- Policy violations: 0.
- Bugs found and fixed today: a stale approval could still be executed; a researcher could deactivate
  Nisha's private memory by "superseding" it.
- Guarantee limits: protection is by action ID and a single process writing at a time; no concurrent
  writers were tested. In the replays the runner itself submitted the two queued writes at E08 and E10.

### Q9. Failure attribution and prompt change
- Attribution (from the 36 benchmark runs): C03 tools (memory read back empty); C04/C05 reasoning or tool
  choice (correction not saved); C07 reasoning (should abstain); C09 context (date and evidence ID missing).
- Designed: a manual addendum, and an optimiser that proposes a change, tests it on development cases and
  rejects it if any regression case gets worse.
- Measured: **only** S01 static against manual on one model (both passed; 8 against 6 calls) and static on
  S01/S02 on another (both passed).
- **Not run with a real model:** automatic optimisation, rollback, development-case before/after. Write that
  plainly, with the reason (free-tier limits). Do not claim the prompt improved anything.
- You may describe how the gate works, and say it is tested only with a fake model.

### Q10. Which results could mislead a reviewer?
- "Success" is self-reported: the agent reported success on cases the checker failed (C04, C07).
- Equal 7/12 hides different failures (O-A failed C06; O-D failed C03).
- Evaluators, on the same frozen traces:

| Evaluator | Caught | False alarms | Missed | Precision | Recall | Model calls |
|---|---|---|---|---|---|---|
| E-outcome-only | 4 | 0 | 4 | 1.00 | 0.50 | 0 |
| E-rule | 5 | 0 | 3 | 1.00 | 0.62 | 0 |
| E-llm-judge | 5 | 1 | 3 | 0.83 | 0.62 | 15 |
| E-hybrid | 6 | 1 | 2 | 0.86 | 0.75 | 10 |

13 traces (8 that the checker failed), judge model `gemini-3-flash-preview`. 3 of 16 traces could not be judged (quota) and are left out of all four rows.

- The same person wrote the E-rule rules after seeing which checks fail, which favours E-rule.
- One trial per cell in most comparisons; three model names were used because of daily quotas, so numbers
  across different experiments are not comparable.
- Unit tests use a fake model, so they say nothing about answer quality. An early real run passed 1 of 12.
- Reduced budget (5 model calls instead of 20): C05 and C09 failed, as they also did with the full budget.

## 2. D1: draw this (implemented system)

Draw five rows, top to bottom, with arrows downwards. Add a dashed line around the trust boundary.

1. **Users:** Nisha, Arjun, Meera, Kavya, Dev, Farah. **UI:** React dashboard. **CLI:** `agent.py`,
   `baseline.py`, story runner, experiment runners.
2. **Strategies:** Orchestrator O-A..O-D, Workflow W-A..W-C, Investigation I-A..I-D, Memory selection
   M-A..M-D (feeds context into the orchestrator).
3. **Tool dispatcher** (one box, every tool call passes through it), with **Permission check** (matter and
   visibility) beside it.
4. **Sandbox state** (documents, memory, lessons, findings, tasks, calendar, approvals, ledger) saved as
   JSON; and **Read-only resources** (8 NLP units, two retrieval indexes, court texts).
5. **LLM gateway** to the Gemini API (all model calls, token and cost counts), drawn outside the boundary.

Label on the boundary: "the model proposes; code decides whether a write happens". Show evaluator files
(`expected.json`, reference evidence) in a separate box connected **only** to the offline checker and scorers.

## 3. D2: alternative architecture (DESIGN ONLY, not built)

Title it "Alternative: event-driven team of specialist agents (not implemented)".
- An **event queue** receives documents and messages.
- A **router** sends each to a specialist: Research agent, Memory curator agent, Workflow agent.
- A **reviewer agent** checks every proposed write before the human approves it.
- A shared **knowledge graph** replaces the JSON records.

Trade-offs to write: possible gains are clearer roles, independent review and reacting to every event.
Costs are many more model calls (difficult on a free tier), harder debugging, agents disagreeing or
repeating work, and more places for permission mistakes. Why not chosen: your measured result that the
simpler agent already matched the more complex one on pass rate.

## 4. D3: memory lifecycle (as built)

Draw as a loop:
1. **Sources:** story documents (version, visibility), requests, earlier runs.
2. **Write** (tool, permission checked): text, source, version, confidence. Identical records are ignored.
3. **Revise:** new record *supersedes* old; old stays, inactive. Needs access to the old record.
4. **Delete:** *forget* marks it with a reason; it never appears again.
5. **Flag:** a new document version marks dependent items stale (tested by unit tests).
6. **Access filter:** matter and visibility, before anything is selected.
7. **Select:** M-A recent; M-B everything; M-C ranked current facts; M-D M-C plus matching lessons.
8. **Inject** the selected block into the model prompt (connected today).
9. **Persist** to `state.json`; a **new process** loads it (arrow back to step 6).

Note beside it: the common benchmark uses a separate simple key-value memory, not this one.

## 5. Two deeper investigations

Use `DEEP_INVESTIGATIONS.md`: (1) memory selection (Task 2), (2) verification in legal research (Task 3).
For each, write hypothesis, set-up, result table, one trace, what failed, conclusion, limits.

## 6. Demo video (3 to 5 minutes)

Before recording: dashboard open on http://127.0.0.1:5173, terminal in the project folder, `.env` never on
screen. Use saved results. Do not press "Run" or start a live agent while recording: free quota for the default model is used up until after the deadline.

| Time | Show | Say (in your words) |
|---|---|---|
| 0:00 | You | A legal matter assistant for a fictional payment dispute. Uses Gemini by API; I trained nothing. I built it with AI assistance from Claude Code and ChatGPT. |
| 0:25 | D1 drawing | One engine; all tools pass one permission check; the model proposes and code decides writes. |
| 1:00 | Dashboard, Investigation, R01, I-D | Show claims with cited passages and support verdicts. The unsupported Gamdoor claim. |
| 1:40 | Switch user to Meera | Internal research is withheld. |
| 1:55 | Memory page | M-A lost older facts (2/6); selected current facts 6/6 with far less context. |
| 2:20 | Matter Intelligence page | Replays with a real restart: one reminder, stale approval refused. But no proactive proposal. |
| 2:45 | Terminal | `python demo_case.py --show results/bench_20261227_134644/proposed_C10_t1.json`, pointing at the duplicate being skipped. Say it is a saved run. |
| 3:20 | Evaluation page | Baseline and proposed 7/12 with the official checker. |
| 3:45 | You | Limits: no gain over baseline on pass rate, no proactive proposals, low retrieval coverage, one trial. Learned: passing tests with a fake model did not mean the agent worked. |

## 7. Upload checklist

- [ ] ZIP (newest `VAIDH_submission_*.zip` beside the project folder): open it once and check that `core/`, `results/` and the reports are inside and `.env` is not.
- [ ] Demo video, 3 to 5 minutes, your face and voice, link viewable by others (test in a private window).
- [ ] Handwritten report: Q1 to Q10, D1, D2, D3, findings, unsuccessful approaches, as **one scanned PDF**.
- [ ] Submit all three in the form before 11:00 AM; keep the confirmation.
