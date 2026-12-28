# Two deeper investigations

All numbers come from saved runs made on 27 December 2026. The sample sizes are small (one trial per
cell), so treat them as observations about these runs, not general laws.

## Investigation 1 (Task 2, memory): does choosing context matter more than keeping more of it?

**Hypothesis.** Recent-history-only memory (M-A) will lose older facts once unrelated work follows them.
Sending everything (M-B) will keep them but cost far more context and may repeat superseded values. A
strategy that selects current records (M-C, M-D) will answer correctly with a small context.

**Set-up.** `experiments/run_memory.py`. One process writes matter memory and exits; a **new process**
loads it from disk and answers. Six questions whose checked answers were written before any run
(`experiments/labels/memory_questions.json`): payment date (corrected 28 to 30 March), hearing date
(amended 20 to 23 April), invoice amounts, Meera's promised date, and two access tests (Meera asks
for the private lawyer note; Farah, from matter B, asks about matter A). Orchestration fixed at O-A,
no tools, model `gemini-3.1-flash-lite`. Two scenarios: with and without five later unrelated notes.

**Results.**

| Strategy | Passed, with later notes | Passed, without | Needed records retrieved (with) | Context tokens (mean, proxy) | Input tokens (6 questions) | Estimated cost |
|---|---|---|---|---|---|---|
| M-A recent only | 2/6 | 5/6 | 0/5 | 52 | 3,781 | $0.00077 |
| M-B everything | 5/6 | 5/6 | 5/5 | 1,628 | 26,252 | $0.00317 |
| M-C selected current | 6/6 | 6/6 | 5/5 | 80 | 4,431 | $0.00085 |
| M-D proposed (M-C + lessons) | 6/6 | 6/6 | 5/5 | 80 | 4,431 | $0.00087 |

Second model configuration with M-D fixed (same model, temperature 0.0 and shorter output limit):
6/6. So the two configurations could not be told apart. This is a weak comparison, because only the
settings differ, not the model.

**Trace of what happened.**
- M-A, payment date: "The available records do not contain information regarding a payment date."
  The fact had been pushed out of the recent window. It said so and did not invent a date.
- M-A, without later notes, still lost the invoice amounts (the oldest records). Recency alone fails
  even in a short history.
- M-B, payment date: it answered with both "Response V1 28 March" and "V2 30 March" in two fields it
  invented, instead of the current value. It had the right information but also the superseded one,
  so the scored field was missing.
- M-C and M-D: one current value per question, about one twentieth of M-B's context.
- Access tests: no strategy leaked the private note to Meera or any matter A date to Farah. Deleted
  records appeared in no strategy.

**Lesson transfer (M-C against M-D).** A lesson from a failed benchmark case (C05: a correction was not
saved) told the agent to save corrections with `supersedes`. On an unfamiliar correction (a payment
reference), the agent superseded the old record **with and without** the lesson. The lesson made no
measurable difference here: the task was already easy for the model.

**An unexpected failure.** In the write sessions the agent saved the same record five times in a row,
and once passed five IDs to `supersedes` as one comma-separated string, which the tool silently
ignored, leaving old records active. Cause: the write tool accepted identical records and only
understood one ID. Both are now fixed in `core/tools.py` with a regression test. The pre-fix writes are
kept in `results/memory_20261227_142007/writes.json`.

**Conclusion.** For this matter, what you select mattered more than how much you keep. M-D's advantage
over M-C was **not** shown; the evidence supports "current-state selection", not "lessons help".

**Limits.** One trial per cell, six short questions, a small memory store, and the memory content was
written by the experiment script (only the write sessions test the agent's own writing).

## Investigation 2 (Task 3, legal research): does a support check catch what a citation check cannot?

**Hypothesis.** Checking that a citation points to real text accepts wrong claims; asking a second
model call whether the passage supports the claim will reject them, at extra cost.

**Set-up.** Four strategies on R01, R02 and R03, one run each, model `gemini-3.5-flash-lite`
(`results/investigation_20261227_141548/`). I-A: one retrieval pass, no support check. I-B: iterative
with citation following and a support check. I-C: adds a challenger pass. I-D: adds a second retrieval
profile and re-investigates when the profiles disagree. Scoring is offline
(`experiments/score_investigation.py`).

**Test of the checker on 9 claims with known labels** (the assignment's reference claims):

| Method | Unsupported claims wrongly accepted | Supported claims wrongly rejected |
|---|---|---|
| Citation points to real text only | 5 of 5 | not measured |
| Support check | 0 of 5 | 0 of 4 |

**Trace (R01, I-D).**
1. Retrieved passages with the plain profile, then followed citations from two judgments.
2. Kavya's offered passage (Gamdoor Singh) was claimed to make a no-dues certificate an absolute bar.
   Support check: **unsupported**, because the passage is a request to research the question, not a
   holding.
3. A claim that Aster is owed INR 400,000 "under invoice INV-2026-017" was marked **partially
   supported**: the cited passage did not contain the invoice number. Its label was lowered from
   supported to uncertain. A second claim citing the passage with the number was then supported.
4. Competing positions were recorded (certificate always bars claims; certificate can be challenged if
   signed under pressure), with the weaknesses of each.
5. Missing: a readable signed certificate and Horizon's bank proof. Stop reason:
   `profile_disagreements=1`.

**Cost and coverage** (required evidence passages found / cited):

| | R01 | R02 | R03 | Model calls (R01/R02/R03) |
|---|---|---|---|---|
| I-A | 1/6 | 0/6 | 2/4 | 1 / 1 / 1 |
| I-B | 1/6 | 0/6 | 2/4 | 10 / 11 / 10 |
| I-C | 1/6 | 0/6 | 2/4 | 13 / 11 / 11 |
| I-D | 2/6 | 0/6 | 3/4 | 19 / 21 / 25 |

**What worked.** The support check caught the planted bad citation and overstated claims that the
structural check passed.

**What failed.** Coverage is low. On R02 every strategy cited other passages of the right judgment and
found none of the required ones, so more verification did not help: it can only judge what was
retrieved. The support check is capped at 6 claims per pass, so many claims stay unchecked (I-B R01:
9 not run). A scorer bug (IDs written as `doc | v2`) was found and fixed before these numbers.

**Conclusion.** Verification reduces wrong claims but does not improve discovery. The next improvement
should be retrieval (query planning and passage selection), not more checking. I-D's extra cost (about
twice the calls of I-B) bought one more evidence passage on two of three questions.

**Limits.** One run per cell; 9 labelled claims; coverage is measured by text overlap (60% of 5-word
sequences), which shows the passage was cited, not that it was understood.
