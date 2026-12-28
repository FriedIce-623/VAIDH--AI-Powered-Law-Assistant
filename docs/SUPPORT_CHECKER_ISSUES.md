# Support-checker weaknesses seen in the R03, I-B run

Status: found on 25 December 2026 and addressed in code the same day, tested with scripted replies
first. The numbered sections below describe the checker as it was during that run.

Update, later on 25 December 2026: a live check of six saved claims
(`results/raw/support_check_six_claims_2026-12-25/`) matched the expected verdict on five. These
claims were also used to design the checker, so this is not an accuracy score.

- **R03 claim 8:** the model said `supported`. The reference verdict is `partially_supported` for now, because the cited text never names an arbitrator.
- **R02 claim 8:** "Horizon Assemblies asserts..." was lost when the claim was split, leaving the amount marked as unattributed. The check's prompt now says that naming the party covers every part of its statement. For the plain form "<party> asserts that ..." code also enforces it and records `attribution_corrected`.

Second live check, 25 December 2026 (`results/raw/support_check_five_claims_2026-12-25/`): three of
five verdicts matched, and the attribution fix worked on R02 claim 8.

- **R01 I-D claim 4 (checker fault):** a true claim was rejected as `unsupported`. It names Horizon Assemblies, the passage says "the respondent", and the prompt then treated a different party as a contradiction. That instruction is gone. The checker is now shown each cited document's own title, used only to see who is speaking. If the source does not show it, that part is `not_mentioned`, never guessed.
- **R01 I-D claim 3 (inference):** the model accepted "denies that the invoice was fully settled" from "INR 400,000 remains unpaid". The prompt now separates what must follow from the passage's words from what is only likely, and says a party's denial must itself be reported. The reference verdict is `partially_supported`.

These two changes have been tested with scripted replies only, not with Gemini. They were written in
response to these claims, so passing them later would not be independent evidence.

What changed (`core/investigate.py`):

- **Issues 1 and 2:** the checker now reports on each assertion separately and must quote the passage. Fixed rules turn that into `support_verdict`: `supported`, `supported_as_allegation`, `partially_supported`, `unsupported` or `uncertain`. The model's own `label` is never changed.
- **Issue 3:** exact repeats wait until distinct claims have been checked, and never take another claim's verdict. The rule is deliberately strict, so it does not group claims 1, 7 and 9, or 2 and 6, whose wording differs. The six-check limit is unchanged, so in this run claims 7 to 12 would still not be checked.

Source: `results/raw/research_R03_I-B_timeout_test_2026-12-25/` (`R03_I-B.json`, and
`R03_I-B_gemini_calls.jsonl` for the exact prompts and replies). This is one run of 12 claims,
6 of them checked, so it shows that these problems occur, not how often.

What the checker receives: the claim, the cited passage text, and the question "Does the cited
passage actually support this claim? Judge only from the passage text." It returns one label
(`supported`, `unsupported` or `uncertain`) and a reason. It does not receive the document ID or
type, or any other passage.

## 1. A party's allegation accepted as an established fact (claim 3)

- **Claim:** "The no-dues certificate was signed on 29 March 2026."
- **Cited passage:** `matter-a-petition`, v1, 488:703: "P3. The petitioner says a no-dues certificate signed on 29 March 2026 was demanded before release of the remaining payment..."
- **Verdict:** `supported`. The reason given was that the date is confirmed "as part of the petitioner's assertion".
- **Problem:** the checker noticed the attribution but had no way to report it: its labels cannot say "supported only as an allegation". The claim keeps a plain `supported` label. R03 specifically asks for party assertions to be kept apart from established facts.
- **Context:** the respondent's document also dates the certificate 29 March (R3), so the date looks undisputed. The fault is the missing attribution, not a wrong date.
- **Accurate wording:** "The petitioner says the no-dues certificate was signed on 29 March 2026."

## 2. A detail accepted that is not in the cited passage (claim 1)

- **Claim:** "The respondent corrected the payment date for invoice INV-2026-017 from 28 March 2026 to 30 March 2026 in the second version of its response."
- **Cited passage:** `matter-a-response`, v2, 755:969: the correction of the date from 28 to 30 March. It does not mention any invoice.
- **Verdict:** `supported`. The reason given was that the passage "explicitly states" the correction "for the invoice".
- **Problem:** the main point is supported, but the checker described the invoice as explicit when it is absent. It gave one verdict for the whole claim instead of testing each detail.
- **Context:** the invoice number is in the same document at 121:251 (R1), so the claim is true but incompletely cited. A wrong invoice number might be missed in the same way; that has not been tested.

## 3. Repeated claims and the six-check limit (claims 2 and 6; 1, 7 and 9)

I-B answers each issue separately and joins the claims without removing repeats. Checks then run
in list order until six have been completed.

| Repeated point | Claims | Checks used |
|---|---|---|
| INR 80,000 received (6 adds INR 400,000 unpaid) | 2, 6 | 2, both on the same passage |
| Payment date corrected from 28 to 30 March | 1, 7, 9 | 1 (claim 1); 7 and 9 were over the limit |

- **Direct cost in this run:** one check, on claim 6. Claims 7 and 9 used none, but they add to the unchecked count and make the findings look broader than they are.
- **Distinct points:** the 12 claims make about 9. Six checks reached 5 of them.
- **Order matters:** claims from later issues are the least likely to be checked. Here every unchecked claim came from issues 2 and 3, including both legal claims (8 and 12).
- **Care needed in any fix:** claims with similar wording can cite different passages. Claim 9 cites two passages that claims 1 and 7 do not, so a verdict on one must not be copied to the others.

## What this run does not show

- The checker changed no labels. The one unsupported claim (4) had already been labelled that way by the model, so the checker has not yet been seen to catch a wrong `supported` label.
- Six claims are labelled `supported` only by the model that wrote them (`support_check: not_run_over_budget`). They must not be reported as verified.
