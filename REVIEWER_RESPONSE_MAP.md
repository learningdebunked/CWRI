# Reviewer DS — comment-by-comment status after the Framingham rebuild

Prepared 2026-09-12. Every "verified" claim below was produced by executing code in this
repository today. Read alongside `FRAMINGHAM_REBUILD.md` and `AUDIT_QUANTITATIVE_CLAIMS.md`.

## Bottom line

Reviewer DS calls the work "potentially publishable as a methodological proof-of-concept" and asks
for clarification of the validation framework. The clarifications they ask for are exactly the ones
that cannot be given as the manuscript currently stands, because three of them (M2a, M3, M4) point
at the pipeline that is not in the repository — and DS says in M3 that they expect a step-by-step
account in the supplementary material.

Eight of eleven comments are now answerable with verified numbers. One (m5) is blocked. Two (M4,
and the conclusion in ¶218) are not answerable at all in their current form, because the rebuild
showed the underlying results are not producible.

| # | Comment | Status |
|---|---|---|
| Editorial 4 | Construct validity / ablation | **Answered** — NHANES ablation, +0.006, P=.66 |
| M1 | C3/C4 relationship unclear | **Answered** — the C3/C4 labels are gone from the manuscript |
| M2a | Exact use of C1 and C2 in development | **Now answerable** — real partitions, was blocked |
| M2b | How outcome heterogeneity was handled | **Answered** — cohorts no longer pooled |
| M2c | Feature importance vs differing outcomes | **Answered** — qualification added |
| M3 | Step-by-step assignment procedure | **Partially** — requires disclosing that the original procedure does not exist |
| M4 | Adjustment set justification, total vs direct | **Not answerable as written** — see below |
| m1 | Loyalty-card literature | **Answered** — citations added |
| m2 | Abbreviation consistency | **Fixable now** — concrete list below |
| m3 | Soften "externally validated" | **Fixable now** — 3 paragraphs, and ¶218 is worse |
| m4 | Age-adjusted HbA1c | **Answered** — r=0.059 → 0.021, P=.18 |
| m5 | Federated / MIA / Dirichlet detail | **Blocked** — no implementation exists |
| m6 | Cochran's Q derivation | **Answered** — Q values reported |

---

## M1 — relationship between C3 and C4

**Answerable.** The C3/C4 labels no longer appear anywhere in the manuscript (verified: zero
occurrences). The reviewer's underlying concern — that a subset was being presented as a separate
external cohort — is resolved by stating, per analysis, which NHANES participants were used:

| Analysis | n | Note |
|---|---|---|
| Cohort description, dietary tertiles | 4,881 | full NHANES 20–79 with valid outcome |
| Self-rated diet and HbA1c correlations | 4,264 | complete cases on diet + HbA1c |
| Ablation, subgroup, calibration | 3,777 | complete cases on clinical + diet + outcome |

Answering (c) directly: these are nested analytic subsets of one cohort, not an additional
hold-out, and NHANES is not external validation of the risk model (¶130, ¶178 already say so).

## M2 — partitions, heterogeneity, feature importance

**(a) was the blocked part, and is now answerable.** The Framingham cohort has been recovered and
the model retrained, so the partitions can be stated as fact rather than carried over from the
original submission:

- Framingham cohort n=4,189, recovered exactly from the public teaching file by requiring
  non-missing total cholesterol and heart rate; n=4,171 complete cases on the modelled features.
- Partitions: train 2,668 / validation 668 / test 835 (events 399 / 100 / 125), stratified, seed 42.
  The test partition informed no training or model-selection decision.
- UCI is reported separately as a cross-sectional task; the cohorts are not pooled.

**(b) and (c)** are unchanged from the existing draft and remain correct.

**A new problem surfaces here.** M2 asks for the primary performance estimate on the held-out
Framingham partition. That estimate is now measured: **AUC 0.700 (95% CI 0.679–0.721)** out-of-fold,
0.696 on the held-out partition — against the manuscript's 0.863. Answering M2a honestly means
reporting a number 0.163 below the one in the abstract. There is no version of this response that
leaves the headline intact.

## M3 — step-by-step assignment procedure

**Partially answerable, and the honest answer includes a disclosure.**

(a) and (b) can be described from ¶83, which does set out the derivation of the retail dietary
score and the wearable metrics from the source datasets.

(c) — how the variables were mapped to C1 and C2 participants — **cannot be answered from the
repository.** No assignment code exists in any form, and the manuscript's own ¶84 still carries an
unresolved `[AUTHORS TO CONFIRM: state the exact conditioning variables, the sampling method, and
the random seed as implemented in the public repository]` placeholder. DS says they will check this
against the repository.

(d) — which inputs are observed versus assigned — **is fully answerable** and is the most valuable
part of the response:

| Observed, individual-level | Assigned from population distributions |
|---|---|
| age, sex, BMI, systolic and diastolic BP, total cholesterol, diabetes, smoking, outcome | dietary quality score, resting heart rate, daily steps, MVPA minutes, sedentary hours, diet × activity interaction |

Two things worth stating plainly in the response, both now measured: a reconstructed assignment
built to ¶84's description adds **+0.002 AUC (DeLong P=.84)**, and an *observed* dietary score in
NHANES adds **+0.006 (P=.66)**. The modality adds nothing detectable either way, which is a
defensible finding in its own right.

## M4 — adjustment set and total vs direct effects

**Not answerable as written.** DS asks for the adjustment set to be justified. Checking it against
the real cohorts (`run_framingham_causal.py`) shows the specification is not executable:

1. **The stated adjustment set does not exist in the cohorts.** ¶164 specifies age, sex, race and
   ethnicity, educational attainment, household income, smoking. Race/ethnicity and household
   income are absent from *both* Framingham and UCI; education and smoking are absent from UCI.
   Only age and sex exist in both. ¶158 says these estimates were applied to C1–C2.
2. **A hazard ratio is not estimable.** The Framingham teaching dataset has no follow-up time
   column — `TenYearCHD` is a binary indicator. HR 0.76 (0.68–0.85) cannot come from this cohort.
3. **The effect is a conditioning artifact.** With the reconstructed assignment, the 25th-to-75th
   percentile contrast gives RR 0.882 under the stated (mediator-excluding) adjustment — and
   **RR 1.000 once BMI, systolic BP and diabetes are adjusted for.** Those are precisely the
   variables the assignment conditioned on and that ¶164 chose to treat as mediators.

DS's instinct in M4 is exactly right: they note that variables in the prediction model "may
function as confounders or mediators depending on the assumed causal DAG". In this case the
mediator designation is what makes a null effect look protective.

¶115 already concedes the estimates "quantify the behaviour of the counterfactual machinery rather
than any expected clinical response". Given the above, the defensible options are to withdraw
Table 3 or to present it explicitly as a machinery demonstration on assigned exposures with no
effect estimate attached. It cannot be defended as a causal analysis of C1–C2.

## m2 — abbreviations

Concrete, mechanical. Six are defined only after first use — **NHANES** (first ¶7, defined ¶197),
**MVPA** (¶53 / ¶105), **NRI** and **IDI** (¶67 / ¶126), **TRIPOD** (¶25 / ¶260), **STROBE**
(¶25 / ¶261). Never defined anywhere: **CHD, HEI, DGA, MLP, FT, SHAP, PPV, NPV, SES, CDC, MI,
HIPAA, FDA**. (CI, SD, US, AI are conventional and can stand.)

## m3 — "externally validated" wording

The reviewer is right, and the manuscript currently contradicts itself. ¶130 and ¶178 state plainly
that these analyses are *not* external validation. But ¶198 ("Our external validation against
NHANES"), ¶199 ("External validation on the nationally representative NHANES cohort") and ¶218
("External validation of the dietary proxy … confirmed biologically plausible") still use the term.
DS quoted this phrasing directly. Replacing it with "provided external supporting evidence", as DS
suggests, resolves it.

**¶218 needs more than softening.** The concluding sentence claims the index "can improve
cardiovascular risk prediction beyond established clinical scores using real publicly available
clinical data". On the real cohort the ensemble reaches 0.700 and loses to plain logistic
regression (0.727) in 5 of 5 splits and 5 of 5 folds. The conclusion asserts the opposite of the
measured result.

## m5 — federated learning detail

**Still blocked, unchanged.** No membership-inference implementation, no Dirichlet partitioning
(`federated_learning.py:78-94` uses shard-based non-IID sampling), and `52.3` does not occur
anywhere in the repository. DS asks for the MIA implementation, the rationale for α=0.5, and the
rationale for 10 clients. None can be supplied. The placeholder's own fallback — removing the
claims — is the honest resolution.

---

## What DS will find if they check the repository

They said in M3 they intend to. As of this commit they would find: the NHANES analyses fully
reproducible; the Framingham cohort reproducible and giving 0.700; no assignment code; no federated
or membership-inference code; and no source for AUC 0.863, Table 2, Table 3 or Table 4.
