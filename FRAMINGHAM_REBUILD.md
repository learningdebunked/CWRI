# Framingham pipeline rebuild — result

Run 2026-09-12 on commit `8f22831` plus the working tree. Every number below was produced by
executing code in this repository today; each is reproducible with the script named beside it.

## Summary

The pipeline was rebuilt as far as it can be rebuilt. The Framingham cohort was recovered exactly.
The model was trained. The result is that **the manuscript's AUC of 0.863 is not attainable from
this cohort by the design the manuscript describes**, and the gap is large: 0.163 AUC.

| | AUC | 95% CI | Source |
|---|---|---|---|
| Manuscript claim | 0.863 | 0.851–0.875 | no code in repository |
| **Rebuilt, observed clinical, out-of-fold** | **0.700** | **0.679–0.721** | `run_framingham_stability.py` |
| Rebuilt, observed clinical, held-out | 0.696 | 0.648–0.741 | `run_framingham_baseline.py` |
| Rebuilt, + assigned diet/wearable variables | 0.698 | 0.649–0.746 | `run_framingham_assignment.py` |
| Plain logistic regression, out-of-fold | 0.727 | 0.706–0.748 | `run_framingham_stability.py` |

---

## 1. The cohort was recovered exactly

The Framingham teaching dataset is public and was retrieved without credentials. It has 4,240
records with the documented schema (`male, age, education, currentSmoker, cigsPerDay, BPMeds,
prevalentStroke, prevalentHyp, diabetes, totChol, sysBP, diaBP, BMI, heartRate, glucose,
TenYearCHD`). Saved to `data/raw/framingham.csv`, which is the path `DataLoader.load_framingham`
already expects.

**The manuscript's n=4,189 is recovered exactly** by requiring non-missing total cholesterol and
heart rate. Searched all 127 non-missingness filter combinations; this is the only one that gives
4,189.

This moves the Framingham row of Table 1 out of "no source". The descriptives are essentially
correct:

| Manuscript | Full file (n=4,240) | Cohort (n=4,189) |
|---|---|---|
| n = 4,189 | 4,240 | **4,189** ✓ |
| age 49.6 ± 8.6 | **49.58 ± 8.57** ✓ | 49.55 ✓ |
| 43.0% male | **42.9%** ✓ | 43.3% |
| 15.2% event rate | **15.19%** ✓ | 15.13% |

Note the split: n matches the filtered cohort, but the three descriptive statistics match the
*unfiltered* file more closely. Table 1's statistics appear to have been computed before the
filter was applied. Minor, but it should be made consistent.

## 2. Observed clinical variables give AUC 0.700, and this is stable

Repository's own `EnsembleDeepLearning` (MLP-Attention + TabNet + FT-Transformer), the
hyperparameters now stated in the manuscript, 64/16/20 stratified partitions, scaler fit on train
only, test partition informing no training decision — identical protocol to the NHANES ablation.

Features: age, sex, BMI, systolic BP, diastolic BP, total cholesterol, diabetes, current smoking.
The teaching dataset contains **no LDL cholesterol**, so the LDL term in the manuscript's feature
list cannot be constructed — the same class of substitution already disclosed for NHANES.

Across five stratified splits (n_test=835, 125 events each):

| seed | ensemble | logistic | diff |
|---|---|---|---|
| 42 | 0.6959 | 0.7109 | −0.0151 |
| 7 | 0.6830 | 0.7089 | −0.0259 |
| 123 | 0.6596 | 0.6875 | −0.0278 |
| 2024 | 0.6812 | 0.7130 | −0.0318 |
| 99 | 0.7017 | 0.7240 | −0.0223 |
| **mean** | **0.6843** (SD 0.0163) | **0.7089** (SD 0.0133) | **−0.0246** |

Out-of-fold over the whole cohort (stratified 5-fold, every participant contributing one
out-of-sample prediction): **ensemble 0.700 (0.679–0.721)**, logistic 0.727 (0.706–0.748).

Two findings here, both stable:

1. **0.863 is 0.163 AUC above what this cohort supports.** It falls far outside the confidence
   interval under every protocol tried.
2. **The deep ensemble does not beat logistic regression.** It loses in 5 of 5 splits and 5 of 5
   folds, by 0.025 AUC on average. The manuscript's architecture contributes nothing over a
   standard regression on this cohort. 0.727 is squarely in line with the published literature for
   10-year CHD on this dataset.

## 3. The assignment layer cannot close the gap

The assignment procedure is not in the repository, and the manuscript's description of it (¶84) is
an unresolved `[AUTHORS TO CONFIRM: state the exact conditioning variables, the sampling method,
and the random seed as implemented in the public repository]` placeholder. There is no
specification to rebuild from, so it was reconstructed from what ¶83–84 *do* state: five variables
(dietary quality score, resting heart rate, daily steps, MVPA minutes, sedentary hours) plus the
diet-by-activity interaction, drawn from population distributions conditional on participant
characteristics.

**Regime A — conditional on observed characteristics, as ¶84 describes:**

| model | AUC | 95% CI |
|---|---|---|
| CLINICAL ensemble | 0.6959 | 0.6484–0.7406 |
| CLINICAL + ASSIGNED ensemble | 0.6984 | 0.6491–0.7456 |

Increment **+0.0025, DeLong z=0.20, P=.84**. Needed to reach 0.863: +0.167.

This is exactly what ¶85 already predicts in the manuscript's own words — assigned variables
"carry no participant-specific information beyond what the conditioning variables already encode".
The rebuild confirms it quantitatively. It also agrees with the NHANES ablation, where an
*observed* dietary score added +0.006 (P=.66).

**Regime B — outcome additionally among the conditioning variables.** Identical in every other
respect; the assigned variables are shifted by a multiple of the outcome:

| outcome shift (SD) | AUC |
|---|---|
| 0.0 | 0.714 |
| 0.2 | 0.759 |
| 0.3 | 0.791 |
| 0.4 | 0.824 |
| **0.5** | **0.856** |
| 0.7 | 0.909 |
| 1.0 | 0.962 |

**A 0.5 SD outcome-dependent shift reproduces 0.856, essentially the claimed 0.863.**

This does not prove how the original number arose. It establishes the magnitude of the problem:
the only way to move this cohort from 0.70 to 0.86 is for the assigned variables to carry outcome
information. Any pipeline that derives both the assigned features and the outcome from a shared
latent — which is what `src/data/synthetic_generator.py` does, drawing `diet_quality_base`,
wearable metrics and `cvd_risk_score` all from `base_health` — produces this by construction.

## 4. Table 3's causal estimates cannot be produced from the stated cohorts

Added after Reviewer DS's major comment 4, which asks for the adjustment set to be justified and
for total versus direct effects to be clarified. Checking that against the real data
(`run_framingham_causal.py`) turns up three problems, in increasing order of severity.

**(a) The stated adjustment set does not exist in the cohorts.** ¶164 states a single adjustment
set of age, sex, race and ethnicity, educational attainment, household income, and smoking status,
used for every causal estimate, applied per ¶158 to "the real observational development cohort data
(C1-C2)".

| Stated adjustment variable | Framingham | UCI |
|---|---|---|
| age | yes | yes |
| sex | yes | yes |
| race and ethnicity | **absent** | **absent** |
| educational attainment | yes | **absent** |
| household income | **absent** | **absent** |
| smoking status | yes | **absent** |

Only age and sex exist in both cohorts. Race/ethnicity and household income exist in neither. The
adjustment set as specified was not constructible on the data it is said to have been applied to.
Reviewer DS asked about this directly.

**(b) A hazard ratio is not estimable.** The Framingham teaching dataset has no follow-up time
column: `TenYearCHD` is a binary 10-year indicator. Hazard ratios require event times. Only a risk
ratio or odds ratio is defined on this cohort, so HR 0.76 (0.68–0.85) cannot have come from it.

**(c) The apparent protective effect is the conditioning variables re-expressed.** Using the
reconstructed assignment (regime A) and a Poisson working model for the 25th-to-75th percentile
contrast:

| adjustment | RR | 95% CI | E-value |
|---|---|---|---|
| feasible subset of the stated set (age, sex, education, smoking) | 0.882 | 0.791–0.982 | 1.52 |
| age + sex only (the two available in both cohorts) | 0.866 | 0.777–0.964 | 1.58 |
| **+ the mediators BMI, systolic BP, diabetes** | **1.000** | 0.898–1.114 | 1.01 |
| *manuscript claim* | *0.760* | *0.680–0.850* | *2.14* |

The assigned dietary score was drawn conditional on age, BMI, systolic BP, smoking and diabetes.
¶164 treats BMI, blood pressure and diabetes as mediators and leaves them unadjusted, so the
assigned score keeps their association with the outcome and looks protective. Adjust for them and
**the effect goes to exactly 1.000**. There is no dietary effect here to estimate; there is a
conditioning artifact, and the mediator decision is what makes it visible.

This is the same conclusion ¶115 already reaches in words — the estimates "quantify the behaviour
of the counterfactual machinery rather than any expected clinical response to intervention" — now
with a number attached. Note it also means the E-value cannot do the work ¶163 assigns it: an
E-value tests sensitivity to *unmeasured* confounding, and the confounding here is measured.

## 5. What this means for the manuscript

The rebuild was undertaken to substantiate 0.863. It does the opposite: it establishes that the
number cannot be produced by the described design on the real cohort, and quantifies what would
have to be true for it to appear.

The numbers that are now defensible and reproducible:

- Framingham cohort n=4,189, recovered exactly from a public file.
- Framingham 10-year CHD discrimination: **0.700 (0.679–0.721)** out-of-fold, ensemble;
  0.727 (0.706–0.748) logistic.
- Assigned diet/wearable variables add **+0.002, P=.84**.
- NHANES observed dietary score adds **+0.006, P=.66** (previously established).
- The assigned-diet "protective effect" is **RR 1.000** once its own conditioning variables are
  adjusted for.

Three independent lines now agree that dietary and wearable information of this kind adds no
detectable predictive value: the NHANES ablation on an observed score, the split-stability check,
and the Framingham assignment arm.

Remaining unsourced (unchanged by this rebuild): Table 2 comparator rows (SCORE2 0.798, FRS 0.781),
NRI/IDI, decision-curve analysis, all of Table 4 (federated AUC 0.856, ε sweep, MIA 52.3%), and the
SHAP rankings. Table 3 is no longer merely unsourced — section 4 shows it is not producible from
the stated cohorts by the stated procedure. None has producing code, and the federated
and membership-inference claims have no implementation in the repository at all.

## Reproduce

```bash
PYTHONPATH=$(pwd) .venv/bin/python scripts/run_framingham_baseline.py
PYTHONPATH=$(pwd) .venv/bin/python scripts/run_framingham_stability.py
PYTHONPATH=$(pwd) .venv/bin/python scripts/run_framingham_assignment.py
PYTHONPATH=$(pwd) .venv/bin/python scripts/run_framingham_causal.py
```

Outputs: `results/framingham_baseline.csv`, `results/framingham_stability.csv`,
`results/framingham_oof_predictions.csv`, `results/framingham_assignment.csv`, `results/framingham_causal.csv`.
