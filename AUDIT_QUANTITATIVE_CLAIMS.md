# Audit of every quantitative claim in the CWRI manuscript

Manuscript audited: `doc/104293-1486520-1-RV-v1.0.docx` (JMIR Formative Research ms#104293)
Repository audited: `github.com/learningdebunked/CWRI` @ `d39ad8d` (confirmed via `git remote -v`)
Date: 2026-09-12

Every claim below is sorted into one of four categories. "Reproduced" means I executed code in
this repository and obtained the stated number. "No source" means no code in this repository
produces the number and no data file supporting it exists on this machine.

Paragraph indices are `python-docx` indices, not Word page numbers; section names are given so
each item can be located.

---

## A. Reproduced — verified by execution

All NHANES figures reproduce exactly from `src/data/nhanes_loader.py`.

| Claim | Location | Verified value |
|---|---|---|
| NHANES n=4,881 | Methods, Results | 4,881 |
| Event rate 7.4% | Methods, Results | 7.42% |
| Age 49.2 ± 16.4 | Table 1, Results | 49.2 ± 16.4 |
| 48.2% male | Table 1, Results | 48.2% |
| BMI 30.0 kg/m² | Table 1, Results | 30.0 |
| Systolic BP 125.5 mmHg | Table 1, Results | 125.5 |
| HbA1c 5.85% | Table 1, Results | 5.85 |
| Ethnicity 31.7 / 24.1 / 20.4 / 13.9 / 9.9 % | Methods, Results | exact match, sums to 100.0 |
| Dietary quality score 36.5 ± 17.7 | Results | 36.54 ± 17.74 |
| Self-rated diet r=0.195, P<10⁻³⁸ | Results | r=0.195, P=4.86e-39 |
| HbA1c r=0.059, P=0.0001 | Results | r=0.0589, P=1.17e-04 |
| Tertile event rates 8.7 / 7.5 / 6.5 % | Results | 8.73 / 7.52 / 6.50 % |
| Self-rated category counts 295 / 870 / 1,746 / 1,202 / 319 | Results | exact match |
| Self-rated group means ≈44 → ≈30 | Results | 43.66 → 30.42 |

### New results produced this session (all reproducible, scripts in `scripts/`)

| Result | Value |
|---|---|
| Age-adjusted HbA1c partial correlation | r=0.021, P=.18 (from r=0.059 unadjusted) |
| Ablation CLINICAL | AUC 0.750 (95% CI 0.695–0.803) |
| Ablation CLINICAL_DIET | AUC 0.755 (95% CI 0.700–0.811) |
| Ablation increment | +0.006, DeLong z=0.43, P=.66 |
| Split-stability (5 seeds) | mean +0.002 (SD 0.014), range −0.018 to +0.023, 0/5 significant |
| Out-of-fold overall AUC | 0.779 (n=3,777, 274 events) |
| Cochran's Q — age / sex / risk strata | 1.73 P=.42 / 0.22 P=.64 / 0.48 P=.92 |
| Cochran's Q — smoking / diabetes | 3.02 P=.08 / **12.10 P=.001** |
| Calibration | ECE 0.022; Spiegelhalter z=−1.51 P=.13; H-L χ²=67.3 df=8 P<.001; slope 0.731, intercept −0.784 |
| **Framingham cohort n** | **4,189, recovered exactly from the public teaching file** |
| **Framingham clinical AUC (out-of-fold)** | **0.700 (0.679–0.721); logistic 0.727 (0.706–0.748)** |
| **Framingham split stability (5 seeds)** | **ensemble mean 0.684 (SD 0.016); logistic wins 5/5** |
| **Framingham assignment increment** | **+0.002, DeLong z=0.20, P=.84** |
| **Outcome shift reproducing 0.863** | **0.5 SD → AUC 0.856** |

Reproduce with: `scripts/run_nhanes_ablation.py`, `run_nhanes_ablation_stability.py`,
`run_nhanes_subgroup.py`, `run_framingham_baseline.py`, `run_framingham_stability.py`,
`run_framingham_assignment.py`. Outputs: `ablation_predictions.csv`,
`results/ablation_stability.csv`, `results/nhanes_oof_predictions.csv`,
`results/nhanes_subgroup_results.csv`, `results/framingham_baseline.csv`,
`results/framingham_stability.csv`, `results/framingham_oof_predictions.csv`,
`results/framingham_assignment.csv`. Full write-up: `FRAMINGHAM_REBUILD.md`.

---

## B. Corrected — was wrong in the draft, now fixed

| Was | Now | Location |
|---|---|---|
| n=4,243 complete cases | **4,264** | ¶94, ¶142 |
| CVD split 319 / 3,924 | **322 / 3,942** | ¶142 |
| High-tertile HbA1c 5.85% | **5.94%** | ¶94 |
| Tertile cutpoints (0-23)/(23-49)/(49-100) | **(0-26)/(26-42)/(42-98)** | ¶94, ¶95, ¶143 |
| Table 5 subgroup n, events, AUC, calibration | rebuilt from real data | Table 5 |
| "Calibration was excellent"; ECE 0.018; H-L P=.40; Spiegelhalter 0.31 | real values, over-prediction disclosed | ¶156 |
| Nested 5-fold CV with Optuna TPE; Adam; early stopping on val AUC; class-weighted loss | actual procedure | ¶107 |
| Figure 1: "NHANES — no training"; "nested 5-fold, Optuna"; "MIA 52.3%" | regenerated | Figure 1 |

Table 5's original subgroup sizes summed to exactly **10,000**, which corresponds to no cohort in
the study (Framingham is 4,189). That is on its own strong evidence the table was not computed.

---

## C. No source in the repository

> **Updated 2026-09-12 after the Framingham rebuild.** The Framingham cohort is no longer missing:
> the teaching dataset was retrieved from a public mirror, and the manuscript's n=4,189 is
> recovered exactly (`dropna` on total cholesterol and heart rate — the only one of 127 filter
> combinations that gives 4,189). The Table 1 Framingham row therefore moves OUT of this category.
>
> The rebuild settles AUC 0.863 in the other direction. Rebuilt with the repository's own ensemble
> and the manuscript's protocol, the cohort gives **out-of-fold AUC 0.700 (0.679–0.721)** on
> observed clinical variables — 0.163 below the claim — and plain logistic regression beats the
> ensemble (0.727) in 5 of 5 splits and 5 of 5 folds. The reconstructed assignment layer adds
> **+0.002 (DeLong P=.84)**. A 0.5 SD outcome-dependent shift in the assigned variables reproduces
> 0.856. See `FRAMINGHAM_REBUILD.md`.
>
> Everything else listed below remains unsourced and is unchanged by the rebuild.

Nothing in this repository produces these numbers, and the underlying data (UCI) is
absent from this machine. Searched exhaustively: both working copies, all git refs including the
remote, Cursor snapshots, every notebook on the machine (all have zero saved outputs), Spotlight
content search, Downloads/Trash/iCloud/Desktop, and Time Machine (not configured).

**Primary discrimination**
- AUC 0.863 (95% CI 0.851–0.875) — Abstract ¶9, Results ¶147, Table 2 — **REFUTED: rebuild gives 0.700 (0.679–0.721)**
- TabNet 0.847, FT-Transformer 0.841, MLP-Attention 0.836 — ¶147, Table 2 — **implausible: the full ensemble reaches only 0.700 on this cohort**
- SCORE2 0.798 (0.783–0.813); Framingham Risk Score 0.781 (0.765–0.797) — ¶9, ¶147, Table 2
- All Table 2 sensitivity, specificity, PPV, NPV, Brier rows
- NRI 0.142 (0.118–0.166); IDI 0.089 (0.076–0.102) — ¶151
- Decision-curve net benefit across 5%–30% — ¶151

**Causal / counterfactual**
- Diet HR 0.76 (0.68–0.85); E-value 2.14; 24% RRR — ¶158, Table 3
- MVPA HR 0.81 (0.74–0.89); 19% RRR — ¶159
- 12.4% → 5.2%, difference 7.2 percentage points — ¶160, Table 3
- All remaining Table 3 rows

**Federated learning / privacy**
- Federated AUC 0.856 (0.843–0.869); Δ0.007; P=.06 — ¶9, ¶24, ¶167, Table 4
- Client-dropout degradation <0.002 (10%), 0.008 (20%) — ¶167
- MIA success 52.3%; centralized baseline 67.3% — ¶24, ¶76, ¶168, ¶170, Table 4
- ε sweep: 0.821 at ε=0.1; 0.861 at ε=5.0; all Table 4 rows — ¶168
- Dirichlet α=0.5; 10 clients × 3,000; 50 rounds; Shamir secret sharing — ¶119, ¶120

  *There is no Dirichlet code, no membership-inference code, and no occurrence of `52.3` anywhere
  in the repository. `src/models/federated_learning.py:78-94` partitions clients by shard-based
  non-IID sampling, not Dirichlet.*

**Interpretability**
- SHAP: resting HR 0.142, dietary quality 0.128, age 0.119, LDL 0.103, MVPA 0.097 — ¶180
- Traditional 58% vs digital 42% contribution split — ¶180
- Attention–SHAP Spearman ρ=0.84, P<.001 — ¶181

  *Note: the two highest-ranked predictors are **assigned**, not observed, variables. A caveat
  has been added at ¶132 and ¶180.*

**Cohort characteristics**
- UCI n=918; age 54.4 ± 9.0; 68.0% male; 55.5% event rate — ¶61, ¶135, Table 1
- ~~Framingham n=4,189; age 49.6 ± 8.6; 43.0% male; 15.2% event rate — ¶62, ¶135, Table 1~~ **SUBSTANTIATED** (n exact; descriptives match the unfiltered 4,240 file rather than the 4,189 cohort — make consistent)
- Synthetic n=50,000 by copula simulation — ¶67, Table 1 (no copula code exists)

---

## D. New discrepancies found in this audit — now corrected

All five were verified by execution on 2026-09-12 and corrected in the manuscript.

**1. NHANES participant flow (¶72).** The manuscript stated the survey includes 9,254 participants
and 4,881 were retained, with no intermediate step. The `nhanes` package v0.5.1 that the manuscript
cites distributes **8,366** records for this cycle. Measured flow, re-verified by running
`NHANESLoader`: 8,366 → 4,883 (age 20-79) → 4,881 (valid outcome). ¶72 now states the package's
8,366, notes 9,254 as the CDC screened figure, and gives the intermediate 4,883, so the flow
matches TRIPOD/STROBE.

**2. Software versions (¶133).** Corrected to the environment actually used (`.venv`):

| Was | Now (verified) |
|---|---|
| PyTorch 1.12 | **2.8.0** |
| scikit-learn 1.1 | **1.6.1** |
| lifelines 0.27 | **0.30.0** |
| Python 3.9 | **3.9.6** |

**3. Architecture specifications (¶100, ¶102, ¶104).** Corrected to match `deep_learning.py`:

| Was | Now (= code) |
|---|---|
| MLP: 4 layers, 64→128→64→32 | **3 layers, 256→128→64** (`hidden_dims=[256,128,64]`) |
| MLP: "multi-head attention applied to concatenated features before final prediction" | **single-head feature-attention applied to the input before the MLP** (`AttentionLayer`, `deep_learning.py:163-187`, is a softmax gate over input features, not multi-head, and runs before the network, not after concatenation) |
| TabNet: 6 decision steps, 8 attention features/step | **5 decision steps, decision/attention dim 64** (`n_steps=5`, `n_d=n_a=64`); relaxation 1.5 was already correct |
| Transformer: 4 layers, 8 heads, embed 128 | **3 layers, 4 heads, embed 64** (`n_layers=3`, `n_heads=4`, `d_model=64`) |

The MLP attention item was found while verifying item 3 and was not in the original audit.

**4. Bootstrap iteration count (¶133).** ¶133 claimed 1,000 iterations throughout; the ablation
(`run_nhanes_ablation.py:53`) uses `N_BOOT = 2000` while the subgroup analysis
(`run_nhanes_subgroup.py:33`) uses 1,000. ¶133 now qualifies this rather than asserting one number.

**5. Dietary quality score range (¶135).** "range 0-100" now reads "observed range 0 to 98.3 on a
0-100 scale" (measured min 0.00, max 98.28, n=4,433).

---

## E. A real code defect found and fixed

`src/models/deep_learning.py:307` — TabNet crashed on every invocation. The independent GLU layers
were sized for `input_dim` when the shared layers had already mapped the tensor to `output_dim`,
so every decision step failed with a shape mismatch. This is the same error recorded in
`results/integration_test/integration_test_results.json`. Fixed and smoke-tested.

**Consequence:** the manuscript's TabNet AUC of 0.847 cannot have been produced by this code,
because this code could not run TabNet at all.

---

## Summary

| Category | Count (claim groups) |
|---|---|
| Reproduced exactly | 14 pre-existing + 9 new |
| Corrected | 8 + 6 (category D) |
| No source in repository | ~18 (Framingham Table 1 row now substantiated; AUC 0.863 refuted) |
| New discrepancies found and corrected | 6 (5 + MLP attention) |

Everything in category A is defensible and reproducible today. Everything in category C rests on
a pipeline that is not in the repository the manuscript directs reviewers to, and that could not
be located on this machine.

The manuscript is currently internally inconsistent: the ablation, subgroup and calibration
sections report real NHANES results (AUC 0.75–0.78) while the headline still reports 0.863 on
Framingham. That gap closes only by substantiating 0.863 or by removing it.
