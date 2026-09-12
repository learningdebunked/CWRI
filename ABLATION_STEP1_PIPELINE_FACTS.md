# Pre-specified feature ablation — Step 1 findings and STOP notice

Generated 2026-09-12 against commit `0c17d48` (branch `main`, only branch; 9 commits total).
Every statement below was verified by reading the cited lines or by executing code in this run.
No ablation metrics were produced. See "Why Step 2 was stopped" at the end.

---

## Summary

The pipeline described in the task (Framingham participants, dietary score and wearable metrics
assigned by conditional sampling from Instacart/Dunnhumby/PMData/CAPTURE-24/Fitbit distributions,
an MLP-Attention + TabNet + FT-Transformer ensemble, held-out test AUC 0.863) **does not exist in
this repository**. Specifically:

| Required for the ablation | Status in repo |
|---|---|
| Framingham data (`data/raw/framingham.csv`) | Absent from repo and from this machine (`mdfind`, `find ~` returned nothing). `data/` directory does not exist. |
| Code that assigns diet/wearable values to Framingham or UCI participants | Does not exist. No copula, nearest-neighbour, or conditional-sampling code anywhere in `src/` or `scripts/`. |
| A script that trains the 3-model ensemble | None. `EnsembleDeepLearning` (`src/models/deep_learning.py:1021`) is imported by `scripts/run_complete_analysis.py:34` but never instantiated in any script or module. |
| Optuna search space / tuned hyperparameters for the ensemble | None. `src/models/hyperparameter_tuning.py:39-104` defines spaces only for XGBoost, LightGBM, RandomForest, MLP, LogisticRegression. The tuner is never called from any script. TabNet and Transformer hyperparameters are hard-coded (`deep_learning.py:705-719`). |
| Saved split indices, seeds file, or model checkpoint | None. `models/` directory does not exist. `results/` contains only two JSON summaries and two PNGs. |
| Any record of AUC 0.863 | None. The string does not appear in the working tree, in any commit, in the notebooks, in the dashboard, or in any `.docx` in the parent folder. |

The AUCs actually recorded in the repository come from a fully synthetic pipeline and range from
0.45 to 0.61 (see 1(e)).

---

## Step 1 answers

The repo contains three separate data paths. None of them is the one described in the task.
Each answer below covers all three so nothing is omitted.

- **Path A** — `scripts/run_complete_analysis.py`, `scripts/run_analysis.py`, `scripts/train_model.py`,
  `notebooks/03_model_training.ipynb`. Uses `SyntheticDataGenerator`. This is the path that produced
  `results/analysis_summary.json` (its 149-feature count matches exactly what I obtained by executing it).
- **Path B** — `src/data/integrated_loader.py` + `src/models/train_with_integrated_data.py`. Uses
  synthetic Instacart + synthetic Fitbit + synthetic UK-Biobank-style clinical tables. Referenced only
  from README examples; not called by any script.
- **Path C** — `src/data/data_loader.py:load_framingham` + `src/data/preprocessor.py:FraminghamPreprocessor`.
  The only Framingham code. Not called by any script. Has no diet or wearable variables at all.

### 1(a) Conditioning variables used to assign diet and wearable values

**Path A** (no Framingham participants; everything is synthetic):

- A latent `base_health` is drawn per participant: `src/data/synthetic_generator.py:67`.
- `smoker`, `exercise_propensity`, `diet_quality_base` are derived from `base_health` plus noise: lines 71, 72, 75.
- BMI, systolic BP, total cholesterol, HDL, fasting glucose are also derived from `base_health`: lines 79–92.
- Transactions are generated conditional on `diet_quality_base`, `income_level`, `smoker`,
  `exercise_propensity`: lines 155–158 (read from profile), 173 (category draw), 197–228 (`_select_category`).
- Wearables are generated conditional on `age`, `exercise_propensity`, `base_health_score`, `bmi`:
  lines 253–260 (`base_steps = 5000 + 8000*exercise_prop`, `base_resting_hr = 75 - 15*base_health + 0.2*(bmi-22)`,
  `base_sleep = 6.5 + 1.5*base_health`).

**Path B**: no conditioning at all. Grocery, wearable, and clinical tables are generated independently
and joined by row position: `src/data/integrated_loader.py:203`, `:208`, `:221` (`.head(n_samples)` on
each, then `pd.concat(axis=1)` at 212–216 and 223). Row *i* of the grocery table is paired with row *i*
of the wearable table and row *i* of the clinical table.

**Path C**: not applicable. No assignment code exists for Framingham or UCI participants.

### 1(b) Sampling method and random seed

**Path A**: per-transaction categorical draw with probabilities shifted by lifestyle latents
(`synthetic_generator.py:197-228`); per-day Gaussian perturbation around participant-specific baselines
(`:262-320`). Seed: `np.random.seed(random_seed)` at construction, `:38`; default 42 (`:35`).
`run_complete_analysis.py` uses seed 42 for the main cohort (`:127`) and 123 for the "external" cohort (`:136`).

**Path B**: positional concatenation (no sampling). Each source loader hard-codes `np.random.seed(42)`
inside its synthetic generator: `instacart_loader.py:109`, `wearable_loader.py:155`,
`dunnhumby_loader.py:135`, `ukbiobank_loader.py:106`. The integrated loader also seeds 42
(`integrated_loader.py:48`, `:63`).

**Path C**: if `framingham.csv` is missing (it is), a synthetic stand-in is generated with
`np.random.seed(42)` (`data_loader.py:132`), and this fallback is silent apart from a log warning (`:117-124`).

Note: `REVISION_METHODS_TEXT.md` (Table 1, reference [4]) describes a "copula-based simulation".
There is no copula code in the repository.

### 1(c) Was the outcome used, directly or indirectly, in generating or assigning the features?

**Yes.** The relationship is stronger than "outcome used in assignment": in every path the outcome is
*generated from* the features, so the assigned diet and wearable variables are causally upstream of the
label by construction.

**Path A** (the path behind the recorded results):

1. `cvd_outcome = Bernoulli(sigmoid(5*(risk_score - 0.15)))` where `risk_score` includes
   `- 0.08*exercise_propensity - 0.06*diet_quality_base`: `synthetic_generator.py:112-126`.
   Those two latents are the same variables that generate the transactions (`:155-158`) and wearables (`:253`).
2. The exact generating logit is stored as a column: `profiles['cvd_risk_score'] = risk_score` (`:127`).
3. `prepare_for_modeling` keeps every numeric column except `participant_id`, `source`, and `cvd_outcome`
   (`src/features/feature_engineering.py:209-220`; profiles are copied wholesale at `:62`).
   **Consequence, verified by execution in this run:** the model input contains
   `cvd_risk_score`, `base_health_score`, `exercise_propensity`, `diet_quality_base`,
   `clinical_risk_score`, `behavioral_risk_score`, `combined_risk_score`. The generating risk score
   itself is a model feature.
4. The deep-learning models are fit with the **test set** passed as the early-stopping validation set:
   `run_complete_analysis.py:320` (MLP), `:336` (TabNet), `:352` (Transformer), `:302` (federated).
   Model selection therefore sees test labels.

**Path B**: `cvd_outcome` is generated at `integrated_loader.py:270-327` from
`grocery_healthy_ratio`, `grocery_unhealthy_ratio`, `grocery_diet_quality_score` (`:278-284`),
`wearable_avg_steps`, `wearable_avg_sedentary`, `wearable_avg_resting_hr`, `wearable_wearable_health_score`
(`:287-294`), and clinical variables (`:297-306`); Bernoulli draw at `:319`. Each source loader also
derives its own outcome from its own features (`instacart_loader.py:382-395`, `wearable_loader.py:416-430`,
`dunnhumby_loader.py:451-464`), though the integrator discards those and regenerates.

**Path C**: the synthetic Framingham fallback generates `TenYearCHD` from age, sex, smoking,
hypertension, diabetes, cholesterol, SBP, BMI (`data_loader.py:161-174`). No diet or wearable variables exist.

### 1(d) Train / tune / test partition sizes and derivation

**Path A** (`run_complete_analysis.py`): 5,000 synthetic participants (`:131`) →
`train_test_split(test_size=0.2, random_state=42, stratify=y)` (`:202-204`) → 4,000 train / 1,000 test.
There is **no separate tuning partition**: XGBoost uses none; the deep models use the 1,000 test rows as
their validation set (see 1(c) item 4). `run_analysis.py`, `train_model.py`, and notebook 03 use
2,000 participants → 1,600 / 400 with the same split call.

**Path B** (`integrated_loader.py:394-432`): two-stage stratified split, seed 42, giving 80 / 10 / 10.
`StandardScaler` is fit on the full dataset *before* splitting (`:413` → `:377-392`).

**Path C**: none. No Framingham partition exists on disk or in code. The manuscript's Framingham
N = 4,189 (`REVISION_METHODS_TEXT.md` Table 1) has no counterpart anywhere on this machine.

No partition indices are saved by any path.

### 1(e) Features consumed by the model behind the recorded AUCs

Path A, verified by executing `create_modeling_dataset` in this run: **149 numeric columns**, consisting of

- 12 profile columns: `age, gender, base_health_score, smoker, exercise_propensity, diet_quality_base,
  bmi, systolic_bp, total_cholesterol, hdl_cholesterol, fasting_glucose, cvd_risk_score`
- ~57 transaction features (`src/features/transaction_features.py:91-301`): spending totals,
  per-category spend and percentage, `pct_healthy_spending`, `avg_health_score`, entropy, trends, windows
- ~65 wearable features (`src/features/wearable_features.py:104-200+`): steps, active minutes,
  resting HR, HRV, sleep duration/quality statistics
- interaction features (`feature_engineering.py:92-140`): `activity_diet_score`, `sleep_stress_balance`,
  `overall_lifestyle_consistency`, `healthy_behavior_composite`, `age_adjusted_bp`, `age_adjusted_chol`
- composite scores (`:142-190`): `clinical_risk_score`, `behavioral_risk_score`, `combined_risk_score`

Recorded results from that pipeline (from git history of `results/analysis_summary.json`):

| Commit | Date | XGBoost | MLP | TabNet | Transformer | Ensemble |
|---|---|---|---|---|---|---|
| 4119b74 | 2026-02-04 | 0.583 | 0.579 | failed (0) | 0.588 | never run |
| 29e8d43 | 2026-02-15 | 0.570 | — | — | — | — |
| 0c17d48 | 2026-06-01 | 0.583 | — | — | — | — |

The integration test (`results/integration_test/integration_test_results.json`) records the
deep-learning step failing with a shape-mismatch error and XGBoost AUC 0.611 on 30 test rows.

**Column-name note for the CLINICAL set.** The requested set includes LDL cholesterol, diastolic BP, and
diabetes status. Path A profiles have none of those three (only `fasting_glucose`, `systolic_bp`,
`total_cholesterol`, `hdl_cholesterol`). The Kaggle Framingham teaching file has `diaBP` and `diabetes`
but no LDL column. So the CLINICAL set as specified cannot be assembled from either source without a
substitution, which would need your sign-off.

---

## Why Step 2 was stopped

Hard constraint 4 applies. To run the ablation as specified I would need, and the repo does not contain:

1. `data/raw/framingham.csv` (or wherever the real file lives).
2. The code, or at minimum the exact procedure and seed, that assigned diet and wearable values to
   Framingham participants. Nothing in the repo does this; the only "assignment" code is the synthetic
   generators above, which create the outcome from the assigned features.
3. The command, notebook, or script that trained the MLP-Attention + TabNet + FT-Transformer ensemble
   and produced 0.863, together with its hyperparameters. No script trains the ensemble; no Optuna run
   exists for it.
4. The saved split indices or a checkpoint from that run.
5. The definition of the diet-by-activity interaction term for Framingham (the only such term in the
   repo, `activity_diet_score`, is defined on synthetic transaction and wearable aggregates).

Producing CLINICAL / CLINICAL_DIET / FULL numbers from any of the three synthetic paths and labelling
them as the ablation would violate constraints 4 and 5, so no `ablation_predictions.csv` was written and
no AUC, CI, or DeLong statistic was computed.

## What was executed in this run

- Static reading of every file cited above.
- `create_modeling_dataset` on a 300-participant, 60-day synthetic draw (seed 42) using `/usr/bin/python3`
  (3.9.6; the only interpreter on this machine with numpy, pandas, scikit-learn, torch installed), solely
  to list the model-input columns and confirm the presence of the generator variables. No model was trained.
- Git history inspection (`git log --all`, `git show` of the three `analysis_summary.json` versions,
  `git log -S"0.863"`).
- Filesystem search for Framingham data and checkpoints (`find`, `mdfind`).
