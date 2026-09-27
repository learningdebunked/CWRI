#!/usr/bin/env python3
"""
Framingham 10-year CHD discrimination — observed clinical variables only.

Purpose
-------
Establish the primary discrimination estimate for the 10-year risk model on the
Framingham cohort using ONLY observed individual-level clinical measurements.

This requires no cross-cohort feature assignment, so it is fully reproducible
from a public file and involves no reconstructed procedure. It is therefore the
honest baseline against which the manuscript's claimed AUC of 0.863 must be read.

Cohort
------
Framingham Heart Study teaching dataset (public; 4,240 records). The manuscript's
cohort size of 4,189 is recovered exactly by requiring non-missing total
cholesterol and heart rate, which is the filter applied here.

Feature set
-----------
The manuscript (para 84) lists the observed clinical variables as age, sex, BMI,
blood pressure, total and LDL cholesterol, diabetes status, and smoking status.
The teaching dataset contains no LDL cholesterol, so the LDL term is absent and
the clinical set is otherwise as specified.

`heartRate` is an observed resting heart rate in this cohort. The manuscript
treats resting heart rate as a wearable-DERIVED (assigned) variable. It is held
out of the clinical set here so the set matches the manuscript's definition, and
reported separately as an additional arm.

Design notes
------------
* Architecture is the repository's own EnsembleDeepLearning
  (MLP-Attention + TabNet + FT-Transformer), hyperparameters as in the manuscript.
* Partitions are train / validation / test = 64 / 16 / 20, stratified, seed 42 —
  identical to scripts/run_nhanes_ablation.py. The test partition informs no
  training or model-selection decision.
* The scaler is fit on the training partition only.
* Logistic regression on the same features is reported as a reference baseline.

Outputs
-------
results/framingham_baseline.csv   held-out predictions
"""

import sys, warnings, logging
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression

warnings.filterwarnings("ignore")
logging.disable(logging.INFO)

from src.models.deep_learning import EnsembleDeepLearning
from scripts.run_nhanes_ablation import boot_ci, delong_test, SPLIT_SEED

DATA = Path(__file__).resolve().parent.parent / "data" / "raw" / "framingham.csv"

# Observed clinical variables, as the manuscript defines them (no LDL in this file).
CLINICAL = ["age", "male", "BMI", "sysBP", "diaBP", "totChol",
            "diabetes", "currentSmoker"]
# heartRate is observed here, though the manuscript treats resting HR as assigned.
CLINICAL_HR = CLINICAL + ["heartRate"]


def build_cohort():
    df = pd.read_csv(DATA)
    n_raw = len(df)
    # Recovers the manuscript's n=4,189 exactly.
    df = df.dropna(subset=["totChol", "heartRate"]).reset_index(drop=True)
    return df, n_raw


def evaluate(d, feats, y, idx_tr, idx_va, idx_te, label):
    X = d[feats].values.astype(float)
    sc = StandardScaler().fit(X[idx_tr])
    Xtr, Xva, Xte = sc.transform(X[idx_tr]), sc.transform(X[idx_va]), sc.transform(X[idx_te])

    model = EnsembleDeepLearning(
        architectures=["mlp", "tabnet", "transformer"],
        n_epochs=100,
        ensemble_method="average",
        random_state=SPLIT_SEED,
    )
    model.fit(Xtr, y[idx_tr], Xva, y[idx_va])
    p_ens = model.predict_proba(Xte)[:, 1]

    lr = LogisticRegression(max_iter=2000).fit(Xtr, y[idx_tr])
    p_lr = lr.predict_proba(Xte)[:, 1]

    print(f"  trained: {label:16s} ensemble {roc_auc_score(y[idx_te], p_ens):.4f} | "
          f"logistic {roc_auc_score(y[idx_te], p_lr):.4f}")
    return p_ens, p_lr


def main():
    df, n_raw = build_cohort()

    cols = CLINICAL_HR + ["TenYearCHD"]
    d = df[cols].dropna().reset_index(drop=True)
    y = d["TenYearCHD"].astype(int).values

    print("=" * 78)
    print("Framingham 10-year CHD — observed clinical variables only")
    print("=" * 78)
    print(f"teaching dataset records : {n_raw}")
    print(f"cohort (totChol+HR obs.) : {len(df)}   [manuscript states 4,189]")
    print(f"complete cases modelled  : {len(d)}")
    print(f"CHD events               : {int(y.sum())}  ({y.mean()*100:.2f}%)")
    print(f"CLINICAL features ({len(CLINICAL)})   : {', '.join(CLINICAL)}")
    print(f"split seed {SPLIT_SEED} | 64/16/20 stratified")
    print()

    idx = np.arange(len(d))
    idx_tr, idx_te = train_test_split(idx, test_size=0.20, random_state=SPLIT_SEED, stratify=y)
    idx_tr, idx_va = train_test_split(idx_tr, test_size=0.20, random_state=SPLIT_SEED, stratify=y[idx_tr])
    print(f"train {len(idx_tr)} | val {len(idx_va)} | test {len(idx_te)}  "
          f"(events: {int(y[idx_tr].sum())}/{int(y[idx_va].sum())}/{int(y[idx_te].sum())})")
    print()

    p_ens, p_lr = evaluate(d, CLINICAL, y, idx_tr, idx_va, idx_te, "clinical")
    p_ens_hr, p_lr_hr = evaluate(d, CLINICAL_HR, y, idx_tr, idx_va, idx_te, "clinical+restHR")

    y_te = y[idx_te]
    print()
    print("-" * 78)
    print(f"{'model':<30}{'AUC':>8}   {'95% CI':>18}")
    print("-" * 78)
    results = {}
    for name, p in [("CLINICAL ensemble", p_ens),
                    ("CLINICAL logistic", p_lr),
                    ("CLINICAL+restHR ensemble", p_ens_hr),
                    ("CLINICAL+restHR logistic", p_lr_hr)]:
        auc = roc_auc_score(y_te, p)
        lo, hi = boot_ci(y_te, p)
        results[name] = (auc, lo, hi)
        print(f"{name:<30}{auc:>8.4f}   [{lo:.4f}, {hi:.4f}]")
    print("-" * 78)

    a1, a2, z, p = delong_test(y_te, p_ens, p_lr)
    print()
    print("DeLong, ensemble vs logistic (CLINICAL, paired):")
    print(f"  AUC difference : {a1 - a2:+.4f}")
    print(f"  z              : {z:+.4f}")
    print(f"  two-sided P    : {p:.4f}")

    claimed = 0.863
    lo, hi = results["CLINICAL ensemble"][1], results["CLINICAL ensemble"][2]
    print()
    print(f"Manuscript claims AUC {claimed} (95% CI 0.851-0.875) for this cohort.")
    print(f"Observed CLINICAL ensemble 95% CI: [{lo:.4f}, {hi:.4f}]")
    print("  -> claimed value is", "INSIDE" if lo <= claimed <= hi else "OUTSIDE",
          "the interval obtained here.")

    out = pd.DataFrame({
        "y_true": y_te,
        "p_clinical_ensemble": p_ens,
        "p_clinical_logistic": p_lr,
        "p_clinical_hr_ensemble": p_ens_hr,
        "p_clinical_hr_logistic": p_lr_hr,
    })
    Path("results").mkdir(exist_ok=True)
    out.to_csv("results/framingham_baseline.csv", index=False)
    print(f"\nwrote results/framingham_baseline.csv  ({len(out)} rows)")


if __name__ == "__main__":
    main()
