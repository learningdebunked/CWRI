#!/usr/bin/env python3
"""
UCI Heart Disease — cross-sectional prevalent-disease discrimination.

The manuscript states that the UCI cohort "is reported separately as a
cross-sectional prevalent-disease discrimination task". No such result appeared
in the submitted version; this script supplies it.

Cohort
------
The four UCI Heart Disease sites (Cleveland, Hungary, Switzerland, VA) combined
give 920 records; requiring a non-missing resting electrocardiogram result
recovers the 918 reported in the manuscript exactly.

Note on Table 1: the descriptives reported for this cohort in the original
submission (age 54.4 [9.0], 68.0% male) are the Cleveland site alone (n=303),
not the combined cohort, whose values are 53.5 (9.4) and 78.9%.

Features
--------
age, sex, chest pain type, resting BP, cholesterol, fasting blood sugar, resting
ECG, maximum heart rate, exercise-induced angina, ST depression. The slope, ca
and thal fields are excluded: they are missing for 34%, 66% and 53% of records.
Cholesterol recorded as 0 (the Switzerland site's missing-value code) is treated
as missing.

Outputs
-------
results/uci_baseline.csv
"""

import sys, warnings, logging
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.impute import SimpleImputer

warnings.filterwarnings("ignore")
logging.disable(logging.WARNING)

from src.data.data_loader import DataLoader
from src.models.deep_learning import EnsembleDeepLearning
from scripts.run_nhanes_ablation import boot_ci, delong_test, SPLIT_SEED

FEATURES = ["age", "sex", "cp", "trestbps", "chol", "fbs",
            "restecg", "thalach", "exang", "oldpeak"]


def build_cohort():
    df = DataLoader(data_dir="data").load_uci_heart_disease(
        ["cleveland", "hungarian", "switzerland", "va"])
    n_raw = len(df)
    df = df.dropna(subset=["restecg"]).reset_index(drop=True)
    df.loc[df["chol"] == 0, "chol"] = np.nan     # Switzerland missing-value code
    return df, n_raw


def main():
    df, n_raw = build_cohort()
    y = df["target"].astype(int).values
    X = SimpleImputer(strategy="median").fit_transform(df[FEATURES].values.astype(float))

    print("=" * 78)
    print("UCI Heart Disease — cross-sectional prevalent disease")
    print("=" * 78)
    print(f"combined sites      : {n_raw}")
    print(f"cohort (restecg obs): {len(df)}   [manuscript states 918]")
    print(f"prevalent disease   : {int(y.sum())} ({y.mean()*100:.1f}%)")
    print(f"age {df.age.mean():.1f} ({df.age.std():.1f}) | male {df.sex.mean()*100:.1f}%")
    print(f"features ({len(FEATURES)}): {', '.join(FEATURES)}")
    print()

    idx = np.arange(len(df))
    itr, ite = train_test_split(idx, test_size=0.20, random_state=SPLIT_SEED, stratify=y)
    itr, iva = train_test_split(itr, test_size=0.20, random_state=SPLIT_SEED, stratify=y[itr])
    sc = StandardScaler().fit(X[itr])
    Xtr, Xva, Xte = sc.transform(X[itr]), sc.transform(X[iva]), sc.transform(X[ite])
    print(f"train {len(itr)} | val {len(iva)} | test {len(ite)} "
          f"(events {int(y[itr].sum())}/{int(y[iva].sum())}/{int(y[ite].sum())})")
    print()

    m = EnsembleDeepLearning(architectures=["mlp", "tabnet", "transformer"],
                             n_epochs=100, ensemble_method="average",
                             random_state=SPLIT_SEED)
    m.fit(Xtr, y[itr], Xva, y[iva])
    p_ens = m.predict_proba(Xte)[:, 1]
    p_lr = LogisticRegression(max_iter=2000).fit(Xtr, y[itr]).predict_proba(Xte)[:, 1]
    y_te = y[ite]

    rows = []
    print("-" * 78)
    print(f"{'model':<28}{'AUC':>8}   {'95% CI':>18}")
    print("-" * 78)
    for name, p in [("Deep ensemble", p_ens), ("Logistic regression", p_lr)]:
        auc = roc_auc_score(y_te, p); lo, hi = boot_ci(y_te, p)
        rows.append({"model": name, "scope": "held-out", "auc": auc, "lo": lo, "hi": hi})
        print(f"{name:<28}{auc:>8.4f}   [{lo:.4f}, {hi:.4f}]")
    _, _, z, pv = delong_test(y_te, p_ens, p_lr)
    print(f"\nDeLong ensemble vs logistic: z={z:+.3f}, P={pv:.3f}")

    # out-of-fold over the whole cohort
    oof_e, oof_l = np.zeros(len(df)), np.zeros(len(df))
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=SPLIT_SEED)
    for tr_full, te in skf.split(X, y):
        tr, va = train_test_split(tr_full, test_size=0.20, random_state=SPLIT_SEED,
                                  stratify=y[tr_full])
        s = StandardScaler().fit(X[tr])
        mm = EnsembleDeepLearning(architectures=["mlp", "tabnet", "transformer"],
                                  n_epochs=100, ensemble_method="average",
                                  random_state=SPLIT_SEED)
        mm.fit(s.transform(X[tr]), y[tr], s.transform(X[va]), y[va])
        oof_e[te] = mm.predict_proba(s.transform(X[te]))[:, 1]
        oof_l[te] = LogisticRegression(max_iter=2000).fit(
            s.transform(X[tr]), y[tr]).predict_proba(s.transform(X[te]))[:, 1]
    print()
    for name, p in [("Deep ensemble", oof_e), ("Logistic regression", oof_l)]:
        auc = roc_auc_score(y, p); lo, hi = boot_ci(y, p)
        rows.append({"model": name, "scope": "out-of-fold", "auc": auc, "lo": lo, "hi": hi})
        print(f"  OOF {name:<22}{auc:>8.4f}   [{lo:.4f}, {hi:.4f}]")

    Path("results").mkdir(exist_ok=True)
    pd.DataFrame(rows).to_csv("results/uci_baseline.csv", index=False)
    print("\nwrote results/uci_baseline.csv")


if __name__ == "__main__":
    main()
