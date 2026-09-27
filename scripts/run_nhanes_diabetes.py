#!/usr/bin/env python3
"""
NHANES — can discrimination among participants with diabetes be improved?

The manuscript reports AUC 0.648 in diagnosed diabetes versus 0.763 without
(Cochran Q=12.10, P=.001). This script tests two pre-specified, clinically
motivated feature additions, each an observed individual-level measurement:

  * hba1c       glycated hemoglobin, which grades glycaemic severity within the
                diabetic group, where the binary diabetes flag is constant
  * interact    diabetes x each continuous clinical variable, letting the
                network's input carry diabetes-specific slopes explicitly

Arms: base (the manuscript's feature set), +hba1c, +interact, +both.
All arms use the same participants (complete cases including HbA1c, n=3,773 of
3,777), the same stratified 5-fold out-of-fold design and seed as
scripts/run_nhanes_subgroup.py, and the manuscript's default hyperparameters,
so differences are attributable to the features alone. Subgroup AUCs, bootstrap
SEs and Cochran's Q reuse that script's functions; overall AUCs are compared
with the base arm by DeLong test.

Output
------
results/nhanes_diabetes.csv
"""

import sys, warnings, logging
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")
logging.disable(logging.WARNING)

from src.models.deep_learning import EnsembleDeepLearning
from scripts.run_nhanes_ablation import DIET, build_dataset, boot_ci, delong_test
from scripts.run_nhanes_subgroup import subgroup_auc_se, cochran_q, SEED

CONTINUOUS = ["age", "bmi", "systolic_bp", "diastolic_bp", "total_cholesterol",
              "hdl_cholesterol", "dietary_quality_score"]


def features(d, arm):
    X = d[DIET].copy()
    if arm in ("hba1c", "both"):
        X["hba1c_pct"] = d["hba1c_pct"]
    if arm in ("interact", "both"):
        for c in CONTINUOUS:
            X[f"diabetes_x_{c}"] = d["diabetes"] * d[c]
    return X.values.astype(float)


def oof_predict(X, y):
    oof = np.zeros(len(y))
    for tr_all, te in StratifiedKFold(5, shuffle=True, random_state=SEED).split(X, y):
        tr, va = train_test_split(tr_all, test_size=0.20, random_state=SEED, stratify=y[tr_all])
        sc = StandardScaler().fit(X[tr])
        m = EnsembleDeepLearning(architectures=["mlp", "tabnet", "transformer"],
                                 n_epochs=100, ensemble_method="average", random_state=SEED)
        m.fit(sc.transform(X[tr]), y[tr], sc.transform(X[va]), y[va])
        oof[te] = m.predict_proba(sc.transform(X[te]))[:, 1]
    return oof


def main():
    df = build_dataset()
    d = df[DIET + ["hba1c_pct", "cvd_outcome"]].dropna().reset_index(drop=True)
    y = d["cvd_outcome"].astype(int).values
    dia = d["diabetes"].values == 1
    print(f"cohort n={len(d)} events={int(y.sum())} | diabetes n={dia.sum()} "
          f"events={int(y[dia].sum())}", flush=True)

    preds, rows = {}, []
    for arm in ("base", "hba1c", "interact", "both"):
        p = oof_predict(features(d, arm), y)
        preds[arm] = p
        auc_d, se_d, ev_d, n_d = subgroup_auc_se(y[dia], p[dia])
        auc_n, se_n, ev_n, n_n = subgroup_auc_se(y[~dia], p[~dia])
        Q, dfree, qp, _ = cochran_q([auc_d, auc_n], [se_d, se_n])
        lo, hi = boot_ci(y, p)
        row = dict(arm=arm, auc=roc_auc_score(y, p), lo=lo, hi=hi,
                   auc_diabetes=auc_d, se_diabetes=se_d, auc_no_diabetes=auc_n,
                   se_no_diabetes=se_n, gap=auc_n - auc_d, cochran_q=Q, q_p=qp)
        if arm != "base":
            _, _, z, pv = delong_test(y, p, preds["base"])
            _, _, zd, pvd = delong_test(y[dia], p[dia], preds["base"][dia])
            row.update(delong_p_vs_base=pv, delong_p_vs_base_in_diabetes=pvd)
        rows.append(row)
        print(f"  {arm:<9} overall {row['auc']:.4f} | diabetes {auc_d:.4f} | "
              f"no diabetes {auc_n:.4f} | Q={Q:.2f} P={qp:.3f}", flush=True)

    t = pd.DataFrame(rows)
    pd.set_option("display.width", 220)
    print("\n" + t.round(4).to_string(index=False))
    t.to_csv("results/nhanes_diabetes.csv", index=False)
    print("wrote results/nhanes_diabetes.csv")


if __name__ == "__main__":
    main()
