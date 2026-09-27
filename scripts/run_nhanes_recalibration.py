#!/usr/bin/env python3
"""
NHANES calibration — cross-fitted logistic recalibration of the out-of-fold predictions.

The manuscript's calibration analysis uses results/nhanes_oof_predictions.csv
(written by scripts/run_nhanes_subgroup.py). This script recalibrates those
predictions without retraining: the folds are regenerated exactly as in
run_nhanes_subgroup.py (StratifiedKFold, 5 folds, shuffle, seed 42; the split
depends only on the outcome vector), and each fold is recalibrated with an
intercept-and-slope recalibrator fitted on the other four folds, so no
participant's outcome informs its own recalibrated prediction.

Output
------
results/nhanes_recalibration.csv
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

from scripts.run_framingham_tuned import recalibrate, calib_summary

SEED = 42


def main():
    np.random.seed(SEED)  # CalibrationMetrics bootstraps slope CIs with the global RNG
    d = pd.read_csv("results/nhanes_oof_predictions.csv")
    y, p = d["y_true"].values.astype(int), d["p_oof"].values

    cal = np.zeros(len(d))
    for tr, te in StratifiedKFold(5, shuffle=True, random_state=SEED).split(y, y):
        cal[te] = recalibrate(y[tr], p[tr], p[te])

    rows = []
    for name, q in (("original", p), ("recalibrated", cal)):
        r = dict(model=name, auc=roc_auc_score(y, q), **calib_summary(y, q))
        top = q >= np.quantile(q, 0.9)
        r.update(top_decile_pred=q[top].mean(), top_decile_obs=y[top].mean())
        rows.append(r)
    t = pd.DataFrame(rows)
    pd.set_option("display.width", 200)
    print(f"NHANES out-of-fold n={len(d)} events={int(y.sum())}")
    print(t.round(4).to_string(index=False))
    t.to_csv("results/nhanes_recalibration.csv", index=False)
    print("wrote results/nhanes_recalibration.csv")


if __name__ == "__main__":
    main()
